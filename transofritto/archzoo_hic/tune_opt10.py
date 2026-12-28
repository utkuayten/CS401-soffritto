#!/usr/bin/env python
"""Option 10 — val-chr6-only Optuna HPO + fixed-config launcher for GenomicBERT / masked-patch.

Parallel TPE workers sharing one Optuna SQLite study (same pattern as ``tune_opt8_graph.py``).
Every trial is a subprocess ``train_bert_window.py --val_only --no_record`` (test chr9 never
built/evaluated); objective = best val chr6 KL reached during training (early stopping on val
chr6).  Training seed fixed (42) in the search; final configs are re-run on seeds 42/43/44.

Search space (GenomicBERT, Option 10A; static):
  d_model     {64, 128, 256}
  num_layers  {2, 3, 4, 6}
  n_heads     {2, 4, 8}
  d_ff        {128, 256, 512, 1024}
  seq_len     {32, 64, 128}
  dropout     U(0, 0.3)
  lr          10**U(log10 1e-4, log10 5e-3)
  weight_decay 10**U(-5, -1)
  rt2_concat  {True, False}      (prototype's concat of last-step raw 2-stage feature)
  norm_first  {False, True}      (TransformerEncoderLayer pre-norm vs prototype post-norm)
  mode        {teacher_history, plain}
  batch_size  256 (fixed: bench_opt10 -> batch 128/256/512 give the same throughput; 256 = 182 steps/epoch)
  conditional: seq_len 64 -> d_model {64,128}, num_layers {2,3,4}; seq_len 128 -> d_model {64}, num_layers {2,3}
  (bench_opt10: d128/seq128 ~56 s/epoch, d256/seq32 ~29 s/epoch -> large-model long-sequence combos excluded)
Fixed: AdamW, constant lr, grad clip 1.0, head_hidden 128, conditioner defaults
(d_cond 64, 4 heads, 1 layer, d_ff 128, dropout 0), loss KLDiv(batchmean).

Subcommands: default = parent (spawn ``--workers`` workers, wait, summarise);
--fixed_configs file.json = explicit config list with a process pool (confirm / finals / bench);
--summary_only; --worker internal.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import subprocess
import sys
import time
from typing import Any, Dict, List

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
TRAINER = os.path.join(HERE, "train_bert_window.py")
ARCHZOO_RUNS = os.path.join(PROJECT, "runs", "archzoo")
DEFAULT_HPO_ROOT = os.path.join(ARCHZOO_RUNS, "_opt10_hpo")

# prototype-derived (repo/GenomicBert/bert_genomic.py main(): d_model 512, 6 layers, 2 heads, d_ff 256,
# dropout 0.18, seq_len 128, lr 1.7e-4) scaled into the HPO range; and a sane default
# (seq_len-specific model sizes are bounded by the bench: d128/seq128 costs ~56 s/epoch, d256/seq32 ~29 s/epoch
#  on this M3, so seq_len 128 is searched with d_model 64 only, seq_len 64 with d_model <= 128)
PROTO_STYLE: Dict[str, Any] = {"d_model": 64, "num_layers": 3, "n_heads": 4, "d_ff": 256, "seq_len": 128,
                               "dropout": 0.15, "lr": 3e-4, "weight_decay": 1e-2, "rt2_concat": True,
                               "norm_first": False, "mode": "teacher_history", "batch_size": 256}
SANEDEFAULT: Dict[str, Any] = {"d_model": 128, "num_layers": 3, "n_heads": 4, "d_ff": 512, "seq_len": 32,
                               "dropout": 0.1, "lr": 1e-3, "weight_decay": 1e-2, "rt2_concat": True,
                               "norm_first": True, "mode": "teacher_history", "batch_size": 256}
PLAIN_DEFAULT: Dict[str, Any] = {**SANEDEFAULT, "mode": "plain"}


def cfg_tag(c: Dict[str, Any]) -> str:
    return (f"d{c['d_model']}e{c['num_layers']}h{c['n_heads']}ff{c['d_ff']}_s{c['seq_len']}_dr{c['dropout']:g}"
            f"_rt{int(bool(c.get('rt2_concat', True)))}_nf{int(bool(c.get('norm_first', False)))}"
            f"_lr{c['lr']:.1e}_wd{c['weight_decay']:.1e}_b{c.get('batch_size', 128)}")


def run_config(c: Dict[str, Any], nf: int, mode: str, run_root: str, run_id: str, epochs: int,
               patience: int, seed: int, device: str, val_only: bool, record: bool, tags: List[str],
               objective: str = None, min_delta: float = 1e-5, trainer: str = None) -> Dict[str, Any]:
    run_dir = os.path.join(run_root, run_id)
    os.makedirs(run_dir, exist_ok=True)
    arch = {k: c[k] for k in ("d_model", "num_layers", "n_heads", "d_ff", "dropout", "rt2_concat", "norm_first") if k in c}
    cmd = [sys.executable, trainer or TRAINER, "--cell", "H1", "--n_features", str(nf),
           "--mode", mode, "--seq_len", str(c["seq_len"]), "--lr", str(c["lr"]),
           "--weight_decay", str(c["weight_decay"]), "--batch_size", str(c.get("batch_size", 128)),
           "--epochs", str(epochs), "--patience", str(patience), "--min_delta", str(min_delta),
           "--seed", str(seed), "--device", device, "--arch_config", json.dumps(arch),
           "--run_id", run_id, "--runs_root", run_root, "--cache_dir", os.path.join(ARCHZOO_RUNS, "_opt10_cache")]
    if val_only:
        cmd.append("--val_only")
    if not record:
        cmd.append("--no_record")
    if tags:
        cmd += ["--tags"] + list(tags)
    if objective:
        cmd += ["--objective", objective]
    env = dict(os.environ, PYTHONPATH=REPO)
    t0 = time.time()
    with open(os.path.join(run_dir, "trial.out"), "w") as f:
        p = subprocess.run(cmd, cwd=PROJECT, env=env, stdout=f, stderr=subprocess.STDOUT)
    out: Dict[str, Any] = {"run_id": run_id, "config": dict(c), "mode": mode, "n_features": nf, "seed": seed,
                           "epochs_cap": epochs, "patience": patience, "val_only": val_only,
                           "returncode": p.returncode, "wall_sec": time.time() - t0, "command": " ".join(cmd)}
    mp = os.path.join(run_dir, "metrics.json")
    if p.returncode == 0 and os.path.exists(mp):
        m = json.load(open(mp)); f = m["final"]; h = m["history"]
        eps = sorted(x["epoch_sec"] for x in h)
        out.update({"status": "completed", "best_val_kl": float(f["val"]["KL"]),
                    "best_epoch": int(f["best_epoch"]), "epochs_run": int(f["epochs_run"]),
                    "cap_binding": bool(f["epochs_run"] >= epochs),
                    "best_epoch_near_cap": bool(int(f["best_epoch"]) >= epochs - max(2, epochs // 10)),
                    "val_spearman": f["val"].get("SpearmanR"),
                    "test_kl": (f.get("test") or {}).get("KL"),
                    "test_spearman": (f.get("test") or {}).get("SpearmanR"),
                    "reload_delta": f.get("test_reload_check_abs_delta"),
                    "epoch_sec_median": eps[len(eps) // 2], "ms_per_step": h[0].get("ms_per_step"),
                    "duration_seconds": m.get("duration_seconds"),
                    "params_total": m.get("model", {}).get("params_total"),
                    "peak_memory": m.get("hardware", {}).get("peak_memory"),
                    "windows": m.get("num_windows"),
                    "val_trajectory": [round(x["val_kl"], 6) for x in h]})
    else:
        tail = ""
        try:
            tail = open(os.path.join(run_dir, "trial.out")).read()[-800:]
        except Exception:
            pass
        out.update({"status": "failed", "best_val_kl": None, "error_tail": tail})
    with open(os.path.join(run_dir, "trial_result.json"), "w") as f:
        json.dump(out, f, indent=2)
    return out


def render(run_root: str, trials: List[Dict[str, Any]], title: str) -> None:
    ok = [t for t in trials if t.get("status") == "completed"]
    with open(os.path.join(run_root, "trials.json"), "w") as f:
        json.dump({"trials": trials}, f, indent=2)
    L = [f"# {title}", "", f"Updated {time.strftime('%Y-%m-%d %H:%M:%S')} by `tune_opt10.py`.", ""]
    if ok:
        L += ["| rank | run_id | nf | mode | seed | val chr6 KL | best ep | epochs run | cap | ep s | wall s | params | config |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for i, t in enumerate(sorted(ok, key=lambda x: x["best_val_kl"]), 1):
            L.append(f"| {i} | {t['run_id']} | {t['n_features']}f | {t['mode']} | {t['seed']} | {t['best_val_kl']:.5f} | "
                     f"{t['best_epoch']} | {t['epochs_run']} | {t['cap_binding']} | {t['epoch_sec_median']:.2f} | "
                     f"{t['wall_sec']:.0f} | {t.get('params_total')} | `{json.dumps(t['config'], sort_keys=True)}` |")
    if any(t.get("status") != "completed" for t in trials):
        L += ["", "## Failed", ""] + [f"- {t['run_id']}: {str(t.get('error_tail', ''))[-300:]}"
                                      for t in trials if t.get("status") != "completed"]
    with open(os.path.join(run_root, "TRIALS.md"), "w") as f:
        f.write("\n".join(L) + "\n")


def suggest_cfg(trial) -> Dict[str, Any]:
    """Static Optuna space; expensive long-sequence / large-model combos are projected out
    (bench_opt10: d128/seq128 ~56 s/epoch, d256/seq32 ~29 s/epoch on this M3):
      seq_len 64  -> d_model 256 projected to 128
      seq_len 128 -> d_model projected to 64, num_layers projected to <= 3
    The *projected* config is what runs and is stored in the trial dirs' trial_result.json."""
    seq_len = trial.suggest_categorical("seq_len", [32, 64, 128])
    d_model = trial.suggest_categorical("d_model", [64, 128, 256])
    num_layers = trial.suggest_categorical("num_layers", [2, 3, 4, 6])
    n_heads = trial.suggest_categorical("n_heads", [2, 4, 8])
    d_ff = trial.suggest_categorical("d_ff", [128, 256, 512, 1024])
    dropout = round(trial.suggest_float("dropout", 0.0, 0.3), 3)
    lr = float(f"{trial.suggest_float('lr', 1e-4, 5e-3, log=True):.3e}")
    weight_decay = float(f"{trial.suggest_float('weight_decay', 1e-5, 1e-1, log=True):.3e}")
    rt2_concat = bool(trial.suggest_categorical("rt2_concat", [True, False]))
    norm_first = bool(trial.suggest_categorical("norm_first", [False, True]))
    mode = trial.suggest_categorical("mode", ["teacher_history", "plain"])
    if seq_len == 64 and d_model == 256:
        d_model = 128
    if seq_len == 128:
        d_model = 64
        num_layers = min(num_layers, 3)
    return {"d_model": d_model, "num_layers": num_layers, "n_heads": n_heads, "d_ff": d_ff, "seq_len": seq_len,
            "dropout": dropout, "lr": lr, "weight_decay": weight_decay, "rt2_concat": rt2_concat,
            "norm_first": norm_first, "mode": mode, "batch_size": 256}


def worker(a) -> int:
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    run_root = os.path.join(a.hpo_root, a.study)
    os.makedirs(run_root, exist_ok=True)
    db = os.path.join(run_root, "study.db")
    storage = optuna.storages.RDBStorage(url=f"sqlite:///{db}",
                                         engine_kwargs={"connect_args": {"timeout": 120, "check_same_thread": False}})
    if a.worker == 0:
        try:
            st = optuna.create_study(study_name=a.study, storage=storage, direction="minimize",
                                     sampler=optuna.samplers.TPESampler(seed=1000, multivariate=True, n_startup_trials=6),
                                     load_if_exists=True)
            if len(st.trials) == 0:
                for c in (SANEDEFAULT, PROTO_STYLE, PLAIN_DEFAULT):
                    st.enqueue_trial(c, skip_if_exists=True)
                for extra in (json.loads(a.extra_enqueue) if a.extra_enqueue else []):
                    st.enqueue_trial(extra, skip_if_exists=True)
        except Exception as e:  # noqa: BLE001
            print(f"[worker0] study create race: {e!r}", flush=True)
    study = optuna.create_study(study_name=a.study, storage=storage, direction="minimize", load_if_exists=True,
                                sampler=optuna.samplers.TPESampler(seed=1000 + a.worker, multivariate=True,
                                                                   n_startup_trials=6))

    def objective(trial):
        c = suggest_cfg(trial)
        mode = c.pop("mode")
        rid = f"t{trial.number:03d}_{mode[:5]}_{cfg_tag(c)}"
        res = run_config(c, a.nf, mode, run_root, rid, a.epochs, a.patience, a.seed, a.device,
                         val_only=True, record=False, tags=["opt10_hpo"],
                         objective="Option 10A GenomicBERT val-only HPO trial", min_delta=a.min_delta,
                         trainer=a.trainer)
        c2 = dict(c); c2["mode"] = mode
        trial.set_user_attr("run_id", rid)
        trial.set_user_attr("config", c2)
        trial.set_user_attr("raw_params", dict(trial.params))
        trial.set_user_attr("result", {k: res.get(k) for k in ("best_val_kl", "best_epoch", "epochs_run",
                                                               "wall_sec", "status", "params_total",
                                                               "epoch_sec_median")})
        if res.get("status") != "completed" or res.get("best_val_kl") is None:
            raise optuna.TrialPruned("failed")
        return float(res["best_val_kl"])

    study.optimize(objective, n_trials=a.trials_per_worker, gc_after_trial=True)
    return 0


def summary(a) -> int:
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    run_root = os.path.join(a.hpo_root, a.study)
    storage = optuna.storages.RDBStorage(url=f"sqlite:///{os.path.join(run_root, 'study.db')}",
                                         engine_kwargs={"connect_args": {"timeout": 120, "check_same_thread": False}})
    study = optuna.load_study(study_name=a.study, storage=storage)
    done = [t for t in study.trials if t.state.name == "COMPLETE"]
    pruned = [t for t in study.trials if t.state.name == "PRUNED"]
    trials = []
    for t in study.trials:
        rid = t.user_attrs.get("run_id")
        if not rid:
            continue
        tr_path = os.path.join(run_root, rid, "trial_result.json")
        if os.path.exists(tr_path):
            trials.append(json.load(open(tr_path)))
    render(run_root, trials, f"Option 10 HPO — study {a.study} (val chr6 only, {a.epochs} ep / patience {a.patience}, seed {a.seed})")
    order = sorted(done, key=lambda t: t.value)
    top = [{"number": t.number, "val_kl": float(t.value), "params": t.params,
            "run_id": t.user_attrs.get("run_id"), "result": t.user_attrs.get("result")} for t in order[:8]]
    out = {"study": a.study, "n_trials": len(study.trials), "n_complete": len(done), "n_pruned": len(pruned),
           "epochs_cap": a.epochs, "patience": a.patience, "seed": a.seed,
           "sum_trial_wall_sec": float(sum((t.user_attrs.get("result") or {}).get("wall_sec", 0) or 0 for t in study.trials)),
           "best": top[0] if top else None, "top8": top}
    with open(os.path.join(run_root, "trials_summary.json"), "w") as f:
        json.dump(out, f, indent=2)
    if top:
        with open(os.path.join(run_root, "best_config.json"), "w") as f:
            json.dump({"study": a.study, "epochs_cap": a.epochs, "patience": a.patience, "seed": a.seed,
                       "best": top[0], "top8": top}, f, indent=2)
    print("[summary]", json.dumps({k: v for k, v in out.items() if k != "top8"}))
    return 0


def fixed(a) -> int:
    """Explicit job list with a process pool: confirm (val-only) / finals / bench.
    Job fields: config, n_features (default a.nf), mode (default from config), seed, run_id,
    val_only (default a.val_only), tags, objective, trainer (alternative trainer script)."""
    jobs = json.load(open(a.fixed_configs))
    run_root = a.run_root or os.path.join(a.hpo_root, a.study)
    os.makedirs(run_root, exist_ok=True)
    trials: List[Dict[str, Any]] = []
    t0 = time.time()

    def one(i_j):
        i, job = i_j
        c = dict(job["config"]); mode = job.get("mode", c.pop("mode", "teacher_history"))
        nf = int(job.get("n_features", a.nf)); seed = int(job.get("seed", a.seed))
        vo = bool(job.get("val_only", a.val_only))
        rid = job.get("run_id") or f"f{i:02d}_{nf}f_{mode[:5]}_{cfg_tag(c)}_s{seed}"
        return run_config(c, nf, mode, job.get("runs_root", run_root), rid, int(job.get("epochs", a.epochs)),
                          int(job.get("patience", a.patience)), seed, a.device, val_only=vo,
                          record=bool(not job.get("no_record", a.no_record) and not vo),
                          tags=job.get("tags", ["opt10"]), objective=job.get("objective") or a.objective,
                          min_delta=a.min_delta, trainer=job.get("trainer", a.trainer))

    with cf.ThreadPoolExecutor(max_workers=a.workers) as ex:
        for res in ex.map(one, list(enumerate(jobs))):
            trials.append(res)
            render(run_root, trials, f"Option 10 — {a.study} (fixed jobs, {a.epochs} ep / patience {a.patience})")
            print(f"[{len(trials)}/{len(jobs)}] {res['run_id']}: {res.get('status')} val={res.get('best_val_kl')} "
                  f"test={res.get('test_kl')} ep={res.get('best_epoch')}/{res.get('epochs_run')} "
                  f"wall={res.get('wall_sec', 0):.0f}s", flush=True)
    ok = sorted([t for t in trials if t.get("status") == "completed"], key=lambda x: x["best_val_kl"])
    with open(os.path.join(run_root, "trials_summary.json"), "w") as f:
        json.dump({"study": a.study, "n_trials": len(trials), "n_complete": len(ok), "elapsed_sec": time.time() - t0,
                   "best": ([{"run_id": t["run_id"], "val_kl": t["best_val_kl"], "mode": t["mode"],
                              "n_features": t["n_features"], "config": t["config"]} for t in ok[:5]] or None)},
                  f, indent=2)
    print("[fixed done]", json.dumps({"n_complete": len(ok), "best": ok[0]["run_id"] if ok else None}))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--study", type=str, required=True)
    ap.add_argument("--nf", type=int, choices=[9, 10], default=10)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--trials_per_worker", type=int, default=1)
    ap.add_argument("--epochs", type=int, default=45)
    ap.add_argument("--patience", type=int, default=12)
    ap.add_argument("--min_delta", type=float, default=1e-5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", type=str, default="mps")
    ap.add_argument("--worker", type=int, default=None)
    ap.add_argument("--extra_enqueue", type=str, default=None)
    ap.add_argument("--summary_only", action="store_true")
    ap.add_argument("--fixed_configs", type=str, default=None)
    ap.add_argument("--run_root", type=str, default=None)
    ap.add_argument("--val_only", action="store_true", default=False)
    ap.add_argument("--no_record", action="store_true", default=False)
    ap.add_argument("--objective", type=str, default=None)
    ap.add_argument("--trainer", type=str, default=None)
    ap.add_argument("--hpo_root", type=str, default=DEFAULT_HPO_ROOT)
    a = ap.parse_args(argv)
    if a.fixed_configs:
        return fixed(a)
    if a.worker is not None:
        return worker(a)
    if a.summary_only:
        return summary(a)
    run_root = os.path.join(a.hpo_root, a.study)
    os.makedirs(run_root, exist_ok=True)
    t0 = time.time()
    procs = []
    for w in range(a.workers):
        cmd = [sys.executable, os.path.abspath(__file__), "--study", a.study, "--nf", str(a.nf), "--worker", str(w),
               "--trials_per_worker", str(a.trials_per_worker), "--epochs", str(a.epochs),
               "--patience", str(a.patience), "--min_delta", str(a.min_delta), "--seed", str(a.seed),
               "--device", a.device, "--hpo_root", a.hpo_root]
        if a.trainer:
            cmd += ["--trainer", a.trainer]
        if a.extra_enqueue and w == 0:
            cmd += ["--extra_enqueue", a.extra_enqueue]
        p = subprocess.Popen(cmd, cwd=PROJECT, env=dict(os.environ, PYTHONPATH=REPO),
                             stdout=open(os.path.join(run_root, f"worker{w}.log"), "w"), stderr=subprocess.STDOUT)
        procs.append(p)
        if w == 0:
            time.sleep(5)
    rc = [p.wait() for p in procs]
    print(f"[parent] all workers done in {time.time() - t0:.0f}s rc={rc}", flush=True)
    return summary(a)


if __name__ == "__main__":
    sys.exit(main())
