#!/usr/bin/env python
"""Batch-size memory / speed sweep on the MPS backend (isolated child process per point).

Each (config, batch_size) point runs in its own subprocess so memory is released between
points and a hard OOM crash cannot kill the whole sweep.  For every point we measure:

  * ms / optimizer step (median over ``--repeat`` steps after ``--warmup`` warmup steps;
    forward + KL loss + backward + grad clip + AdamW step, MPS synchronised),
  * peak ``torch.mps.current_allocated_memory()`` observed after any step,
  * ``torch.mps.driver_allocated_memory()`` at the end (includes caching-allocator blocks),
  * peak process RSS (``resource.getrusage``) and psutil RSS,
  * system available memory before/after (``psutil.virtual_memory``).

Parent usage::

    python transofritto/hic_hybrid/mem_sweep.py \
        --data_csv "/Users/ozgun/ivmeX/Default Project/transofritto/data/tmp/H1_genomic_hic0.csv" \
        --cell H1 --batches 64 128 256 512 1024 --configs 128:2:2 256:2:3
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import resource
import statistics
import subprocess
import sys
import time
import traceback

if __package__ in (None, ""):
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from transofritto.hic_hybrid.paths import PROJECT_RUNS_DIR

_MB = 1024.0 * 1024.0


def _rss_mb() -> float:
    try:
        import psutil
        return psutil.Process(os.getpid()).memory_info().rss / _MB
    except Exception:
        return float("nan")


def _peak_rss_mb() -> float:
    v = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return v / _MB if sys.platform == "darwin" else v / 1024.0


def _sysmem() -> dict:
    try:
        import psutil
        vm = psutil.virtual_memory()
        return {"avail_gb": round(vm.available / 1024 ** 3, 2), "used_gb": round(vm.used / 1024 ** 3, 2),
                "pct": vm.percent}
    except Exception:
        return {}


# ---------------------------------------------------------------------------
# Worker: measure one (config, batch_size)
# ---------------------------------------------------------------------------
def run_worker(a) -> int:
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    import numpy as np
    import torch

    from transofritto.hic_hybrid.data import build_dataloaders, build_datasets
    from transofritto.hic_hybrid.exp import (Logger, _batch_to_device, _kl_loss, resolve_cfg,
                                             select_device, set_seed)
    from transofritto.hic_hybrid.model import HiCHybrid, load_teacher

    out = {"ok": False, "config": {"d_model": a.d_model, "n_heads": a.n_heads, "e_layers": a.e_layers,
                                   "d_layers": a.d_layers, "d_ff": a.d_ff, "seq_len": a.seq_len,
                                   "label_len": a.label_len, "pred_len": a.pred_len,
                                   "batch_size": a.batch_size, "attn": a.attn, "dropout": a.dropout},
           "sysmem_before": _sysmem()}
    try:
        device = select_device(a.device)
        if device.type != "mps":
            raise RuntimeError(f"mem_sweep worker expects MPS, got {device}")
        set_seed(a.seed)
        cfg = resolve_cfg({"cell": a.cell, "data_csv": a.data_csv, "teacher_ckpt": a.teacher_ckpt,
                           "teacher_hidden": a.teacher_hidden, "teacher_layers": a.teacher_layers,
                           "teacher_scaling": a.teacher_scaling, "decoding_mode": "lstm-teacher",
                           "seq_len": a.seq_len, "label_len": a.label_len, "pred_len": a.pred_len,
                           "device": a.device, "seed": a.seed})
        datasets, meta = build_datasets(cfg["data_csv"], selected_cols=cfg["selected_cols"],
                                        teacher_cols=cfg["teacher_cols"], seq_len=a.seq_len,
                                        label_len=a.label_len, pred_len=a.pred_len,
                                        teacher_scaling=cfg["teacher_scaling"],
                                        allow_missing_hic=a.allow_missing_hic)
        loaders = build_dataloaders(datasets, batch_size=a.batch_size, num_workers=0, seed=a.seed)
        teacher, tinfo = load_teacher(cfg["teacher_ckpt"], cfg["teacher_hidden"], cfg["teacher_layers"])
        model = HiCHybrid(enc_in=len(cfg["selected_cols"]), dec_in=16, c_out=16,
                          seq_len=a.seq_len, label_len=a.label_len, pred_len=a.pred_len,
                          factor=5, d_model=a.d_model, n_heads=a.n_heads, e_layers=a.e_layers,
                          d_layers=a.d_layers, d_ff=a.d_ff, dropout=a.dropout, attn=a.attn,
                          embed="timeF", freq="w", activation="gelu", distil=False, mix=False,
                          decoding_mode="lstm-teacher", teacher=teacher).to(device)
        model.rt2_idx = meta.get("rt2_idx")
        model.train()
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                lr=2.5e-4, weight_decay=5e-3)
        out["n_params_trainable"] = model.num_parameters()["trainable"]
        out["sysmem_after_setup"] = _sysmem()
        out["rss_after_setup_mb"] = round(_rss_mb(), 1)
        out["mps_recommended_max_mb"] = (round(torch.mps.recommended_max_memory() / _MB, 1)
                                         if hasattr(torch.mps, "recommended_max_memory") else None)

        it = iter(loaders["train"])
        total = a.warmup + a.repeat
        times = []
        peak_alloc = 0.0
        peak_rss = 0.0
        peak_sys_used = 0.0
        last_loss = float("nan")
        for step in range(total):
            try:
                batch = next(it)
            except StopIteration:
                it = iter(loaders["train"])
                batch = next(it)
            torch.mps.synchronize()
            t0 = time.perf_counter()
            bx, by, bxm, bym, bxt = _batch_to_device(batch, device)
            logp = model(bx, bxm, by, bym, bxt)
            y = by[:, -model.pred_len:, :]
            loss = _kl_loss(logp, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            opt.step()
            torch.mps.synchronize()
            dt = time.perf_counter() - t0
            cur_alloc = torch.mps.current_allocated_memory() / _MB
            peak_alloc = max(peak_alloc, cur_alloc)
            peak_rss = max(peak_rss, _rss_mb())
            su = _sysmem().get("used_gb", 0.0)
            peak_sys_used = max(peak_sys_used, su)
            last_loss = float(loss.detach().item())
            if step >= a.warmup:
                times.append(dt)
            del bx, by, bxm, bym, bxt, logp, y, loss
        out.update({
            "ok": True,
            "loss_last": last_loss,
            "finite_loss": bool(np.isfinite(last_loss)),
            "ms_per_step_mean": round(1000.0 * statistics.mean(times), 2),
            "ms_per_step_median": round(1000.0 * statistics.median(times), 2),
            "ms_per_step_min": round(1000.0 * min(times), 2),
            "ms_per_step_max": round(1000.0 * max(times), 2),
            "sec_per_step_median": round(statistics.median(times), 4),
            "samples_per_sec": round(a.batch_size / statistics.median(times), 1),
            "peak_mps_current_allocated_mb": round(peak_alloc, 1),
            "mps_driver_allocated_mb_end": round(torch.mps.driver_allocated_memory() / _MB, 1),
            "mps_current_allocated_mb_end": round(torch.mps.current_allocated_memory() / _MB, 1),
            "peak_rss_mb": round(max(peak_rss, _peak_rss_mb()), 1),
            "peak_sys_used_gb": round(peak_sys_used, 2),
            "sysmem_after": _sysmem(),
        })
    except Exception as e:  # noqa: BLE001
        out["ok"] = False
        out["error"] = f"{type(e).__name__}: {e}"
        out["traceback"] = traceback.format_exc()[-2000:]
        out["peak_rss_mb"] = round(_peak_rss_mb(), 1)
    if a.out_json:
        with open(a.out_json, "w") as f:
            json.dump(out, f, indent=2)
    print(f"[worker] ok={out['ok']} batch={a.batch_size} d_model={a.d_model} e={a.e_layers} d={a.d_layers} "
          f"ms/step={out.get('ms_per_step_median')} peak_alloc_mb={out.get('peak_mps_current_allocated_mb')} "
          f"driver_mb={out.get('mps_driver_allocated_mb_end')} peak_rss_mb={out.get('peak_rss_mb')} "
          f"{'' if out['ok'] else out.get('error')}")
    return 0


# ---------------------------------------------------------------------------
# Parent: orchestrate sweep
# ---------------------------------------------------------------------------
def run_parent(a) -> int:
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
    from transofritto.hic_hybrid.exp import now_ts

    out_dir = a.out_dir
    os.makedirs(out_dir, exist_ok=True)
    configs = []
    for c in a.configs:
        parts = c.split(":")
        dm = int(parts[0]); el = int(parts[1]) if len(parts) > 1 else 2; dl = int(parts[2]) if len(parts) > 2 else 2
        configs.append((dm, el, dl))

    rows = []
    print(f"[{now_ts()}] sweep start: {len(configs)} configs x {len(a.batches)} batch sizes; "
          f"sysmem={_sysmem()}", flush=True)
    for (dm, el, dl) in configs:
        for bs in a.batches:
            tag = f"dm{dm}_e{el}_d{dl}_b{bs}"
            jpath = os.path.join(out_dir, f"worker_{tag}.json")
            logp = os.path.join(out_dir, f"worker_{tag}.log")
            if os.path.isfile(jpath) and not a.force:
                with open(jpath) as f:
                    res = json.load(f)
                if res.get("ok"):
                    print(f"[{now_ts()}] {tag}: cached ok", flush=True)
                    rows.append(res)
                    continue
            cmd = [sys.executable, os.path.abspath(__file__), "--worker", "--out_json", jpath,
                   "--data_csv", a.data_csv, "--cell", a.cell, "--d_model", str(dm),
                   "--n_heads", str(a.n_heads), "--e_layers", str(el), "--d_layers", str(dl),
                   "--d_ff", str(a.d_ff), "--seq_len", str(a.seq_len), "--label_len", str(a.label_len),
                   "--pred_len", str(a.pred_len), "--batch_size", str(bs), "--warmup", str(a.warmup),
                   "--repeat", str(a.repeat), "--attn", a.attn, "--dropout", str(a.dropout),
                   "--device", a.device, "--seed", str(a.seed), "--teacher_scaling", a.teacher_scaling]
            if a.teacher_ckpt:
                cmd += ["--teacher_ckpt", a.teacher_ckpt]
            if a.teacher_hidden:
                cmd += ["--teacher_hidden", str(a.teacher_hidden)]
            if a.teacher_layers:
                cmd += ["--teacher_layers", str(a.teacher_layers)]
            if a.allow_missing_hic:
                cmd += ["--allow_missing_hic"]
            env = dict(os.environ)
            env.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
            t0 = time.time()
            with open(logp, "w") as lf:
                proc = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env, timeout=a.point_timeout)
            sec = time.time() - t0
            res = {"ok": False, "config": {"d_model": dm, "n_heads": a.n_heads, "e_layers": el,
                                           "d_layers": dl, "d_ff": a.d_ff, "seq_len": a.seq_len,
                                           "batch_size": bs}}
            if os.path.isfile(jpath):
                with open(jpath) as f:
                    res = json.load(f)
            if not res.get("ok"):
                tail = ""
                try:
                    with open(logp) as f:
                        tail = f.read()[-600:]
                except Exception:
                    pass
                res.setdefault("error", f"child exit={proc.returncode}")
                res["log_tail"] = tail
            res["child_wall_sec"] = round(sec, 1)
            rows.append(res)
            print(f"[{now_ts()}] {tag}: ok={res['ok']} ms/step={res.get('ms_per_step_median')} "
                  f"peak_alloc={res.get('peak_mps_current_allocated_mb')}MB driver={res.get('mps_driver_allocated_mb_end')}MB "
                  f"peak_rss={res.get('peak_rss_mb')}MB wall={sec:.1f}s {'' if res['ok'] else res.get('error','')}",
                  flush=True)
            # write partial results after each point
            _write_outputs(out_dir, rows, a)

    _write_outputs(out_dir, rows, a)
    print(f"[{now_ts()}] sweep done -> {os.path.join(out_dir, 'mem_sweep.csv')}", flush=True)
    return 0


def _write_outputs(out_dir: str, rows: list, a) -> None:
    fields = ["ok", "d_model", "n_heads", "e_layers", "d_layers", "d_ff", "seq_len", "batch_size",
              "ms_per_step_median", "ms_per_step_mean", "samples_per_sec", "peak_mps_current_allocated_mb",
              "mps_driver_allocated_mb_end", "peak_rss_mb", "rss_after_setup_mb", "peak_sys_used_gb",
              "sysmem_avail_gb_before", "sysmem_avail_gb_after", "n_params_trainable", "error"]
    with open(os.path.join(out_dir, "mem_sweep.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            c = r.get("config", r)
            w.writerow({
                "ok": r.get("ok"),
                "d_model": c.get("d_model"), "n_heads": c.get("n_heads"), "e_layers": c.get("e_layers"),
                "d_layers": c.get("d_layers"), "d_ff": c.get("d_ff"), "seq_len": c.get("seq_len"),
                "batch_size": c.get("batch_size") or r.get("batch_size"),
                "ms_per_step_median": r.get("ms_per_step_median"), "ms_per_step_mean": r.get("ms_per_step_mean"),
                "samples_per_sec": r.get("samples_per_sec"),
                "peak_mps_current_allocated_mb": r.get("peak_mps_current_allocated_mb"),
                "mps_driver_allocated_mb_end": r.get("mps_driver_allocated_mb_end"),
                "peak_rss_mb": r.get("peak_rss_mb"), "rss_after_setup_mb": r.get("rss_after_setup_mb"),
                "peak_sys_used_gb": r.get("peak_sys_used_gb"),
                "sysmem_avail_gb_before": (r.get("sysmem_before") or {}).get("avail_gb"),
                "sysmem_avail_gb_after": (r.get("sysmem_after") or {}).get("avail_gb"),
                "n_params_trainable": r.get("n_params_trainable"),
                "error": (r.get("error") or "")[:300],
            })
    with open(os.path.join(out_dir, "mem_sweep.json"), "w") as f:
        json.dump({"meta": {"generated_at": time.strftime("%Y-%m-%d %H:%M:%S"), "args": vars(a)},
                   "rows": rows}, f, indent=2, default=str)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--worker", action="store_true")
    p.add_argument("--out_json", type=str, default=None)
    # shared
    p.add_argument("--cell", type=str, default="H1")
    p.add_argument("--data_csv", type=str, required=True)
    p.add_argument("--teacher_ckpt", type=str, default=None)
    p.add_argument("--teacher_hidden", type=int, default=None)
    p.add_argument("--teacher_layers", type=int, default=None)
    p.add_argument("--teacher_scaling", type=str, default="standard", choices=["standard", "raw"])
    p.add_argument("--allow_missing_hic", action="store_true")
    p.add_argument("--seq_len", type=int, default=32)
    p.add_argument("--label_len", type=int, default=16)
    p.add_argument("--pred_len", type=int, default=1)
    p.add_argument("--d_model", type=int, default=128)
    p.add_argument("--n_heads", type=int, default=4)
    p.add_argument("--e_layers", type=int, default=2)
    p.add_argument("--d_layers", type=int, default=2)
    p.add_argument("--d_ff", type=int, default=1024)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--attn", type=str, default="prob")
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--repeat", type=int, default=5)
    p.add_argument("--device", type=str, default="mps")
    p.add_argument("--seed", type=int, default=42)
    # parent
    p.add_argument("--batches", nargs="+", type=int, default=[64, 128, 256, 512, 1024])
    p.add_argument("--configs", nargs="+", type=str, default=["128:2:2", "256:2:3"],
                   help="d_model:e_layers:d_layers (n_heads/d_ff/pred_len fixed by flags)")
    p.add_argument("--out_dir", type=str, default=str(PROJECT_RUNS_DIR / "mem_sweep"))
    p.add_argument("--point_timeout", type=int, default=600)
    p.add_argument("--force", action="store_true")
    return p.parse_args(argv)


def main(argv=None) -> int:
    a = parse_args(argv)
    if a.worker:
        return run_worker(a)
    return run_parent(a)


if __name__ == "__main__":
    sys.exit(main())
