#!/usr/bin/env python
"""Build Option 10 job files (confirm / finals / masked-patch HPO + finals) from saved study results.

Subcommands
  bert-confirm   top-N distinct arch configs of a GenomicBERT HPO study (+ optional rt2_concat ablation)
                 -> val-only jobs at a longer cap (val chr6 only)
  bert-finals    chosen GenomicBERT arch config x {10f, 9f} x {teacher_history, plain} x seeds
                 -> honest final jobs (test chr9 once, .ivmex records)
  patch-pretrain masked-patch pretraining configs (train chroms only) for n_features 10 / 9
  patch-ft-hpo   masked-patch fine-tune trials from a list of (pretrain ckpt | scratch, lr) at a short cap
  patch-finals   chosen masked-patch config x {10f, 9f} x {pretrained, scratch} x seeds

Every job is built with ``opt10_jobs``; run a job file with ``run_opt10_jobs.py --jobs <file>``.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import opt10_jobs as J  # noqa: E402


def _top_bert_configs(study_dir: str, top: int):
    trials = json.load(open(os.path.join(study_dir, "trials.json")))["trials"]
    ok = [t for t in trials if t.get("status") == "completed" and t.get("best_val_kl") is not None]
    ok.sort(key=lambda t: t["best_val_kl"])
    out, seen = [], set()
    for t in ok:
        c = t["config"]
        key = json.dumps(J.bert_arch(c), sort_keys=True)
        if key in seen:
            continue
        seen.add(key)
        out.append(t)
        if len(out) >= top:
            break
    return out


def cmd_bert_confirm(a):
    study = os.path.join(J.OPT10_HPO, a.study)
    tops = _top_bert_configs(study, a.top)
    out_dir = os.path.join(J.OPT10_HPO, a.out_stage)
    jobs = []
    for i, t in enumerate(tops):
        c = {**J.bert_arch(t["config"]), "dropout": t["config"]["dropout"]}
        base = f"cb_c{i}_{t['config']['mode'][:5]}_d{c['d_model']}e{c['num_layers']}h{c['n_heads']}ff{c['d_ff']}_s{t['config']['seq_len']}_dr{c['dropout']:g}_rt{int(bool(c['rt2_concat']))}_nf{int(bool(c['norm_first']))}"
        for j, (lr, wd) in enumerate([(t["config"]["lr"], t["config"]["weight_decay"])]):
            rid = f"{base}_lr{lr:.1e}_wd{wd:.1e}"
            jobs.append(J.bert_job(rid, c, t["config"]["mode"], t["meta"]["n_features"], t["config"]["seq_len"], lr, wd,
                                   t["config"]["batch_size"], a.epochs, a.patience, a.seed, out_dir, True, "opt10_confirm",
                                   objective=f"Option 10A val-only confirm of HPO trial {t['run_id']} at {a.epochs} epochs"))
        if i == 0 and a.flip_rt2:
            cf = dict(c); cf["rt2_concat"] = not bool(c["rt2_concat"])
            rid = f"{base}_RT2FLIP_lr{t['config']['lr']:.1e}_wd{t['config']['weight_decay']:.1e}"
            jobs.append(J.bert_job(rid, cf, t["config"]["mode"], t["meta"]["n_features"], t["config"]["seq_len"],
                                   t["config"]["lr"], t["config"]["weight_decay"], t["config"]["batch_size"],
                                   a.epochs, a.patience, a.seed, out_dir, True, "opt10_confirm",
                                   objective=f"Option 10A val-only rt2_concat ablation of HPO best trial {t['run_id']}"))
    J.write_jobs(os.path.join(out_dir, "jobs.json"), jobs, f"Option 10A confirm ({a.epochs} ep / patience {a.patience}, val chr6 only)", a.concurrency)


def cmd_bert_finals(a):
    c = json.loads(a.config) if a.config.strip().startswith("{") else json.load(open(a.config))["config"]
    arch = J.bert_arch(c)
    out_dir = os.path.join(J.OPT10_HPO, a.out_stage)
    jobs = []
    for nf in [int(x) for x in a.nfs]:
        for mode in a.modes:
            for s in a.seeds:
                rid = f"az_bert_d{arch['d_model']}e{arch['num_layers']}h{arch['n_heads']}ff{arch['d_ff']}_s{a.seq_len}_dr{arch['dropout']:g}_rt{int(bool(arch['rt2_concat']))}_nf{int(bool(arch['norm_first']))}_{nf}f_{mode[:5]}_s{s}"
                jobs.append(J.bert_job(rid, arch, mode, nf, a.seq_len, a.lr, a.wd, a.batch, a.epochs, a.patience, s,
                                       J.ARCHZOO_RUNS, False, ["opt10a", "genomicbert", mode, f"{nf}f"],
                                       objective=(f"Option 10A honest final: GenomicBERT windowed ({mode}, {nf}f) "
                                                  f"seed {s}; arch/optim from val-chr6 HPO+confirm; budget {a.epochs} ep / patience {a.patience}")))
    J.write_jobs(os.path.join(out_dir, "jobs.json"), jobs, f"Option 10A finals ({a.epochs} ep / patience {a.patience}, honest)", a.concurrency)


def cmd_patch_pretrain(a):
    cfgs = json.loads(a.configs)
    jobs = []
    for i, c in enumerate(cfgs):
        nf = int(c.pop("n_features", 10))
        lr = c.pop("lr", 1e-3); wd = c.pop("weight_decay", 0.01); batch = c.pop("batch_size", 256)
        ep = int(c.pop("epochs", a.epochs)); ck = c.pop("ckpt_epochs", a.ckpt_epochs)
        c.pop("tag", None)
        tag = (f"p{c['patch_len']}s{c['stride']}N{(a.seq_len - c['patch_len']) // c['stride'] + 1}_d{c['d_model']}e{c['n_layers']}"
               f"_h{c['n_heads']}ff{c['d_ff']}_mr{c['mask_ratio']:g}_nf{int(bool(c.get('norm_first', True)))}")
        rid = f"opt10b_pre_{nf}f_{tag}_lr{lr:.1e}_s{a.seed}"
        jobs.append(J.patch_pretrain_job(rid, c, nf, a.seq_len, lr, wd, batch, ep, ck, a.seed, ["opt10b_pretrain"],
                                         objective=f"Option 10B masked-patch pretraining (train chroms only) {tag}, {nf}f, {ep} epochs"))
    J.write_jobs(os.path.join(J.OPT10_HPO, a.out_stage, "jobs.json"), jobs,
                 f"Option 10B pretraining ({a.epochs} epochs; train chroms only; checkpoints at {a.ckpt_epochs})", a.concurrency)


def cmd_patch_ft_hpo(a):
    """Jobs from a JSON list: [{"run_id","config":{arch+mask_ratio},"n_features","seq_len","lr","wd","batch","epochs","patience","seed","init_from": path|null}]"""
    out_dir = os.path.join(J.OPT10_HPO, a.out_stage)
    jobs = []
    for j in json.loads(a.jobs_spec) if a.jobs_spec.strip().startswith("[") else json.load(open(a.jobs_spec)):
        jobs.append(J.patch_ft_job(j["run_id"], j["config"], j.get("mode", "teacher_history"), int(j.get("n_features", 10)),
                                   int(j.get("seq_len", 32)), j["lr"], j.get("wd", 0.01), j.get("batch", 256),
                                   int(j.get("epochs", a.epochs)), int(j.get("patience", a.patience)), int(j.get("seed", a.seed)),
                                   j.get("init_from"), out_dir, True, "opt10b_ft_trial",
                                   objective=j.get("objective", "Option 10B fine-tune trial (val chr6 only)")))
    J.write_jobs(os.path.join(out_dir, "jobs.json"), jobs, f"Option 10B fine-tune trials ({a.epochs} ep / patience {a.patience}, val chr6 only)", a.concurrency)


def cmd_patch_finals(a):
    c = json.loads(a.config) if a.config.strip().startswith("{") else json.load(open(a.config))
    arch = J.patch_arch(c)
    init = json.loads(a.init_map)   # {"10": "/path/pretrain.pt", "9": "/path/pretrain.pt"}
    out_dir = os.path.join(J.OPT10_HPO, a.out_stage)
    N = (a.seq_len - arch["patch_len"]) // arch["stride"] + 1
    jobs = []
    for nf in [int(x) for x in a.nfs]:
        for s in a.seeds:
            for arm in ("pretrained", "scratch"):
                init_from = (init.get(str(nf)) if arm == "pretrained" else None)
                rid = (f"az_patchmask_p{arch['patch_len']}s{arch['stride']}N{N}_d{arch['d_model']}e{arch['n_layers']}h{arch['n_heads']}"
                       f"ff{arch['d_ff']}_dr{arch['dropout']:g}_{nf}f_{a.mode[:5]}_{arm[:3]}_s{s}")
                jobs.append(J.patch_ft_job(rid, arch, a.mode, nf, a.seq_len, a.lr, a.wd, a.batch, a.epochs, a.patience, s,
                                           init_from, J.ARCHZOO_RUNS, False, ["opt10b", "patch_mask", a.mode, f"{nf}f", arm],
                                           objective=(f"Option 10B honest final: masked-patch {arm} ({a.mode}, {nf}f) seed {s}; "
                                                      f"arch/lr chosen on val chr6 only; budget {a.epochs} ep / patience {a.patience}")))
    J.write_jobs(os.path.join(out_dir, "jobs.json"), jobs, f"Option 10B finals ({a.epochs} ep / patience {a.patience}, honest)", a.concurrency)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("bert-confirm")
    b.add_argument("--study", default="opt10_bert_10f"); b.add_argument("--out_stage", default="opt10_bert_confirm")
    b.add_argument("--top", type=int, default=2); b.add_argument("--flip-rt2", action="store_true")
    b.add_argument("--epochs", type=int, default=100); b.add_argument("--patience", type=int, default=20)
    b.add_argument("--seed", type=int, default=42); b.add_argument("--concurrency", type=int, default=2)
    b = sub.add_parser("bert-finals")
    b.add_argument("--config", required=True, help="JSON dict or path to a JSON file with a 'config' key")
    b.add_argument("--out_stage", default="opt10_bert_finals"); b.add_argument("--nfs", nargs="+", default=[10, 9])
    b.add_argument("--modes", nargs="+", default=["teacher_history", "plain"])
    b.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44]); b.add_argument("--seq_len", type=int, default=32)
    b.add_argument("--lr", type=float, required=True); b.add_argument("--wd", type=float, required=True)
    b.add_argument("--batch", type=int, default=256); b.add_argument("--epochs", type=int, default=100)
    b.add_argument("--patience", type=int, default=20); b.add_argument("--concurrency", type=int, default=3)
    b = sub.add_parser("patch-pretrain")
    b.add_argument("--configs", required=True, help="JSON list of arch configs (+ optional n_features/lr/epochs)")
    b.add_argument("--out_stage", default="pretrain"); b.add_argument("--seq_len", type=int, default=32)
    b.add_argument("--epochs", type=int, default=40); b.add_argument("--ckpt_epochs", type=str, default="10,20")
    b.add_argument("--seed", type=int, default=42); b.add_argument("--concurrency", type=int, default=3)
    b = sub.add_parser("patch-ft-hpo")
    b.add_argument("--jobs_spec", required=True); b.add_argument("--out_stage", default="opt10b_ft_trials")
    b.add_argument("--epochs", type=int, default=45); b.add_argument("--patience", type=int, default=12)
    b.add_argument("--seed", type=int, default=42); b.add_argument("--concurrency", type=int, default=3)
    b = sub.add_parser("patch-finals")
    b.add_argument("--config", required=True); b.add_argument("--init_map", required=True)
    b.add_argument("--out_stage", default="opt10b_finals"); b.add_argument("--mode", default="teacher_history")
    b.add_argument("--nfs", nargs="+", default=[10, 9]); b.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    b.add_argument("--seq_len", type=int, default=32); b.add_argument("--lr", type=float, required=True)
    b.add_argument("--wd", type=float, default=0.01); b.add_argument("--batch", type=int, default=256)
    b.add_argument("--epochs", type=int, default=70); b.add_argument("--patience", type=int, default=18)
    b.add_argument("--concurrency", type=int, default=3)
    a = ap.parse_args()
    return {"bert-confirm": cmd_bert_confirm, "bert-finals": cmd_bert_finals, "patch-pretrain": cmd_patch_pretrain,
            "patch-ft-hpo": cmd_patch_ft_hpo, "patch-finals": cmd_patch_finals}[a.cmd](a) or 0


if __name__ == "__main__":
    sys.exit(main())
