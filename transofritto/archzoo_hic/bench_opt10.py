#!/usr/bin/env python
"""Memory / throughput benchmark for Option 10 (windowed GenomicBERT + masked-patch models).

Worker mode times ``--steps`` synthetic training steps (forward + KL loss (or masked-patch MSE)
+ backward + grad-clip) for one config / batch size on MPS and prints a JSON line
(ms/step, windows/s, epoch seconds = 46584 windows / windows_per_s, peak RSS, MPS driver memory).
Parent mode launches 1..K workers concurrently and writes
``runs/archzoo/_bench/BENCH_OPT10.md`` + ``bench_opt10.json``.

Used to choose the HPO batch size / concurrency: see the report.
"""
from __future__ import annotations

import argparse
import json
import os
import resource
import subprocess
import sys
import time
from typing import Any, Dict, List

if __package__ in (None, ""):
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
    __package__ = "transofritto.archzoo_hic"

from transofritto.archzoo_hic.paths import ARCHZOO_RUNS_DIR, PROJECT_DIR, REPO_DIR  # noqa: E402

BENCH_DIR = os.path.join(str(ARCHZOO_RUNS_DIR), "_bench")
WINDOWS_PER_EPOCH = 46584

# name -> (kind, arch_config, seq_len, n_features, mode)
CONFIGS: Dict[str, Dict[str, Any]] = {
    "bert_d64_e2_s32": {"kind": "bert", "seq_len": 32, "arch": {"d_model": 64, "num_layers": 2, "n_heads": 4, "d_ff": 256, "dropout": 0.1, "rt2_concat": True, "norm_first": True}},
    "bert_d128_e3_s32": {"kind": "bert", "seq_len": 32, "arch": {"d_model": 128, "num_layers": 3, "n_heads": 4, "d_ff": 512, "dropout": 0.1, "rt2_concat": True, "norm_first": True}},
    "bert_d256_e4_s32": {"kind": "bert", "seq_len": 32, "arch": {"d_model": 256, "num_layers": 4, "n_heads": 4, "d_ff": 512, "dropout": 0.1, "rt2_concat": True, "norm_first": True}},
    "bert_d256_e6_s32": {"kind": "bert", "seq_len": 32, "arch": {"d_model": 256, "num_layers": 6, "n_heads": 8, "d_ff": 1024, "dropout": 0.1, "rt2_concat": True, "norm_first": False}},
    "bert_d128_e3_s128": {"kind": "bert", "seq_len": 128, "arch": {"d_model": 128, "num_layers": 3, "n_heads": 4, "d_ff": 512, "dropout": 0.1, "rt2_concat": True, "norm_first": True}},
    "patch_pre_p8s2_d64_e2": {"kind": "patch_pre", "seq_len": 32, "arch": {"patch_len": 8, "stride": 2, "d_model": 64, "n_layers": 2, "n_heads": 4, "d_ff": 256, "dropout": 0.1, "norm_first": True, "mask_ratio": 0.4}},
    "patch_ft_p8s2_d64_e2": {"kind": "patch_ft", "seq_len": 32, "arch": {"patch_len": 8, "stride": 2, "d_model": 64, "n_layers": 2, "n_heads": 4, "d_ff": 256, "dropout": 0.1, "norm_first": True, "mask_ratio": 0.4}},
}
DEFAULT_PLAN = [
    {"config": "bert_d64_e2_s32", "batch": 128, "workers": 1},
    {"config": "bert_d64_e2_s32", "batch": 256, "workers": 1},
    {"config": "bert_d64_e2_s32", "batch": 256, "workers": 3},
    {"config": "bert_d64_e2_s32", "batch": 256, "workers": 4},
    {"config": "bert_d64_e2_s32", "batch": 512, "workers": 1},
    {"config": "bert_d128_e3_s32", "batch": 128, "workers": 1},
    {"config": "bert_d128_e3_s32", "batch": 256, "workers": 1},
    {"config": "bert_d128_e3_s32", "batch": 256, "workers": 3},
    {"config": "bert_d128_e3_s32", "batch": 512, "workers": 1},
    {"config": "bert_d256_e4_s32", "batch": 256, "workers": 1},
    {"config": "bert_d256_e4_s32", "batch": 512, "workers": 1},
    {"config": "bert_d256_e6_s32", "batch": 256, "workers": 1},
    {"config": "bert_d128_e3_s128", "batch": 128, "workers": 1},
    {"config": "bert_d128_e3_s128", "batch": 256, "workers": 1},
    {"config": "patch_pre_p8s2_d64_e2", "batch": 256, "workers": 1},
    {"config": "patch_pre_p8s2_d64_e2", "batch": 256, "workers": 3},
    {"config": "patch_pre_p8s2_d64_e2", "batch": 512, "workers": 1},
    {"config": "patch_ft_p8s2_d64_e2", "batch": 256, "workers": 1},
    {"config": "patch_ft_p8s2_d64_e2", "batch": 256, "workers": 3},
]


def _peak_rss_mb() -> float:
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024 ** 2


def _rss_mb() -> float:
    try:
        import psutil
        return psutil.Process(os.getpid()).memory_info().rss / 1024 ** 2
    except Exception:
        return float("nan")


def worker(args) -> int:
    os.environ.setdefault("PYTHONPATH", str(REPO_DIR))
    import torch
    import torch.nn.functional as F
    from transofritto.archzoo_hic.bert_window import build_bert_window_model
    from transofritto.archzoo_hic.patch_mask import build_patch_finetune, build_patch_pretrainer

    dev = torch.device(args.device)
    spec = CONFIGS[args.config]
    B = int(args.batch)
    nf = 10
    L = int(spec["seq_len"])
    x = torch.randn(B, L, nf, device=dev)
    y = torch.softmax(torch.randn(B, 16, device=dev), -1)
    th = torch.softmax(torch.randn(B, 17, 16, device=dev), -1)
    if spec["kind"] == "bert":
        model = build_bert_window_model(nf, "teacher_history", arch_hparams=spec["arch"], seq_len=L).to(dev)
        params = sum(p.numel() for p in model.parameters())
        gen = None
    elif spec["kind"] == "patch_ft":
        model = build_patch_finetune(spec["arch"], nf, mode="teacher_history", seq_len=L).to(dev)
        params = sum(p.numel() for p in model.parameters())
        gen = None
    else:
        model = build_patch_pretrainer(spec["arch"], nf, seq_len=L).to(dev)
        params = sum(p.numel() for p in model.parameters())
        gen = torch.Generator(device=dev)
        gen.manual_seed(42)

    def step():
        if spec["kind"] == "patch_pre":
            loss, _ = model.masked_mse(x, float(spec["arch"]["mask_ratio"]), generator=gen)
        else:
            o = model(x, None, None, th)
            loss = F.kl_div(o, y, reduction="batchmean")
        model.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        for p in model.parameters():
            if p.grad is not None:
                p.grad.mul_(0.0)

    for _ in range(max(2, args.warmup)):
        step()
        if dev.type == "mps":
            torch.mps.synchronize()
    rss0 = _rss_mb()
    t0 = time.time()
    for _ in range(int(args.steps)):
        step()
    if dev.type == "mps":
        torch.mps.synchronize()
    sec = (time.time() - t0) / int(args.steps)
    steps_per_epoch = int(WINDOWS_PER_EPOCH // B)
    out = {"config": args.config, "kind": spec["kind"], "device": args.device, "batch": B, "seq_len": L,
           "params_total": int(params), "steps_per_epoch": steps_per_epoch, "ms_per_step": 1000.0 * sec,
           "windows_per_s": B / sec, "epoch_sec": steps_per_epoch * sec, "rss_mb": round(rss0, 1),
           "peak_rss_mb": round(_peak_rss_mb(), 1)}
    if dev.type == "mps":
        try:
            out["mps_driver_mb"] = round(torch.mps.driver_allocated_memory() / 1024 ** 2, 1)
        except Exception:
            pass
    print("BENCH_JSON " + json.dumps(out), flush=True)
    return 0


def run_group(config: str, batch: int, device: str, workers: int, steps: int, warmup: int) -> Dict[str, Any]:
    procs = []
    t0 = time.time()
    for _ in range(workers):
        cmd = [sys.executable, os.path.abspath(__file__), "--worker", "--config", config, "--device", device,
               "--batch", str(batch), "--steps", str(steps), "--warmup", str(warmup)]
        procs.append(subprocess.Popen(cmd, cwd=PROJECT_DIR, env=dict(os.environ, PYTHONPATH=str(REPO_DIR)),
                                      stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True))
    res = []
    for p in procs:
        o, e = p.communicate()
        line = [ln for ln in o.splitlines() if ln.startswith("BENCH_JSON ")]
        res.append(json.loads(line[0][len("BENCH_JSON "):]) if line else {"error": e[-500:] or o[-500:]})
    wall = time.time() - t0
    ok = [r for r in res if "error" not in r]
    if not ok:
        return {"config": config, "batch": batch, "device": device, "workers": workers, "error": res[0].get("error")}
    agg = sum(r["windows_per_s"] for r in ok)
    return {"config": config, "batch": batch, "device": device, "workers": workers,
            "params_total": ok[0]["params_total"], "steps_per_epoch": ok[0]["steps_per_epoch"],
            "ms_per_step_mean": sum(r["ms_per_step"] for r in ok) / len(ok),
            "windows_per_s_per_proc": ok[0]["windows_per_s"], "agg_windows_per_s": agg,
            "agg_epoch_sec": WINDOWS_PER_EPOCH / agg,
            "peak_rss_mb_sum": sum(r["peak_rss_mb"] for r in ok), "peak_rss_mb_max": max(r["peak_rss_mb"] for r in ok),
            "mps_driver_mb_max": max([r.get("mps_driver_mb", 0) for r in ok] or [0]),
            "wall_sec": wall, "n_ok": len(ok)}


def parent(args) -> int:
    os.makedirs(BENCH_DIR, exist_ok=True)
    plan = json.loads(args.plan) if args.plan else DEFAULT_PLAN
    groups: List[Dict[str, Any]] = []
    for g in plan:
        r = run_group(g["config"], int(g.get("batch", 128)), g.get("device", "mps"), int(g.get("workers", 1)),
                      int(args.steps), int(args.warmup))
        groups.append(r)
        print(f"[bench] {g['config']} b{g.get('batch', 128)} w={g.get('workers', 1)}: "
              f"ms/step {r.get('ms_per_step_mean', float('nan')):.1f} agg {r.get('agg_windows_per_s', 0):.0f} win/s "
              f"epoch {r.get('agg_epoch_sec', float('nan')):.1f}s rss_sum {r.get('peak_rss_mb_sum', 0):.0f}MB "
              f"mps_drv {r.get('mps_driver_mb_max', 0):.0f}MB", flush=True)
    out = {"created_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "steps_per_worker": args.steps, "groups": groups}
    with open(os.path.join(BENCH_DIR, "bench_opt10.json"), "w") as f:
        json.dump(out, f, indent=2)
    lines = ["# Option 10 benchmark — GenomicBERT + masked-patch models on Apple M3 16 GB (MPS)", "",
             f"Generated {out['created_at']} by `bench_opt10.py` ({args.steps} timed steps per worker, synthetic "
             "10-feature windows, teacher_history mode with precomputed teacher history).",
             f"Training epoch = 46,584 windows (steps/epoch = 46584 / batch).", "",
             "| config | batch | params | procs | ms/step | agg windows/s | agg s/epoch | peak RSS sum MB | MPS driver MB |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in groups:
        if "error" in r:
            lines.append(f"| {r['config']} | {r.get('batch')} | | {r.get('workers')} | ERROR: {str(r['error'])[:100]} | | | | |")
            continue
        lines.append(f"| {r['config']} | {r['batch']} | {r['params_total']:,} | {r['workers']} | {r['ms_per_step_mean']:.1f} | "
                     f"{r['agg_windows_per_s']:.0f} | {r['agg_epoch_sec']:.2f} | {r['peak_rss_mb_sum']:.0f} | {r['mps_driver_mb_max']:.0f} |")
    lines += ["", "Notes:",
              "- ms/step = forward + loss + backward + grad-clip for one batch (synthetic tensors); no data-loader or val pass.",
              "- RSS = sum of per-process peak RSS (upper bound of the group's resident memory); MPS driver MB = "
              "`torch.mps.driver_allocated_memory()` of one worker (shared device allocator).",
              "- 'agg s/epoch' = 46,584 windows at the measured aggregate throughput (the val chr6 pass of 3,310 windows is extra)."]
    with open(os.path.join(BENCH_DIR, "BENCH_OPT10.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("wrote", os.path.join(BENCH_DIR, "BENCH_OPT10.md"))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--config", type=str, default="bert_d128_e3_s32")
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--device", type=str, default="mps")
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--plan", type=str, default=None)
    a = ap.parse_args(argv)
    if a.worker:
        return worker(a)
    return parent(a)


if __name__ == "__main__":
    sys.exit(main())
