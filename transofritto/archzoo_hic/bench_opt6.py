#!/usr/bin/env python
"""Memory / throughput benchmark for Option 6 (multi-scale windowed transformer variants).

Worker mode times ``--steps`` synthetic training steps (forward + KL loss + backward +
grad-clip, one batch of 128 windows = one bin per window, teacher-history mode, frozen
teacher) and prints a JSON line (ms/step, windows/s, s/epoch of 363 steps, RSS, MPS driver
memory).  Parent mode launches 1..K workers concurrently and writes
``runs/archzoo/_bench/BENCH_OPT6.md`` + ``bench_opt6.json``.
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
BATCH = 128
STEPS_PER_EPOCH = 363

BASE = {"d_model": 64, "n_heads": 4, "e_layers": 2, "d_ff": 128, "patch_len": 8, "patch_stride": 4,
        "scales": [[10, 8], [100, 8]], "dropout": 0.1, "seq_len": 32}
CONFIGS: Dict[str, Dict[str, Any]] = {
    "ms_patch_abs_concat_d64_e2": dict(BASE, pos_enc="abs", fusion="concat"),
    "ms_patch_rope_concat_d64_e2": dict(BASE, pos_enc="rope", fusion="concat"),
    "ms_patch_alibi_concat_d64_e2": dict(BASE, pos_enc="alibi", fusion="concat"),
    "ms_patch_rope_gate_d64_e2": dict(BASE, pos_enc="rope", fusion="gate"),
    "ms_patch_alibi_gate_d64_e2": dict(BASE, pos_enc="alibi", fusion="gate"),
    "ms_patch_rope_concat_d128_e3": dict(BASE, pos_enc="rope", fusion="concat", d_model=128, e_layers=3, d_ff=256),
    "ms_inv_d64_e2": {"fine_mode": "inv", "d_model": 64, "n_heads": 4, "e_layers": 2, "d_ff": 128,
                      "scales": [[10, 8], [100, 8]], "dropout": 0.1, "seq_len": 32},
}


def _rss_mb() -> float:
    try:
        import psutil
        return psutil.Process(os.getpid()).memory_info().rss / 1024 ** 2
    except Exception:
        return float("nan")


def _peak_rss_mb() -> float:
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024 ** 2


def worker(args) -> int:
    os.environ.setdefault("PYTHONPATH", str(REPO_DIR))
    import torch
    import torch.nn.functional as F
    from transofritto.archzoo_hic.ms_model import build_ms_window_model
    from transofritto.multiarch_hic.teacher import load_frozen_teacher

    if args.device == "cpu":
        torch.set_num_threads(int(args.cpu_threads))
    dev = torch.device(args.device)
    cfg = CONFIGS[args.config]
    nf = 10
    ntok = sum(n for _, n in cfg.get("scales", []))
    teacher, _ = load_frozen_teacher("H1")
    model = build_ms_window_model(nf, cfg, teacher=teacher, mode="teacher_history").to(dev)
    xf = torch.randn(BATCH, 32, nf, device=dev)
    co = torch.randn(BATCH, ntok, nf, device=dev)
    cm = (torch.rand(BATCH, ntok, device=dev) > 0.1).float()
    th = torch.softmax(torch.randn(BATCH, 17, 16, device=dev), -1)     # precomputed teacher history [B,17,16]
    y = torch.softmax(torch.randn(BATCH, 16, device=dev), -1)

    def step():
        o = model(xf, co, cm, th)
        loss = F.kl_div(o, y, reduction="batchmean")
        model.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        for p in model.parameters():
            if p.grad is not None:
                p.grad.mul_(0.0)

    for _ in range(max(2, args.warmup)):
        step()
        if dev.type == "mps":
            torch.mps.synchronize()
    rss0 = _rss_mb()
    if dev.type == "mps":
        try:
            torch.mps.reset_peak_memory()
        except Exception:
            pass
    t0 = time.time()
    for _ in range(int(args.steps)):
        step()
    if dev.type == "mps":
        torch.mps.synchronize()
    sec = (time.time() - t0) / int(args.steps)
    out = {"config": args.config, "device": args.device,
           "cpu_threads": (int(args.cpu_threads) if args.device == "cpu" else None),
           "params_total": int(sum(p.numel() for p in model.parameters())),
           "params_trainable": int(sum(p.numel() for p in model.parameters() if p.requires_grad)),
           "batch": BATCH, "ms_per_step": 1000.0 * sec, "windows_per_s": BATCH / sec,
           "epoch_sec": STEPS_PER_EPOCH * sec, "rss_mb": round(rss0, 1),
           "peak_rss_mb": round(_peak_rss_mb(), 1)}
    if dev.type == "mps":
        try:
            out["mps_driver_mb"] = round(torch.mps.driver_allocated_memory() / 1024 ** 2, 1)
        except Exception:
            pass
    print("BENCH_JSON " + json.dumps(out), flush=True)
    return 0


def run_group(config: str, device: str, workers: int, cpu_threads: int, steps: int, warmup: int) -> Dict[str, Any]:
    procs = []
    t0 = time.time()
    for _ in range(workers):
        cmd = [sys.executable, os.path.abspath(__file__), "--worker", "--config", config, "--device", device,
               "--cpu_threads", str(cpu_threads), "--steps", str(steps), "--warmup", str(warmup)]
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
        return {"config": config, "device": device, "workers": workers, "error": res[0].get("error")}
    agg = sum(r["windows_per_s"] for r in ok)
    return {"config": config, "device": device, "workers": workers,
            "cpu_threads": (cpu_threads if device == "cpu" else None),
            "params_total": ok[0]["params_total"], "params_trainable": ok[0]["params_trainable"],
            "ms_per_step_mean": sum(r["ms_per_step"] for r in ok) / len(ok),
            "windows_per_s_per_proc": ok[0]["windows_per_s"], "agg_windows_per_s": agg,
            "agg_epoch_sec": STEPS_PER_EPOCH * BATCH / agg,
            "peak_rss_mb_sum": sum(r["peak_rss_mb"] for r in ok),
            "peak_rss_mb_max": max(r["peak_rss_mb"] for r in ok),
            "mps_driver_mb_max": max([r.get("mps_driver_mb", 0) for r in ok] or [0]),
            "wall_sec": wall, "n_ok": len(ok)}


def parent(args) -> int:
    os.makedirs(BENCH_DIR, exist_ok=True)
    groups: List[Dict[str, Any]] = []
    plan = json.loads(args.plan) if args.plan else None
    if plan is None:
        plan = []
        for cname in CONFIGS:
            plan += [
                {"config": cname, "device": "mps", "workers": 1},
                {"config": cname, "device": "mps", "workers": 3},
            ]
    for g in plan:
        r = run_group(g["config"], g["device"], int(g.get("workers", 1)), int(g.get("cpu_threads", 1)),
                      int(args.steps), int(args.warmup))
        r["cpu_threads_arg"] = g.get("cpu_threads")
        groups.append(r)
        print(f"[bench] {g['config']} {g['device']} w={g.get('workers', 1)}: "
              f"ms/step {r.get('ms_per_step_mean', float('nan')):.1f} agg {r.get('agg_windows_per_s', 0):.0f} win/s "
              f"epoch {r.get('agg_epoch_sec', float('nan')):.1f}s rss_sum {r.get('peak_rss_mb_sum', 0):.0f}MB "
              f"mps_drv {r.get('mps_driver_mb_max', 0):.0f}MB", flush=True)
    out = {"created_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "batch": BATCH, "steps_per_epoch": STEPS_PER_EPOCH,
           "steps_per_worker": args.steps, "groups": groups}
    with open(os.path.join(BENCH_DIR, "bench_opt6.json"), "w") as f:
        json.dump(out, f, indent=2)
    lines = ["# Option 6 benchmark — multi-scale windowed transformer on Apple M3 16 GB", "",
             f"Generated {out['created_at']} by `bench_opt6.py` ({args.steps} timed steps per worker; "
             f"batch {BATCH} windows, teacher_history mode, frozen teacher included).",
             f"Training epoch = {STEPS_PER_EPOCH} steps = 46,584 windows.", "",
             "| config | params (trainable) | device | procs | ms/step | agg windows/s | agg s/epoch | peak RSS sum MB | MPS driver MB |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in groups:
        if "error" in r:
            lines.append(f"| {r['config']} | | {r['device']} | {r.get('workers')} | ERROR: {str(r['error'])[:100]} | | | | |")
            continue
        lines.append(f"| {r['config']} | {r['params_total']:,} ({r['params_trainable']:,}) | {r['device']} | {r['workers']} | "
                     f"{r['ms_per_step_mean']:.1f} | {r['agg_windows_per_s']:.0f} | {r['agg_epoch_sec']:.2f} | "
                     f"{r['peak_rss_mb_sum']:.0f} | {r.get('mps_driver_mb_max', 0):.0f} |")
    lines += ["", "Notes:",
              "- ms/step includes the frozen 9-feature Soffritto teacher forward for the 17-step teacher history.",
              "- RSS is the sum of per-process peak RSS (upper bound of resident memory of the whole group); MPS driver MB "
              "is `torch.mps.driver_allocated_memory()` of one worker (shared by all MPS processes).",
              "- 'agg s/epoch' = wall time of one training epoch (46,584 windows) at the measured aggregate throughput; "
              "the per-epoch val chr6 pass (3,310 windows) is not included (a fraction of an epoch)."]
    with open(os.path.join(BENCH_DIR, "BENCH_OPT6.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("wrote", os.path.join(BENCH_DIR, "BENCH_OPT6.md"))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--config", type=str, default="ms_patch_rope_concat_d64_e2")
    ap.add_argument("--device", type=str, default="mps")
    ap.add_argument("--cpu_threads", type=int, default=1)
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--plan", type=str, default=None)
    a = ap.parse_args(argv)
    if a.worker:
        return worker(a)
    return parent(a)


if __name__ == "__main__":
    sys.exit(main())
