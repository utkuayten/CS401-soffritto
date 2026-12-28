#!/usr/bin/env python
"""Memory / throughput benchmark for the Option 5 backbones (ModernTCN / TSMixer / DLinear)
and the Option 4b TimeMixer+EMA add-on config.

Worker mode (``--worker``) times ``--steps`` synthetic training steps (forward + KL loss +
backward + AdamW step) for one architecture config on one device and prints a JSON line
(ms/step, bins/s, seconds per training epoch of 47,224 bins, RSS, peak RSS, MPS driver
memory).  Parent mode launches 1..K workers concurrently as separate processes, and writes
``runs/archzoo/_bench/BENCH_OPT5.md`` + ``bench_opt5.json``.

Synthetic step geometry:
  * moderntcn: one full chromosome forward/backward per step with length ``L = 2200`` bins
    (the mean H1 chromosome length 47,224 / 22 = 2,147 bins); 22 steps = one epoch.
  * tsmixer / dlinear / timemixer: ``batch_size=8`` segments of ``seg_len`` bins; one epoch
    of 47,224 bins = 47,224 / (batch * seg) steps.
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
TRAIN_BINS = 47224
MTCN_STEP_LEN = 2200          # mean H1 chromosome length (bins)
MTCN_STEPS_PER_EPOCH = 22     # one step per training chromosome

CONFIGS: Dict[str, Dict[str, Any]] = {
    "mtcn_d32-64_b2-2_k51-51": {"arch": "moderntcn", "arch_config": {"dims": [32, 64], "num_blocks": [2, 2], "large_size": [51, 51]}, "batch_size": 1},
    "mtcn_d24-48_b1-1_k31-31_ff2": {"arch": "moderntcn", "arch_config": {"dims": [24, 48], "num_blocks": [1, 1], "large_size": [31, 31], "ffn_ratio": 2.0}, "batch_size": 1},
    "mtcn_d48-96_b2-2_k51-51": {"arch": "moderntcn", "arch_config": {"dims": [48, 96], "num_blocks": [2, 2], "large_size": [51, 51]}, "batch_size": 1},
    "tsm_d128_e4_S256": {"arch": "tsmixer", "arch_config": {"seg_len": 256, "d_model": 128, "e_layers": 4, "dropout": 0.1}, "batch_size": 8},
    "tsm_d128_e4_S512": {"arch": "tsmixer", "arch_config": {"seg_len": 512, "d_model": 128, "e_layers": 4, "dropout": 0.1}, "batch_size": 8},
    "tsm_d256_e4_S512": {"arch": "tsmixer", "arch_config": {"seg_len": 512, "d_model": 256, "e_layers": 4, "dropout": 0.1}, "batch_size": 8},
    "dlin_S256": {"arch": "dlinear", "arch_config": {"seg_len": 256, "moving_avg": 25, "individual": False}, "batch_size": 8},
    "dlin_S512_ind0": {"arch": "dlinear", "arch_config": {"seg_len": 512, "moving_avg": 25, "individual": False}, "batch_size": 8},
    "dlin_S512_ind1": {"arch": "dlinear", "arch_config": {"seg_len": 512, "moving_avg": 25, "individual": True}, "batch_size": 8},
    "tm_d64_e4_sc3_ma7_S512_ff4_res1_hdfinest_dr0.1": {"arch": "timemixer", "arch_config": {"d_model": 64, "e_layers": 4, "n_scales": 3, "moving_avg": 7, "seg_len": 512, "d_ff_factor": 4.0, "head_mode": "finest", "residual": True, "dropout": 0.1}, "batch_size": 8},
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
    from transofritto.archzoo_hic.train_fullchrom_seq import build_model, count_params

    if args.device == "cpu":
        torch.set_num_threads(int(args.cpu_threads))
    dev = torch.device(args.device)
    c = CONFIGS[args.config]
    model = build_model(c["arch"], 9, c["arch_config"]).to(dev)
    nfeat = 9
    if c["arch"] == "moderntcn":
        S = int(args.mtcn_len)
        x = torch.randn(1, S, nfeat, device=dev)
        y = torch.softmax(torch.randn(1, S, 16, device=dev), -1)
        steps_per_epoch = MTCN_STEPS_PER_EPOCH
        batch = 1
    else:
        S = int(c["arch_config"]["seg_len"])
        B = int(c["batch_size"])
        x = torch.randn(B, S, nfeat, device=dev)
        y = torch.softmax(torch.randn(B, S, 16, device=dev), -1)
        steps_per_epoch = TRAIN_BINS / (B * S)
        batch = B
    bins_step = int(batch * S)

    def step():
        o = model(x)
        loss = F.kl_div(o.reshape(-1, 16), y.reshape(-1, 16), reduction="batchmean")
        model.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        for p in model.parameters():
            if p.grad is not None:
                p.grad.mul_(0.0)   # keep the graph work; no optimiser state needed for timing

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
    out = {"config": args.config, "arch": c["arch"], "device": args.device,
           "cpu_threads": (int(args.cpu_threads) if args.device == "cpu" else None),
           "chunk_or_seg": S, "batch_size": batch,
           "params": count_params(model)["params_total"],
           "ms_per_step": 1000.0 * sec, "bins_per_step": bins_step,
           "bins_per_s": bins_step / sec, "epoch_sec": steps_per_epoch * sec,
           "rss_mb": round(rss0, 1), "peak_rss_mb": round(_peak_rss_mb(), 1)}
    if dev.type == "mps":
        try:
            out["mps_driver_mb"] = round(torch.mps.driver_allocated_memory() / 1024 ** 2, 1)
        except Exception:
            pass
    print("BENCH_JSON " + json.dumps(out), flush=True)
    return 0


def run_group(config: str, device: str, workers: int, cpu_threads: int, steps: int, warmup: int,
              mtcn_len: int) -> Dict[str, Any]:
    procs = []
    t0 = time.time()
    for w in range(workers):
        cmd = [sys.executable, os.path.abspath(__file__), "--worker", "--config", config, "--device", device,
               "--cpu_threads", str(cpu_threads), "--steps", str(steps), "--warmup", str(warmup),
               "--mtcn_len", str(mtcn_len)]
        procs.append(subprocess.Popen(cmd, cwd=PROJECT_DIR, env=dict(os.environ, PYTHONPATH=str(REPO_DIR)),
                                      stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True))
    res = []
    for p in procs:
        o, e = p.communicate()
        line = [ln for ln in o.splitlines() if ln.startswith("BENCH_JSON ")]
        if not line:
            res.append({"error": e[-500:] or o[-500:]})
        else:
            res.append(json.loads(line[0][len("BENCH_JSON "):]))
    wall = time.time() - t0
    ok = [r for r in res if "error" not in r]
    if not ok:
        return {"config": config, "device": device, "workers": workers, "cpu_threads": cpu_threads,
                "error": res[0].get("error")}
    agg_bins_s = sum(r["bins_per_s"] for r in ok)
    return {"config": config, "arch": ok[0]["arch"], "device": device, "workers": workers,
            "cpu_threads": (cpu_threads if device == "cpu" else None),
            "params": ok[0]["params"], "chunk_or_seg": ok[0]["chunk_or_seg"], "batch_size": ok[0]["batch_size"],
            "ms_per_step_mean": sum(r["ms_per_step"] for r in ok) / len(ok),
            "ms_per_step_max": max(r["ms_per_step"] for r in ok),
            "bins_per_s_per_proc": ok[0]["bins_per_s"], "agg_bins_per_s": agg_bins_s,
            "agg_epoch_sec": TRAIN_BINS / agg_bins_s,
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
            arch = CONFIGS[cname]["arch"]
            if arch == "moderntcn":
                plan += [
                    {"config": cname, "device": "mps", "workers": 1},
                    {"config": cname, "device": "mps", "workers": 3},
                ]
            elif arch == "timemixer":
                plan += [
                    {"config": cname, "device": "mps", "workers": 1},
                    {"config": cname, "device": "mps", "workers": 3},
                ]
            else:
                plan += [
                    {"config": cname, "device": "mps", "workers": 1},
                    {"config": cname, "device": "mps", "workers": 3},
                    {"config": cname, "device": "cpu", "workers": 1, "cpu_threads": 1},
                ]
    for g in plan:
        r = run_group(g["config"], g["device"], int(g.get("workers", 1)), int(g.get("cpu_threads", 1)),
                      int(args.steps), int(args.warmup), int(args.mtcn_len))
        r["cpu_threads_arg"] = g.get("cpu_threads")
        groups.append(r)
        print(f"[bench] {g['config']} {g['device']} w={g.get('workers', 1)}: "
              f"ms/step {r.get('ms_per_step_mean', float('nan')):.1f} agg {r.get('agg_bins_per_s', 0):.0f} bins/s "
              f"epoch {r.get('agg_epoch_sec', float('nan')):.2f}s rss_sum {r.get('peak_rss_mb_sum', 0):.0f}MB "
              f"mps_drv {r.get('mps_driver_mb_max', 0):.0f}MB", flush=True)
    out = {"created_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "train_bins": TRAIN_BINS,
           "steps_per_worker": args.steps, "mtcn_step_len": args.mtcn_len, "groups": groups}
    with open(os.path.join(BENCH_DIR, "bench_opt5.json"), "w") as f:
        json.dump(out, f, indent=2)
    lines = ["# Option 5 benchmark — ModernTCN / TSMixer / DLinear (+ TimeMixer EMA config) on Apple M3 16 GB", "",
             f"Generated {out['created_at']} by `bench_opt5.py` ({args.steps} timed steps per worker).",
             f"Training epoch = 47,224 bins (train chr1..22 \\ {{6,9}}). moderntcn synthetic step = one full "
             f"chromosome of {args.mtcn_len} bins (mean H1 chromosome length), 22 steps/epoch. CPU = `torch.set_num_threads(k)`.", "",
             "| config | arch | params | chunk/seg | batch | device | procs | threads/proc | ms/step | agg bins/s | agg s/epoch | peak RSS sum MB | MPS driver MB |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in groups:
        if "error" in r:
            lines.append(f"| {r['config']} | | | | | {r['device']} | {r.get('workers')} | | ERROR: {r['error'][:120]} | | | | |")
            continue
        lines.append(f"| {r['config']} | {r['arch']} | {r['params']:,} | {r['chunk_or_seg']} | {r['batch_size']} | {r['device']} | "
                     f"{r['workers']} | {r.get('cpu_threads_arg') or '-'} | {r['ms_per_step_mean']:.1f} | {r['agg_bins_per_s']:.0f} | "
                     f"{r['agg_epoch_sec']:.2f} | {r['peak_rss_mb_sum']:.0f} | {r.get('mps_driver_mb_max', 0):.0f} |")
    lines += ["", "Notes:",
              "- RSS is the sum of per-process peak RSS (upper bound of resident memory of the whole group).",
              "- MPS driver MB is `torch.mps.driver_allocated_memory()` of one worker (MPS memory is shared by all MPS processes on the device).",
              "- moderntcn steps process one whole chromosome (batch 1); segment steps process `batch_size` segments of `seg_len` bins.",
              "- 'agg s/epoch' is the wall time one training epoch of 47,224 bins would take at the measured aggregate throughput (ignores per-epoch val eval)."]
    with open(os.path.join(BENCH_DIR, "BENCH_OPT5.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("wrote", os.path.join(BENCH_DIR, "BENCH_OPT5.md"))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--config", type=str, default="mtcn_d32-64_b2-2_k51-51")
    ap.add_argument("--device", type=str, default="mps")
    ap.add_argument("--cpu_threads", type=int, default=1)
    ap.add_argument("--steps", type=int, default=6)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--mtcn_len", type=int, default=MTCN_STEP_LEN)
    ap.add_argument("--plan", type=str, default=None, help="JSON list of {config, device, workers, cpu_threads}")
    a = ap.parse_args(argv)
    if a.worker:
        return worker(a)
    return parent(a)


if __name__ == "__main__":
    sys.exit(main())
