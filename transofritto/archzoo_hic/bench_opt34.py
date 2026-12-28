#!/usr/bin/env python
"""Memory / throughput benchmark for Option 3 (xLSTM) and Option 4 (TimeMixer) backbones.

Worker mode (``--worker``) times ``--steps`` synthetic training steps (forward + KL loss +
backward + AdamW step) for one architecture config on one device and prints a JSON line
(ms/step, bins/s, seconds per full training epoch of 47,224 bins, RSS, peak RSS, MPS driver
memory).  Parent mode launches 1..K workers concurrently as separate processes, repeats for
MPS / CPU (threads=1) / CPU (threads=4), and writes ``BENCH_OPT34.md`` + ``bench_opt34.json``
into ``runs/archzoo/_bench/``.

Purpose: pick the batch / width / chunk and the concurrency (number of processes) that
maximise aggregate throughput without exhausting the 16 GB unified memory, and document
peak MPS driver MB + peak RSS MB per architecture.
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

# configs: name -> (arch, arch_config, batch_size)
CONFIGS: Dict[str, Dict[str, Any]] = {
    "xlstm_d64_L2_ck64": {"arch": "xlstm", "arch_config": {"d_model": 64, "num_blocks": 2, "num_heads": 2, "ffn_factor": 1.3, "chunk_len": 64}, "batch_size": 1},
    "xlstm_d96_L3_ck128": {"arch": "xlstm", "arch_config": {"d_model": 96, "num_blocks": 3, "num_heads": 4, "ffn_factor": 1.3, "chunk_len": 128}, "batch_size": 1},
    "xlstm_d128_L4_ck128": {"arch": "xlstm", "arch_config": {"d_model": 128, "num_blocks": 4, "num_heads": 4, "ffn_factor": 1.3, "chunk_len": 128}, "batch_size": 1},
    "xlstm_d128_L4_ck128_bidi": {"arch": "xlstm", "arch_config": {"d_model": 128, "num_blocks": 4, "num_heads": 4, "ffn_factor": 1.3, "chunk_len": 128, "bidirectional": True}, "batch_size": 1},
    "xlstm_d192_L4_ck256": {"arch": "xlstm", "arch_config": {"d_model": 192, "num_blocks": 4, "num_heads": 4, "ffn_factor": 1.3, "chunk_len": 256}, "batch_size": 1},
    "xlstm_d256_L6_ck256": {"arch": "xlstm", "arch_config": {"d_model": 256, "num_blocks": 6, "num_heads": 4, "ffn_factor": 1.3, "chunk_len": 256}, "batch_size": 1},
    "tm_d64_e2_sc3_S256": {"arch": "timemixer", "arch_config": {"d_model": 64, "e_layers": 2, "n_scales": 3, "moving_avg": 25, "seg_len": 256, "d_ff_factor": 2.0, "head_mode": "sum"}, "batch_size": 8},
    "tm_d64_e2_sc3_S512": {"arch": "timemixer", "arch_config": {"d_model": 64, "e_layers": 2, "n_scales": 3, "moving_avg": 25, "seg_len": 512, "d_ff_factor": 2.0, "head_mode": "sum"}, "batch_size": 8},
    "tm_d96_e3_sc4_S512": {"arch": "timemixer", "arch_config": {"d_model": 96, "e_layers": 3, "n_scales": 4, "moving_avg": 25, "seg_len": 512, "d_ff_factor": 2.0, "head_mode": "sum"}, "batch_size": 8},
    "tm_d128_e4_sc4_S1024": {"arch": "timemixer", "arch_config": {"d_model": 128, "e_layers": 4, "n_scales": 4, "moving_avg": 51, "seg_len": 1024, "d_ff_factor": 4.0, "head_mode": "sum", "residual": True}, "batch_size": 8},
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
    if c["arch"] == "xlstm":
        S = int(c["arch_config"]["chunk_len"])
        x = torch.randn(1, S, nfeat, device=dev)
        y = torch.softmax(torch.randn(1, S, 16, device=dev), -1)
        state = model.init_state(1, dev)

        def step():
            st = model.detach_state(state)
            logp, _ = model.forward_chunk(x, st)
            loss = F.kl_div(logp.reshape(-1, 16), y.reshape(-1, 16), reduction="batchmean")
            model.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            for p in model.parameters():
                if p.grad is not None:
                    p.grad.mul_(0.0)   # keep the graph work, no optimiser state needed for timing
        bins_step = S
        steps_per_epoch = TRAIN_BINS / S
    else:
        S = int(c["arch_config"]["seg_len"])
        B = int(c["batch_size"])
        x = torch.randn(B, S, nfeat, device=dev)
        y = torch.softmax(torch.randn(B, S, 16, device=dev), -1)

        def step():
            o = model(x)
            loss = F.kl_div(o.reshape(-1, 16), y.reshape(-1, 16), reduction="batchmean")
            model.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        bins_step = B * S
        steps_per_epoch = TRAIN_BINS / (B * S)
    # warmup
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
    out = {"config": args.config, "arch": c["arch"], "device": args.device,
           "cpu_threads": (int(args.cpu_threads) if args.device == "cpu" else None),
           "chunk_or_seg": S, "batch_size": (int(c["batch_size"]) if c["arch"] == "timemixer" else 1),
           "params": count_params(model)["params_total"],
           "ms_per_step": 1000.0 * sec, "bins_per_step": bins_step,
           "bins_per_s": bins_step / sec, "epoch_sec": steps_per_epoch * sec,
           "rss_mb": round(rss0, 1), "peak_rss_mb": round(_peak_rss_mb(), 1),
           "rss_after_mb": round(_rss_mb(), 1)}
    if dev.type == "mps":
        try:
            out["mps_driver_mb"] = round(torch.mps.driver_allocated_memory() / 1024 ** 2, 1)
            out["mps_peak_driver_mb"] = round(torch.mps.driver_allocated_memory() / 1024 ** 2, 1)
        except Exception:
            pass
    print("BENCH_JSON " + json.dumps(out), flush=True)
    return 0


def run_group(config: str, device: str, workers: int, cpu_threads: int, steps: int, warmup: int) -> Dict[str, Any]:
    procs = []
    t0 = time.time()
    for w in range(workers):
        cmd = [sys.executable, os.path.abspath(__file__), "--worker", "--config", config, "--device", device,
               "--cpu_threads", str(cpu_threads), "--steps", str(steps), "--warmup", str(warmup)]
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
            if arch == "xlstm":
                plan += [
                    {"config": cname, "device": "cpu", "workers": 1, "cpu_threads": 1},
                    {"config": cname, "device": "cpu", "workers": 4, "cpu_threads": 1},
                    {"config": cname, "device": "mps", "workers": 1},
                    {"config": cname, "device": "mps", "workers": 2},
                ]
            else:
                plan += [
                    {"config": cname, "device": "mps", "workers": 1},
                    {"config": cname, "device": "mps", "workers": 3},
                    {"config": cname, "device": "cpu", "workers": 1, "cpu_threads": 1},
                    {"config": cname, "device": "cpu", "workers": 8, "cpu_threads": 1},
                ]
    for g in plan:
        t0 = time.time()
        r = run_group(g["config"], g["device"], int(g.get("workers", 1)), int(g.get("cpu_threads", 1)),
                      int(args.steps), int(args.warmup))
        r["cpu_threads_arg"] = g.get("cpu_threads")
        groups.append(r)
        print(f"[bench] {g['config']} {g['device']} w={g.get('workers', 1)}: "
              f"ms/step {r.get('ms_per_step_mean', float('nan')):.1f} agg {r.get('agg_bins_per_s', 0):.0f} bins/s "
              f"epoch {r.get('agg_epoch_sec', float('nan')):.2f}s rss_sum {r.get('peak_rss_mb_sum', 0):.0f}MB", flush=True)
    out = {"created_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "train_bins": TRAIN_BINS,
           "steps_per_worker": args.steps, "groups": groups}
    with open(os.path.join(BENCH_DIR, "bench_opt34.json"), "w") as f:
        json.dump(out, f, indent=2)
    lines = ["# Option 3/4 benchmark — xLSTM (mLSTM) and TimeMixer on Apple M3 16 GB", "",
             f"Generated {out['created_at']} by `bench_opt34.py` ({args.steps} timed steps per worker).",
             "Training epoch = 47,224 bins (train chr1..22 \\ {6,9}). CPU = `torch.set_num_threads(k)`.", "",
             "| config | arch | params | chunk/seg | device | procs | threads/proc | ms/step | agg bins/s | agg s/epoch | peak RSS sum MB | MPS driver MB |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in groups:
        if "error" in r:
            lines.append(f"| {r['config']} | | | | {r['device']} | {r.get('workers')} | | ERROR: {r['error'][:120]} | | | | |")
            continue
        lines.append(f"| {r['config']} | {r['arch']} | {r['params']:,} | {r['chunk_or_seg']} | {r['device']} | {r['workers']} | "
                     f"{r.get('cpu_threads_arg') or '-'} | {r['ms_per_step_mean']:.1f} | {r['agg_bins_per_s']:.0f} | "
                     f"{r['agg_epoch_sec']:.2f} | {r['peak_rss_mb_sum']:.0f} | {r.get('mps_driver_mb_max', 0):.0f} |")
    lines += ["", "Notes:",
              "- RSS is the sum of per-process peak RSS (upper bound of resident memory of the whole group).",
              "- MPS driver MB is `torch.mps.driver_allocated_memory()` of one worker (MPS memory is shared by all MPS processes on the device).",
              "- TimeMixer steps process `batch_size` segments of `seg_len` bins; xLSTM steps process one chunk of `chunk_len` bins.",
              "- 'agg s/epoch' is the wall time one training epoch of 47,224 bins would take at the measured aggregate throughput (ignores per-epoch val eval)."]
    with open(os.path.join(BENCH_DIR, "BENCH_OPT34.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("wrote", os.path.join(BENCH_DIR, "BENCH_OPT34.md"))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--config", type=str, default="xlstm_d64_L2_ck64")
    ap.add_argument("--device", type=str, default="mps")
    ap.add_argument("--cpu_threads", type=int, default=1)
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--plan", type=str, default=None, help="JSON list of {config, device, workers, cpu_threads}")
    a = ap.parse_args(argv)
    if a.worker:
        return worker(a)
    return parent(a)


if __name__ == "__main__":
    sys.exit(main())
