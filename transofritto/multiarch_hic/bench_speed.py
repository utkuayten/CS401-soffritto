#!/usr/bin/env python
"""Speed benchmark: one full training epoch per architecture/mode on H1 MPS.

Measures, for the chosen configs (repo-tuned) and batch size:
  * windowed architectures (Autoformer / iTransformer / PatchTST) x {plain, teacher_history}
    x {9f, 10f}: real full epoch over the 46,584 training windows (363 steps at batch 128),
    steady-state ms/step (median over steps after 5 warm-up steps), full val pass time,
    peak MPS driver-allocated memory, peak RSS;
  * Soffritto: real full epoch over the 21 training chromosomes (chunk 32 and 64),
    full-chromosome val chr6 forward time.

Writes ``<out_dir>/speed_benchmark.json`` and ``SPEED_BENCHMARK.md``.
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import sys
import time
import warnings
from typing import Any, Dict, List

warnings.filterwarnings("ignore")

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import numpy as np
import torch

from transofritto.hic_hybrid.exp import Logger, mem_stats, system_memory_info
from transofritto.multiarch_hic.config import (ARCH_DEFAULTS, ARCH_HPARAM_KEYS, COND_DEFAULTS,
                                               suite_conditions)
from transofritto.multiarch_hic.data import (build_full_chrom_arrays, build_window_data,
                                             build_window_loaders)
from transofritto.multiarch_hic.metrics import kl_loss
from transofritto.multiarch_hic.models import (build_soffritto, build_window_model,
                                                count_params, materialize_window_model)
from transofritto.multiarch_hic.paths import BENCH_ROOT, default_data_csv
from transofritto.multiarch_hic.run_common import (evaluate_soffritto_full_chrom,
                                                    evaluate_windowed,
                                                    train_one_epoch_soffritto)
from transofritto.multiarch_hic.teacher import load_frozen_teacher


def _peak_rss_mb() -> float:
    v = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return v / 1024 ** 2 if sys.platform == "darwin" else v / 1024.0


def _mps_peak_drv_mb() -> float:
    try:
        return round(torch.mps.driver_allocated_memory() / 1024 ** 2, 1)
    except Exception:
        return float("nan")


def bench_windowed(arch: str, nf: int, mode: str, device: torch.device, csv: str,
                   batch_size: int = 128) -> Dict[str, Any]:
    hp = {k: ARCH_DEFAULTS[arch][k] for k in ARCH_HPARAM_KEYS[arch]}
    datasets, meta = build_window_data(csv, n_features=nf, hic_col="HiC")
    loaders = build_window_loaders(datasets, batch_size=batch_size, num_workers=0, seed=42)
    teacher = None
    if mode == "teacher_history":
        teacher, _ = load_frozen_teacher("H1", device=None)
    torch.manual_seed(42)
    model = build_window_model(arch, nf, mode, teacher=teacher,
                               arch_hparams=hp, cond_hparams=COND_DEFAULTS)
    materialize_window_model(model, datasets["train"], device, n_items=2)
    model.to(device)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                            lr=float(ARCH_DEFAULTS[arch]["lr"]),
                            weight_decay=float(ARCH_DEFAULTS[arch]["weight_decay"]))
    model.train()
    steps = len(loaders["train"])
    warmup = 5
    step_times: List[float] = []
    peak_drv = 0.0
    # warm-up steps
    it = iter(loaders["train"])
    for s in range(warmup):
        batch = next(it)
        bx, by, bxm, bym, bxt = [t.float().to(device) for t in batch]
        out = model(bx, bxm, batch_x_teacher=bxt, batch_x_mark_dec=bym)
        loss = kl_loss(out, by[:, -1:, :])
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        opt.step()
    torch.mps.synchronize()
    del it
    # full real epoch
    model.train()
    t_epoch = time.time()
    for step, batch in enumerate(loaders["train"]):
        ts = time.time()
        bx, by, bxm, bym, bxt = [t.float().to(device) for t in batch]
        out = model(bx, bxm, batch_x_teacher=bxt, batch_x_mark_dec=bym)
        loss = kl_loss(out, by[:, -1:, :])
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        opt.step()
        if device.type == "mps":
            torch.mps.synchronize()
        dt = time.time() - ts
        if step >= warmup:
            step_times.append(dt)
        if (step + 1) % 20 == 0:
            peak_drv = max(peak_drv, _mps_peak_drv_mb())
    if device.type == "mps":
        torch.mps.synchronize()
    epoch_sec = time.time() - t_epoch
    peak_drv = max(peak_drv, _mps_peak_drv_mb())
    # val passes (full 3,310 windows / 26 batches): KL-only (per-epoch selection cost) and
    # full metrics (once at the end)
    t0 = time.time()
    ev_kl = evaluate_windowed(model, loaders["val"], device, compute_metrics=False)
    val_kl_sec = time.time() - t0
    t0 = time.time()
    ev = evaluate_windowed(model, loaders["val"], device, compute_metrics=True)
    val_full_sec = time.time() - t0
    return {
        "arch": arch, "n_features": nf, "mode": mode, "batch_size": batch_size,
        "steps_per_epoch": steps, "train_windows": int(len(datasets["train"])),
        "epoch_sec": round(epoch_sec, 2),
        "ms_per_step_mean": round(1000.0 * epoch_sec / steps, 1),
        "ms_per_step_steady_median": round(1000.0 * float(np.median(step_times)), 1) if step_times else None,
        "sec_per_step": round(epoch_sec / steps, 4),
        "val_pass_sec": round(val_kl_sec, 2),
        "val_full_metrics_sec": round(val_full_sec, 2),
        "val_batches": len(loaders["val"]),
        "val_kl_sanity": round(float(ev["kl"]), 5),
        "mps_driver_peak_mb": peak_drv,
        "peak_rss_mb": round(_peak_rss_mb(), 1),
        "params_trainable": count_params(model)["params_trainable"],
        "system_memory_after": system_memory_info(),
    }


def bench_soffritto(nf: int, chunk: int, device: torch.device, csv: str,
                    arrays: Dict[str, Any]) -> Dict[str, Any]:
    hp = {"hidden_dim": ARCH_DEFAULTS["soffritto"]["hidden_dim"],
          "num_layers": ARCH_DEFAULTS["soffritto"]["num_layers"]}
    torch.manual_seed(42)
    model = build_soffritto(nf, hidden_dim=hp["hidden_dim"], num_layers=hp["num_layers"]).to(device)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                            lr=1e-3, weight_decay=0.01)
    cfg = {"batch_size": chunk, "max_chunks_per_epoch": None, "grad_clip": 1.0, "log_every": 0}
    log = Logger(None)
    t0 = time.time()
    tr = train_one_epoch_soffritto(model, arrays["train"], opt, device, cfg, log, 0, seed=42)
    epoch_sec = time.time() - t0
    peak_drv = _mps_peak_drv_mb()
    # val full-chromosome chr6 forward: KL-only (per-epoch selection cost) + full metrics (once)
    t0 = time.time()
    ev_kl = evaluate_soffritto_full_chrom(model, {6: arrays["val"][6]}, device, compute_metrics=False)
    val_kl_sec = time.time() - t0
    t0 = time.time()
    ev = evaluate_soffritto_full_chrom(model, {6: arrays["val"][6]}, device, compute_metrics=True)
    val_full_sec = time.time() - t0
    return {
        "arch": "soffritto", "n_features": nf, "mode": "plain", "chunk": chunk, "batch_size": chunk,
        "steps_per_epoch": tr["steps"], "train_rows": tr["rows"],
        "epoch_sec": round(epoch_sec, 2),
        "ms_per_step_mean": round(1000.0 * epoch_sec / max(1, tr["steps"]), 1),
        "ms_per_step_steady_median": round(1000.0 * epoch_sec / max(1, tr["steps"]), 1),
        "sec_per_step": round(epoch_sec / max(1, tr["steps"]), 4),
        "val_pass_sec": round(val_kl_sec, 2),
        "val_full_metrics_sec": round(val_full_sec, 2),
        "val_kl_sanity": round(float(ev["kl"]), 5),
        "mps_driver_peak_mb": peak_drv,
        "peak_rss_mb": round(_peak_rss_mb(), 1),
        "params_trainable": count_params(model)["params_trainable"],
        "system_memory_after": system_memory_info(),
    }


# ---------------------------------------------------------------------------
# Wall-time estimates for the 42-run suite
# ---------------------------------------------------------------------------
RECOMMENDED_BUDGETS: Dict[str, Dict[str, Any]] = {
    # long-budget defaults (identical to config.ARCH_DEFAULTS; chosen after the batch-size /
    # concurrency benchmark: batch 128 kept, sequential execution): Soffritto 200/30,
    # Autoformer 150/25, iTransformer 150/25, PatchTST 100/20 (min 100 for transformers).
    "soffritto": {"epochs": 200, "patience": 30},
    "autoformer": {"epochs": 150, "patience": 25},
    "itransformer": {"epochs": 150, "patience": 25},
    "patchtst": {"epochs": 100, "patience": 20},
}


def build_estimates(bench: Dict[str, Any], budgets: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """Worst-case wall-time estimates (cap binding) for the 42-run suite from measured epochs."""
    rows = bench["windowed"] + bench["soffritto"]
    # per-arch representative epoch cost (max over measured conditions: 9f/10f, plain/teacher, chunk 32/64)
    epoch_cost: Dict[str, float] = {}
    for r in rows:
        arch = r["arch"]
        if arch == "soffritto" and int(r.get("chunk", 32)) != 32:
            continue  # recommended chunk 32
        cost = float(r["epoch_sec"]) + float(r["val_pass_sec"])
        epoch_cost[arch] = max(epoch_cost.get(arch, 0.0), cost)
    counts = {"soffritto": 2 * 3, "autoformer": 4 * 3, "itransformer": 4 * 3, "patchtst": 4 * 3}
    out: Dict[str, Any] = {"per_arch": {}, "total_hours_worst_case": 0.0, "n_runs_total": 0}
    total = 0.0
    for arch, n_runs in counts.items():
        ep = int(budgets[arch]["epochs"])
        per_run_s = ep * epoch_cost[arch]
        arch_total_s = per_run_s * n_runs
        out["per_arch"][arch] = {
            "epochs_cap": ep, "patience": int(budgets[arch]["patience"]),
            "epoch_cost_sec_incl_val": round(epoch_cost[arch], 2),
            "per_run_minutes_worst_case": round(per_run_s / 60.0, 1),
            "per_run_hours_worst_case": round(per_run_s / 3600.0, 2),
            "n_runs": n_runs, "arch_total_hours_worst_case": round(arch_total_s / 3600.0, 2),
        }
        total += arch_total_s
        out["n_runs_total"] += n_runs
    out["total_hours_worst_case"] = round(total / 3600.0, 2)
    return out


def write_md(path: str, bench: Dict[str, Any], est: Dict[str, Any]) -> None:
    L = ["# multiarch_hic — speed benchmark (H1, Apple M3 MPS, 16 GB)", "",
         f"Generated: {bench['generated_at']} | device: {bench['device']} | batch: 128 (windowed)",
         "", "## Windowed architectures (full real epoch = 363 steps, 46,584 train windows)", "",
         "| arch | nf | mode | epoch s | ms/step (steady median) | steps | val KL-only pass s | val full-metrics pass s | MPS driver peak MB | peak RSS MB | trainable params |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in bench["windowed"]:
        L.append(f"| {r['arch']} | {r['n_features']} | {r['mode']} | {r['epoch_sec']} | "
                 f"{r['ms_per_step_steady_median']} | {r['steps_per_epoch']} | {r['val_pass_sec']} | "
                 f"{r.get('val_full_metrics_sec', 'n/a')} | "
                 f"{r['mps_driver_peak_mb']} | {r['peak_rss_mb']} | {r['params_trainable']} |")
    L += ["", "## Soffritto (full-chromosome; chunk = bins per optimizer step)", "",
          "| nf | chunk | steps/epoch | epoch s | ms/step | val KL-only full-chrom s | val full-metrics s | MPS driver peak MB | peak RSS MB | trainable params |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for r in bench["soffritto"]:
        L.append(f"| {r['n_features']} | {r['chunk']} | {r['steps_per_epoch']} | {r['epoch_sec']} | "
                 f"{r['ms_per_step_mean']} | {r['val_pass_sec']} | {r.get('val_full_metrics_sec', 'n/a')} | "
                 f"{r['mps_driver_peak_mb']} | {r['peak_rss_mb']} | {r['params_trainable']} |")
    L += ["", "## Worst-case wall-time estimates (42-run suite: 14 conditions x 3 seeds)", "",
          "Per-epoch cost = measured train epoch + measured KL-only val pass (what the training loop runs each epoch).", "",
          "| arch | epochs cap | patience | epoch cost incl. val (s) | per run (min) | runs | arch total (h) |",
          "|---|---|---|---|---|---|---|"]
    for arch, e in est["per_arch"].items():
        L.append(f"| {arch} | {e['epochs_cap']} | {e['patience']} | {e['epoch_cost_sec_incl_val']} | "
                 f"{e['per_run_minutes_worst_case']} | {e['n_runs']} | {e['arch_total_hours_worst_case']} |")
    L += ["", f"**Total worst case (no early stopping): {est['total_hours_worst_case']} h for "
          f"{est['n_runs_total']} runs.** Early stopping on val chr6 KL (patience) reduces runs that "
          "stop before the cap; runs where the cap is binding cost the full amount.", ""]
    with open(path, "w") as f:
        f.write("\n".join(L) + "\n")


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--device", type=str, default="mps", choices=["mps", "cpu"])
    p.add_argument("--out_dir", type=str, default=str(BENCH_ROOT))
    p.add_argument("--cell", type=str, default="H1")
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--recompute", action="store_true",
                   help="Do not re-time; reload speed_benchmark.json and recompute estimates/MD "
                        "with the current RECOMMENDED_BUDGETS")
    a = p.parse_args(argv)
    os.makedirs(a.out_dir, exist_ok=True)
    if a.recompute:
        jp = os.path.join(a.out_dir, "speed_benchmark.json")
        bench = json.load(open(jp))
        est = build_estimates(bench, RECOMMENDED_BUDGETS)
        bench["estimates"] = est
        with open(jp, "w") as f:
            json.dump(bench, f, indent=2, default=str)
        write_md(os.path.join(a.out_dir, "SPEED_BENCHMARK.md"), bench, est)
        print(json.dumps(est, indent=1))
        return 0
    device = torch.device(a.device)
    csv = default_data_csv(a.cell)
    print(f"[bench] device={device} csv={csv}", flush=True)
    t0 = time.time()
    windowed: List[Dict[str, Any]] = []
    for arch in ("autoformer", "itransformer", "patchtst"):
        for mode in ("plain", "teacher_history"):
            for nf in (10, 9):
                r = bench_windowed(arch, nf, mode, device, csv, batch_size=a.batch_size)
                windowed.append(r)
                print(f"[bench] {arch:12s} {nf}f {mode:15s} epoch={r['epoch_sec']}s "
                      f"({r['ms_per_step_steady_median']} ms/step) val={r['val_pass_sec']}s "
                      f"mps_drv_peak={r['mps_driver_peak_mb']}MB rss={r['peak_rss_mb']}MB", flush=True)
    arr10, _ = build_full_chrom_arrays(csv, n_features=10, hic_col="HiC")
    arr9, _ = build_full_chrom_arrays(csv, n_features=9, hic_col="HiC")
    soff: List[Dict[str, Any]] = []
    for chunk in (32, 64):
        for nf, arr in ((10, arr10), (9, arr9)):
            r = bench_soffritto(nf, chunk, device, csv, arr)
            soff.append(r)
            print(f"[bench] soffritto    {nf}f chunk={chunk} epoch={r['epoch_sec']}s "
                  f"({r['ms_per_step_mean']} ms/step, {r['steps_per_epoch']} steps) "
                  f"val_fullchrom={r['val_pass_sec']}s rss={r['peak_rss_mb']}MB", flush=True)
    bench = {"generated_at": time.strftime("%Y-%m-%d %H:%M:%S"), "device": str(device),
             "cell": a.cell, "batch_size": a.batch_size, "windowed": windowed, "soffritto": soff,
             "total_bench_sec": round(time.time() - t0, 1)}
    est = build_estimates(bench, RECOMMENDED_BUDGETS)
    bench["estimates"] = est
    with open(os.path.join(a.out_dir, "speed_benchmark.json"), "w") as f:
        json.dump(bench, f, indent=2, default=str)
    write_md(os.path.join(a.out_dir, "SPEED_BENCHMARK.md"), bench, est)
    print(f"[bench] wrote {os.path.join(a.out_dir, 'speed_benchmark.json')} ({bench['total_bench_sec']}s)")
    print(json.dumps(est, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
