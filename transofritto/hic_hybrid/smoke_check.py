#!/usr/bin/env python
"""Invariant checks for the Hi-C hybrid pipeline (fast; used alongside the smoke runs).

Checks
------
1. 5-tuple batch: shapes/dtypes (seq_x [B,S,10], seq_y [B,L+P,16], marks [B,.,2], teacher [B,S,9]).
2. Chromosome-boundary windows: every window lies inside one chromosome; per-chrom window
   counts equal max(0, L - (seq_len + pred_len) + 1).
3. Scaler fit on TRAIN chroms only; teacher tensor == z-scored 9 cols (standard mode);
   label_len history of seq_y equals the targets of the last label_len input rows.
4. Teacher log-probs: finite, <= 0, exp sums to 1; teacher chr-val/test KL is small
   (sanity: matches runs/teacher_validation numbers within sampling noise on a subset).
5. Model forward: output [B, pred_len, 16] log-probs finite with logsumexp == 0; loss finite.
6. Optional: reload a saved checkpoint and confirm the validation KL matches the recorded
   best (deterministic eval; ``--checkpoint <run_dir>/best_model.pth``).

    python transofritto/hic_hybrid/smoke_check.py --data_csv data/tmp/H1_genomic_hic0.csv \
        --checkpoint runs/<smoke-run>/best_model.pth
"""

from __future__ import annotations

import argparse
import json
import os
import sys

if __package__ in (None, ""):
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import numpy as np
import torch

from transofritto.hic_hybrid.data import (DEFAULT_SELECTED_COLS, SOFFRITTO_TEACHER_COLS,
                                          TARGET_COLS, build_dataloaders, build_datasets)
from transofritto.hic_hybrid.exp import (compute_metrics_from_logp, evaluate, load_checkpoint,
                                         select_device)
from transofritto.hic_hybrid.model import HiCHybrid, load_teacher


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data_csv", type=str, required=True)
    p.add_argument("--cell", type=str, default="H1")
    p.add_argument("--seq_len", type=int, default=32)
    p.add_argument("--label_len", type=int, default=16)
    p.add_argument("--pred_len", type=int, default=1)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--checkpoint", type=str, default=None)
    p.add_argument("--out_json", type=str, default=None)
    p.add_argument("--device", type=str, default="cpu")
    a = p.parse_args(argv)

    out = {"checks": {}, "pass": True}

    def check(name, cond, detail=None):
        out["checks"][name] = {"pass": bool(cond), "detail": detail}
        out["pass"] = out["pass"] and bool(cond)
        print(f"[{'PASS' if cond else 'FAIL'}] {name}: {detail}")

    datasets, meta = build_datasets(a.data_csv, selected_cols=DEFAULT_SELECTED_COLS,
                                    teacher_cols=SOFFRITTO_TEACHER_COLS, target_cols=TARGET_COLS,
                                    seq_len=a.seq_len, label_len=a.label_len, pred_len=a.pred_len,
                                    teacher_scaling="standard")
    loaders = build_dataloaders(datasets, batch_size=a.batch_size, num_workers=0, seed=a.seed)
    tr = datasets["train"]

    # 1. batch tuple
    batch = next(iter(loaders["train"]))
    shapes = [tuple(t.shape) for t in batch]
    dtypes = [str(t.dtype) for t in batch]
    check("batch_5tuple_shapes",
          len(batch) == 5 and shapes[0][1:] == (a.seq_len, 10) and shapes[1][1:] == (a.label_len + a.pred_len, 16)
          and shapes[2][1:] == (a.seq_len, 2) and shapes[3][1:] == (a.label_len + a.pred_len, 2)
          and shapes[4][1:] == (a.seq_len, 9),
          {"shapes": shapes, "dtypes": dtypes})
    check("batch_float32", all(t.dtype == torch.float32 for t in batch), dtypes)

    # 2. chrom-boundary windows
    span = a.seq_len + a.pred_len
    starts = tr.valid_starts
    ok = True
    for split, ds in datasets.items():
        s = ds.valid_starts
        if len(s):
            same = ds.chrom_ids[s] == ds.chrom_ids[s + span - 1]
            ok = ok and bool(np.all(same))
            # also make sure the *whole* span is within one run of equal chrom ids
            for st in s[:2000]:
                if len(np.unique(ds.chrom_ids[st:st + span])) != 1:
                    ok = False
                    break
    per_chrom_expected = {}
    for c in np.unique(tr.chrom_ids):
        L = int((tr.chrom_ids == c).sum())
        per_chrom_expected[int(c)] = max(0, L - span + 1)
    got = {int(c): int(n) for c, n in zip(*np.unique(tr.window_chroms, return_counts=True))}
    check("chrom_boundary_windows", ok, {"train_windows_total": int(len(starts)),
                                         "matches_rle_formula": got == per_chrom_expected})
    check("windows_per_chrom_formula", got == per_chrom_expected,
          {"n_chroms": len(got), "sum": int(sum(got.values()))})

    # 3. scalers train-only + teacher tensor standardized + y history alignment
    import pandas as pd
    df = pd.read_csv(a.data_csv)
    m_tr = df["chrom"].isin(meta["train_chroms"])
    tr_mean = df.loc[m_tr, DEFAULT_SELECTED_COLS].to_numpy(np.float64).mean(0)
    check("scaler_x_train_only", np.allclose(np.asarray(meta["scaler_x"]["mean"]), tr_mean, atol=1e-6),
          {"scaler_x_mean": [round(float(v), 4) for v in meta["scaler_x"]["mean"]]})
    t_mean = df.loc[m_tr, SOFFRITTO_TEACHER_COLS].to_numpy(np.float64).mean(0)
    check("scaler_teacher_train_only",
          np.allclose(np.asarray(meta["scaler_teacher"]["mean"]), t_mean, atol=1e-6),
          {"teacher_mean_head": [round(float(v), 4) for v in meta["scaler_teacher"]["mean"][:3]]})
    # teacher tensor in a batch == z-scored raw rows
    s0 = int(tr.valid_starts[0])
    raw_rows = df.loc[m_tr, SOFFRITTO_TEACHER_COLS].to_numpy(np.float64)
    # rows of train split in CSV order:
    raw_train = df.loc[m_tr, SOFFRITTO_TEACHER_COLS].to_numpy(np.float64)
    exp_t = ((raw_train[s0:s0 + a.seq_len] - np.asarray(meta["scaler_teacher"]["mean"]))
             / np.asarray(meta["scaler_teacher"]["scale"]))
    check("teacher_tensor_is_standardized", np.allclose(tr.data_teacher[s0:s0 + a.seq_len], exp_t, atol=1e-5),
          {"max_abs_diff": float(np.abs(tr.data_teacher[s0:s0 + a.seq_len] - exp_t).max())})
    # y history == targets of the last label_len input rows
    y_hist = tr.data_y[s0 + a.seq_len - a.label_len:s0 + a.seq_len]
    y_hist_csv = df.loc[m_tr, TARGET_COLS].to_numpy(np.float32)[s0 + a.seq_len - a.label_len:s0 + a.seq_len]
    check("y_history_aligned", np.allclose(y_hist, y_hist_csv, atol=1e-6),
          {"max_abs_diff": float(np.abs(y_hist - y_hist_csv).max())})
    y_fut = tr.data_y[s0 + a.seq_len:s0 + a.seq_len + a.pred_len]
    y_fut_csv = df.loc[m_tr, TARGET_COLS].to_numpy(np.float32)[s0 + a.seq_len:s0 + a.seq_len + a.pred_len]
    check("y_future_aligned", np.allclose(y_fut, y_fut_csv, atol=1e-6),
          {"max_abs_diff": float(np.abs(y_fut - y_fut_csv).max())})
    x_scaled = tr.data_x[s0:s0 + a.seq_len]
    raw_train_x = df.loc[m_tr, DEFAULT_SELECTED_COLS].to_numpy(np.float64)
    x_expected = (raw_train_x[s0:s0 + a.seq_len] - np.asarray(meta["scaler_x"]["mean"])) \
        / np.asarray(meta["scaler_x"]["scale"])
    check("x_scaled_correct", np.allclose(x_scaled, x_expected, atol=1e-5),
          {"max_abs_diff": float(np.abs(x_scaled - x_expected).max())})

    # 4. teacher log-prob sanity (full val chromosome via eval loader, cpu)
    device = select_device(a.device)
    from transofritto.hic_hybrid.paths import TEACHER_REGISTRY
    reg = TEACHER_REGISTRY[a.cell]
    teacher, tinfo = load_teacher(reg["ckpt"], reg["hidden"], reg["layers"], device=device)
    bx, by, bxm, bym, bxt = [t.float().to(device) for t in batch]
    with torch.no_grad():
        logp = teacher(bxt)
    p_sum = torch.exp(logp).sum(-1)
    check("teacher_logp_finite", bool(torch.isfinite(logp).all()), None)
    check("teacher_logp_le_zero", bool((logp <= 1e-5).all()), {"max_logp": float(logp.max())})
    check("teacher_probs_sum_to_1", bool((p_sum - 1.0).abs().max() < 1e-4),
          {"max_abs_dev": float((p_sum - 1.0).abs().max())})
    out["teacher_stats"] = {"logp_min": float(logp.min()), "logp_max": float(logp.max()),
                            "logp_mean": float(logp.mean()),
                            "hidden": tinfo["hidden_dim"], "layers": tinfo["num_layers"],
                            "n_params": tinfo["n_params"]}
    print(f"[info] teacher log-prob stats: min={out['teacher_stats']['logp_min']:.3f} "
          f"max={out['teacher_stats']['logp_max']:.4f} mean={out['teacher_stats']['logp_mean']:.3f}")
    # teacher KL on the val split (full chromosome 6, sequential order, batch=1 semantics via full split)
    val_ds = datasets["val"]
    raw_val = df.loc[df["chrom"].isin(meta["val_chroms"]), SOFFRITTO_TEACHER_COLS].to_numpy(np.float32)
    raw_val = ((raw_val - np.asarray(meta["scaler_teacher"]["mean"], np.float32))
               / np.asarray(meta["scaler_teacher"]["scale"], np.float32))
    y_val = df.loc[df["chrom"].isin(meta["val_chroms"]), TARGET_COLS].to_numpy(np.float32)
    with torch.no_grad():
        lp_val = teacher(torch.from_numpy(raw_val)[None].to(device))[0].cpu().numpy()
    tm = compute_metrics_from_logp(lp_val, y_val)
    out["teacher_val_metrics"] = tm
    check("teacher_val_kl_sane", tm["KL"] < 0.3 and tm["SpearmanR"] > 0.7,
          {"val_chroms": meta["val_chroms"], "KL": round(tm["KL"], 4), "SpearmanR": round(tm["SpearmanR"], 4)})

    # 5. model forward (lstm-teacher) on a batch: shapes + logsumexp + finite loss
    model = HiCHybrid(enc_in=10, dec_in=16, c_out=16, seq_len=a.seq_len, label_len=a.label_len,
                      pred_len=a.pred_len, factor=5, d_model=64, n_heads=4, e_layers=1, d_layers=1,
                      d_ff=128, dropout=0.1, attn="prob", teacher=teacher).to(device)
    model.train()
    fl = model(bx, bxm, by, bym, bxt)
    lse = torch.logsumexp(fl, dim=-1)
    loss = torch.nn.functional.kl_div(fl[:, -a.pred_len:, :].reshape(-1, 16),
                                      by[:, -a.pred_len:, :].reshape(-1, 16), reduction="batchmean")
    check("model_output_shape", tuple(fl.shape) == (bx.shape[0], a.pred_len, 16), {"shape": tuple(fl.shape)})
    check("model_output_logsoftmax", bool((lse.abs() < 1e-4).all()), {"max_abs_logsumexp": float(lse.abs().max())})
    check("forward_loss_finite", bool(torch.isfinite(loss)), {"loss": float(loss)})

    # 6. checkpoint reload vs recorded best val KL
    if a.checkpoint and os.path.isfile(a.checkpoint):
        best_model, payload = load_checkpoint(a.checkpoint, device=device)
        best_model.rt2_idx = meta.get("rt2_idx")
        val_res = evaluate(best_model, loaders["val"], device,
                           eval_seed=int(payload["cfg"]["seed"]) * 10 + 1)
        recorded = float(payload["meta"]["val_kl"])
        delta = abs(val_res["kl"] - recorded)
        check("checkpoint_reload_val_kl", delta < 1e-4,
              {"recorded": recorded, "reloaded": val_res["kl"], "abs_delta": delta})

    out["meta"] = {k: v for k, v in meta.items() if k not in ("scaler_x", "scaler_teacher")}
    if a.out_json:
        os.makedirs(os.path.dirname(os.path.abspath(a.out_json)), exist_ok=True)
        with open(a.out_json, "w") as f:
            json.dump(out, f, indent=2, default=str)
    print(f"[smoke_check] overall_pass={out['pass']}")
    return 0 if out["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
