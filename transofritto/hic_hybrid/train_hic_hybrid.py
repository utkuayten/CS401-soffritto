#!/usr/bin/env python
"""CLI: train the Hi-C hybrid (Informer enc_in=10 + frozen Soffritto BiLSTM teacher).

Examples
--------
Smoke test with a placeholder Hi-C=0 CSV (see ``make_placeholder_csv.py``)::

    python transofritto/hic_hybrid/train_hic_hybrid.py \
        --cell H1 --data_csv /Users/ozgun/ivmeX/Default\\ Project/transofritto/data/tmp/H1_genomic_hic0.csv \
        --run_slug smoke-h1-hic0 --epochs 1 --batch_size 128 --d_model 128 --e_layers 2 --d_layers 2 \
        --d_ff 1024 --max_steps_per_epoch 25

Real run (once data/<cell>_genomic_hic.csv with the Hi-C column exists)::

    python transofritto/hic_hybrid/train_hic_hybrid.py --cell H1 \
        --data_csv /Users/ozgun/ivmeX/Default\\ Project/transofritto/data/H1_genomic_hic.csv \
        --epochs 15 --batch_size <recommended> --lr 2.5e-4 --weight_decay 5e-3 --patience 3 \
        --decoding_mode lstm-teacher --run_slug h1-hic-hybrid
"""

from __future__ import annotations

import argparse
import os
import sys

if __package__ in (None, ""):  # allow running as a plain script
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from transofritto.hic_hybrid.data import (DEFAULT_SELECTED_COLS, DEFAULT_TEST_CHROMS,
                                          DEFAULT_TRAIN_CHROMS, DEFAULT_VAL_CHROMS,
                                          SOFFRITTO_TEACHER_COLS)
from transofritto.hic_hybrid.exp import run_training
from transofritto.hic_hybrid.paths import PROJECT_RUNS_DIR, REPO_DIR


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)

    # ---- identity / data ----
    p.add_argument("--cell", type=str, default="H1")
    p.add_argument("--data_csv", type=str, default=None,
                   help="CSV with chrom,date,9 features,[HiC],target_1..16. Default: <project>/data/{cell}_genomic_hic.csv "
                        "if present, else repo/transofritto/data/{cell}_genomic.csv")
    p.add_argument("--train_chroms", nargs="+", type=int, default=list(DEFAULT_TRAIN_CHROMS))
    p.add_argument("--val_chroms", nargs="+", type=int, default=list(DEFAULT_VAL_CHROMS))
    p.add_argument("--test_chroms", nargs="+", type=int, default=list(DEFAULT_TEST_CHROMS))
    p.add_argument("--selected_cols", nargs="+", type=str, default=list(DEFAULT_SELECTED_COLS),
                   help="Encoder input columns, order fixed (default: 9 Soffritto features + HiC)")
    p.add_argument("--teacher_scaling", "--teacher_input", dest="teacher_scaling", type=str,
                   default="standard", choices=["standard", "raw"],
                   help="'standard' = z-score 9 teacher cols with train-chrom stats (what Soffritto models "
                        "were trained on; validated). 'raw' = pass CSV values unchanged.")
    p.add_argument("--allow_missing_hic", action="store_true",
                   help="If HiC column is missing, fill 0.0 with a warning (placeholder smoke tests only)")
    p.add_argument("--no_scale_x", action="store_true")

    # ---- sequence ----
    p.add_argument("--seq_len", type=int, default=32)
    p.add_argument("--label_len", type=int, default=16)
    p.add_argument("--pred_len", type=int, default=1)

    # ---- architecture ----
    p.add_argument("--dec_in", type=int, default=16)
    p.add_argument("--c_out", type=int, default=16)
    p.add_argument("--d_model", type=int, default=128)
    p.add_argument("--n_heads", type=int, default=4)
    p.add_argument("--e_layers", type=int, default=2)
    p.add_argument("--d_layers", type=int, default=2)
    p.add_argument("--d_ff", type=int, default=1024)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--factor", type=int, default=5)
    p.add_argument("--activation", type=str, default="gelu", choices=["gelu", "relu"])
    p.add_argument("--attn", type=str, default="prob", choices=["prob", "full"])
    p.add_argument("--embed", type=str, default="timeF")
    p.add_argument("--freq", type=str, default="w")
    p.add_argument("--distil", action="store_true")
    p.add_argument("--mix", action="store_true")
    p.add_argument("--output_attention", action="store_true")

    # ---- decoding / teacher ----
    p.add_argument("--decoding_mode", type=str, default="lstm-teacher",
                   choices=["lstm-teacher", "teacher-forced", "cost-aware-1", "cost-aware-2"])
    p.add_argument("--teacher_ckpt", type=str, default=None)
    p.add_argument("--teacher_hidden", type=int, default=None)
    p.add_argument("--teacher_layers", type=int, default=None)
    p.add_argument("--teacher_hparams_json", type=str, default=None)

    # ---- optimisation ----
    p.add_argument("--lr", type=float, default=2.5e-4)
    p.add_argument("--weight_decay", type=float, default=5e-3)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--patience", type=int, default=3)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--lr_schedule", type=str, default="constant",
                   choices=["constant", "cosine", "warmup_cosine", "step"])
    p.add_argument("--warmup_ratio", type=float, default=0.05)
    p.add_argument("--min_lr_ratio", type=float, default=0.05)
    p.add_argument("--step_gamma", type=float, default=0.9)

    # ---- runtime ----
    p.add_argument("--num_workers", type=int, default=0)
    p.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "mps", "cuda"])
    p.add_argument("--max_steps_per_epoch", type=int, default=None,
                   help="Cap optimizer steps per epoch (smoke tests)")
    p.add_argument("--max_val_batches", type=int, default=None)
    p.add_argument("--max_test_batches", type=int, default=None)
    p.add_argument("--log_every", type=int, default=25)
    p.add_argument("--eval_test_each_epoch", action="store_true")

    # ---- outputs ----
    p.add_argument("--runs_root", type=str, default=str(PROJECT_RUNS_DIR))
    p.add_argument("--exp_root", type=str, default=None,
                   help="Default: <project>/../.ivmex/experiments")
    p.add_argument("--run_dir", type=str, default=None)
    p.add_argument("--exp_dir", type=str, default=None)
    p.add_argument("--run_id", type=str, default=None)
    p.add_argument("--run_slug", type=str, default="hic-hybrid")
    p.add_argument("--objective", type=str, default=None)
    p.add_argument("--notes", type=str, default="")
    p.add_argument("--tags", nargs="*", default=[])
    p.add_argument("--no_record", action="store_true", help="Do not write .ivmex experiment record")
    return p.parse_args(argv)


def args_to_overrides(a) -> dict:
    d = vars(a).copy()
    if d.get("no_scale_x"):
        d["scale_x"] = False
    d.pop("no_scale_x", None)
    d["write_record"] = not d.pop("no_record", False)
    return d


def main(argv=None) -> int:
    a = parse_args(argv)
    res = run_training(args_to_overrides(a))
    status = res.get("status")
    print(f"\n[result] status={status} run_id={res.get('run_id')} run_dir={res.get('run_dir')} "
          f"exp_dir={res.get('exp_dir')}")
    if status == "completed":
        print(f"[result] best_val_kl={res['best_val_kl']:.5f} at epoch {res['best_epoch']} "
              f"duration={res['duration_seconds']:.1f}s")
        if res.get("test_metrics"):
            tm = res["test_metrics"]
            print("[result] test: " + " ".join(f"{k}={v:.5f}" for k, v in tm.items()))
        print(f"[result] best checkpoint: {os.path.join(res['run_dir'], 'best_model.pth')}")
        print(f"[result] record: {os.path.join(res['exp_dir'], 'run.json')}")
        return 0
    print(f"[result] ERROR: {res.get('error')}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
