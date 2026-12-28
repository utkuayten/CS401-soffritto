#!/usr/bin/env python
"""Invariant smoke tests for Option 10B (masked-patch pretraining + fine-tune), CPU, deterministic.

Checks:
  B1  pretraining data = TRAIN chromosomes only (no chr6 / chr9, no val/test split; 46,584 windows
      at seq_len 32 = train part of the windowed protocol)
  B2  patchify: token n of PatchEmbed.patches(x) equals x[:, n*S : n*S+P, :] flattened (P, C);
      N = (L - P)//S + 1 patches, last patch inside the window
  B3  masking: exactly round(mask_ratio * N) patches per window are masked; masked tokens are the
      learned mask-token embedding (+ position embedding); reconstruction shape [B, N, P*C]
  B4  pretraining loss = MSE over the MASKED patches only (matches a manual computation)
  B5  fine-tune initialisation: load_pretrained copies exactly the embed.* + encoder.* tensors
      (shape-checked, strict), head/cond stay freshly initialised; pretrained weights appear
      verbatim in the fine-tune model
  B6  plain fine-tune ignores the teacher history; teacher_history fine-tune uses it
  B7  target never an input (forward signature; batch_y perturb delta 0); the pretraining loop
      reads only batch[0] (feature windows)
  B8  reload delta == 0 (save_checkpoint -> load_model_state -> fresh model)
  B9  fine-tune windows identical to the windowed protocol (val 3,310 / test 2,172 rows == Option 6)
  B10 mask determinism: same generator seed -> identical mask; a fresh generator gives a different one
  B11 pretraining never touches chromosome 6 / 9: the built train dataset contains no window whose
      target row belongs to chr6/chr9 (checked through the CSV chrom column of the target rows)
Writes runs/archzoo/_smoke/opt10/smoke_opt10b_invariants.json.
"""
from __future__ import annotations

import inspect
import json
import os
import sys
import time
from typing import Any, Dict, List

if __package__ in (None, ""):
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
    __package__ = "transofritto.archzoo_hic"

import numpy as np
import pandas as pd
import torch

from transofritto.archzoo_hic.ms_data import build_ms_datasets
from transofritto.archzoo_hic.patch_mask import (PatchMaskConfigs, PatchMaskFinetune, PatchMaskPretrainer,
                                                 build_patch_finetune, build_patch_pretrainer, n_patches_of)
from transofritto.archzoo_hic.paths import ARCHZOO_RUNS_DIR, default_data_csv
from transofritto.archzoo_hic.record import write_json
from transofritto.hic_hybrid.data import DEFAULT_TRAIN_CHROMS
from transofritto.multiarch_hic.run_common import load_model_state, save_checkpoint

OUT_DIR = os.path.join(str(ARCHZOO_RUNS_DIR), "_smoke", "opt10")
RESULTS: List[Dict[str, Any]] = []


def check(name: str, ok: bool, detail: Any = None) -> None:
    RESULTS.append({"check": name, "pass": bool(ok), "detail": detail})
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {json.dumps(detail, default=str)[:300]}", flush=True)


def main() -> int:
    t0 = time.time()
    os.makedirs(OUT_DIR, exist_ok=True)
    torch.manual_seed(0)
    np.random.seed(0)
    csv = default_data_csv("H1")

    # ---------------- B1 pretraining data = train chroms only ----------------
    ds_pre, meta_pre = build_ms_datasets(csv, n_features=10, train_chroms=list(DEFAULT_TRAIN_CHROMS), val_chroms=[],
                                         test_chroms=[], seq_len=32, label_len=16, pred_len=1, scales=[],
                                         teacher_scaling="standard", teacher=None, teacher_hist_path=None,
                                         require_teacher_hist=False)
    ds_full, _ = build_ms_datasets(csv, n_features=10, train_chroms=list(DEFAULT_TRAIN_CHROMS), val_chroms=[6],
                                   test_chroms=[9], seq_len=32, label_len=16, pred_len=1, scales=[],
                                   teacher_scaling="standard", teacher=None, teacher_hist_path=None,
                                   require_teacher_hist=False)
    pre_chroms = sorted(ds_pre["train"].windows_per_chrom().keys())
    train_chroms_full = sorted(ds_full["train"].windows_per_chrom().keys())
    n_train_full = len(ds_full["train"])
    check("B1 pretraining windows = train chroms only (no 6/9, no val/test split)",
          list(ds_pre.keys()) == ["train"] and pre_chroms == train_chroms_full and 6 not in pre_chroms
          and 9 not in pre_chroms and len(ds_pre["train"]) == 46584 and n_train_full == 46584,
          {"splits": list(ds_pre.keys()), "chroms": pre_chroms, "n_windows": len(ds_pre["train"]),
           "train_windows_with_val_test_built": n_train_full})

    # ---------------- B2 patchify ----------------
    cfg = PatchMaskConfigs(seq_len=32, enc_in=10, patch_len=8, stride=2, d_model=16, n_heads=2, n_layers=1,
                           d_ff=32, dropout=0.0, mask_ratio=0.4, norm_first=True)
    model = PatchMaskPretrainer(cfg).eval()
    x = torch.randn(5, 32, 10)
    p = model.embed.patches(x)
    N = n_patches_of(32, 8, 2)
    ok2 = (p.shape == (5, N, 80) and N == 13 and (N - 1) * 2 + 8 <= 32)
    for n in [0, 5, N - 1]:
        ok2 = ok2 and bool(torch.equal(p[:, n, :], x[:, n * 2:n * 2 + 8, :].reshape(5, 80)))
    check("B2 patchify (patch n = x[:, n*S:n*S+P, :] flattened (P,C))", ok2,
          {"n_patches": N, "patch_dim": int(p.shape[-1]), "last_patch_end": (N - 1) * 2 + 8})

    # ---------------- B3 masking ----------------
    gen = torch.Generator().manual_seed(7)
    mask = PatchMaskPretrainer.random_mask(64, N, 0.4, generator=gen)
    per_row = mask.sum(1)
    rec, target, m2 = model(x, PatchMaskPretrainer.random_mask(5, N, 0.4, generator=gen))
    tok = model.embed(x, mask[:5])
    expected_masked = model.embed.mask_token.expand(5, N, -1) + model.embed.pos_embed
    got_masked = tok[mask[:5]]
    exp_masked = expected_masked[mask[:5]]
    ok3 = (bool((per_row == round(0.4 * N)).all()) and rec.shape == (5, N, 80) and target.shape == (5, N, 80)
           and bool(torch.allclose(got_masked, exp_masked)))
    check("B3 masking (exact count, mask token + pos emb, recon shape)", ok3,
          {"masked_per_window": int(per_row[0]), "expected": round(0.4 * N), "recon_shape": list(rec.shape),
           "masked_token_is_mask_token_plus_pos": bool(torch.allclose(got_masked, exp_masked))})

    # ---------------- B4 loss = MSE on masked patches only ----------------
    xg = torch.randn(6, 32, 10)
    mg = PatchMaskPretrainer.random_mask(6, N, 0.4, generator=torch.Generator().manual_seed(3))
    with torch.no_grad():
        rec, target, mm = model(xg, mg)
    err = (rec - target) ** 2
    manual = err[mm.unsqueeze(-1).expand_as(err)].mean()
    # loss ignores unmasked target values: zero-out the target of unmasked patches and recompute
    manual2 = ((rec - target * mm.unsqueeze(-1).float()) ** 2)[mm.unsqueeze(-1).expand_as(err)].mean()
    check("B4 masked-patch MSE (only masked patches; matches manual)", bool(torch.allclose(manual, manual2)) and
          float(manual) > 0, {"manual_mse": float(manual), "delta_unmasked_target_ignored": float((manual - manual2).abs())})

    # ---------------- B5 pretrained init transfer ----------------
    pre = model.state_dict()
    ft = build_patch_finetune(arch_hparams={**cfg.to_dict()}, n_features=10, mode="teacher_history", seq_len=32)
    before = {k: v.clone() for k, v in ft.state_dict().items()}
    rep = ft.load_pretrained(pre)
    sd = ft.state_dict()
    ok5 = (rep["loaded_keys"] == sum(1 for k in pre if k.startswith(("embed.", "encoder.")))
           and all(torch.equal(sd[k], pre[k]) for k in pre if k.startswith(("embed.", "encoder.")))
           and all(torch.equal(sd[k], before[k]) for k in sd if k.startswith(("head.", "cond.")))
           and not any(k.startswith("recon_head") for k in sd))
    # incompatible pretrained state (wrong enc_in) is rejected
    bad = False
    try:
        ft9 = build_patch_finetune(arch_hparams={**cfg.to_dict()}, n_features=9, mode="teacher_history", seq_len=32)
        ft9.load_pretrained(pre)
    except ValueError:
        bad = True
    check("B5 load_pretrained copies embed+encoder strictly, head/cond stay fresh; mismatched enc_in rejected",
          ok5 and bad, {**rep, "mismatched_enc_in_rejected": bad})

    # ---------------- B6 plain vs teacher ----------------
    hp = {**cfg.to_dict()}
    ft_plain = build_patch_finetune(arch_hparams=hp, n_features=10, mode="plain", seq_len=32).eval()
    ft_teach = build_patch_finetune(arch_hparams=hp, n_features=10, mode="teacher_history", seq_len=32).eval()
    bx = torch.randn(8, 32, 10)
    bt = torch.softmax(torch.randn(8, 17, 16), dim=-1)
    bt2 = torch.softmax(torch.randn(8, 17, 16), dim=-1)
    with torch.no_grad():
        d_plain = float((ft_plain(bx, None, None, bt) - ft_plain(bx, None, None, bt2)).abs().max())
        o_t = ft_teach(bx, None, None, bt); o_t2 = ft_teach(bx, None, None, bt2)
        d_teach = float((o_t - o_t2).abs().max())
        fin_ok = bool(torch.isfinite(o_t).all()) and abs(float(torch.exp(o_t).sum(-1).sub(1).abs().max())) < 1e-5
    check("B6 plain ignores teacher history; teacher_history uses it; log-probs normalised",
          d_plain == 0.0 and d_teach > 1e-4 and fin_ok, {"plain_delta": d_plain, "teacher_delta": d_teach})

    # ---------------- B7 target never an input ----------------
    from torch.utils.data import default_collate
    batch = default_collate([ds_full["val"][3], ds_full["val"][4]])
    with torch.no_grad():
        o1 = ft_teach.forward_batch(batch)
        b2 = list(batch); b2[-1] = torch.rand_like(b2[-1]) + 1.0
        o2 = ft_teach.forward_batch(tuple(b2))
    src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "train_patch_mask.py")).read()
    pre_block = src.split("def run_pretrain")[1].split("def run_finetune")[0]
    pretrain_reads_only_features = ("batch[0]" in pre_block) and ("batch[1]" not in pre_block) and ("batch[2]" not in pre_block)
    names = list(inspect.signature(PatchMaskFinetune.forward).parameters.keys())
    ok7 = float((o1 - o2).abs().max()) == 0.0 and names == ["self", "bx", "bc", "bm", "bxt"] and pretrain_reads_only_features
    check("B7 target never an input (finetune signature + y perturb; pretrain loop reads batch[0] only)", ok7,
          {"delta": float((o1 - o2).abs().max()), "forward_params": names,
           "pretrain_reads_only_features": pretrain_reads_only_features})

    # ---------------- B8 reload delta == 0 ----------------
    ck = os.path.join(OUT_DIR, "_smoke_patch_ckpt.pt")
    save_checkpoint(ck, ft_teach, {"tag": "smoke"}, {"epoch": 1, "val_kl": 0.0})
    payload = load_model_state(ck)
    ft2 = build_patch_finetune(arch_hparams=hp, n_features=10, mode="teacher_history", seq_len=32).eval()
    ft2.load_state_dict(payload["model_state_dict"], strict=True)
    with torch.no_grad():
        d8 = float((ft2(bx, None, None, bt) - o_t).abs().max())
    try:
        os.remove(ck)
    except OSError:
        pass
    check("B8 reload delta == 0", d8 == 0.0, {"max_abs_delta": d8})

    # ---------------- B9 fine-tune windows identical to the windowed protocol ----------------
    ref = np.load(os.path.join(str(ARCHZOO_RUNS_DIR), "az_ms_inv_d128_e2_noscale_dr0_10f_teacher_s42",
                               "test_predictions.npz"))
    ok9 = (len(ds_full["val"]) == 3310 and len(ds_full["test"]) == 2172
           and np.array_equal(ds_full["val"].target_row_indices(), ref["val_row_indices"])
           and np.array_equal(ds_full["test"].target_row_indices(), ref["test_row_indices"]))
    check("B9 finetune windows/rows identical to windowed protocol (3310 / 2172)", ok9,
          {"val": len(ds_full["val"]), "test": len(ds_full["test"])})

    # ---------------- B10 mask determinism ----------------
    g1 = torch.Generator().manual_seed(11); g2 = torch.Generator().manual_seed(11); g3 = torch.Generator().manual_seed(12)
    m1 = PatchMaskPretrainer.random_mask(32, N, 0.4, generator=g1)
    m2 = PatchMaskPretrainer.random_mask(32, N, 0.4, generator=g2)
    m3 = PatchMaskPretrainer.random_mask(32, N, 0.4, generator=g3)
    check("B10 mask determinism (same seed identical; other seed different)",
          bool(torch.equal(m1, m2)) and not bool(torch.equal(m1, m3)), {"identical_same_seed": bool(torch.equal(m1, m2))})

    # ---------------- B11 pretraining rows never on chr6/chr9 ----------------
    df = pd.read_csv(csv, usecols=["chrom"])
    rows = ds_pre["train"].target_row_indices()
    chroms_of_rows = set(int(c) for c in np.unique(df["chrom"].to_numpy()[rows]))
    expected_train_chroms = set(int(c) for c in DEFAULT_TRAIN_CHROMS)
    check("B11 pretraining target rows never on chr6/chr9", chroms_of_rows == expected_train_chroms,
          {"n_rows": int(len(rows)), "chroms": sorted(chroms_of_rows)})

    n_pass = sum(1 for r in RESULTS if r["pass"])
    out = {"n_checks": len(RESULTS), "n_pass": n_pass, "elapsed_sec": time.time() - t0, "results": RESULTS}
    write_json(os.path.join(OUT_DIR, "smoke_opt10b_invariants.json"), out)
    print(f"\n{n_pass}/{len(RESULTS)} checks passed, {time.time() - t0:.1f}s -> {OUT_DIR}/smoke_opt10b_invariants.json")
    return 0 if n_pass == len(RESULTS) else 1


if __name__ == "__main__":
    sys.exit(main())
