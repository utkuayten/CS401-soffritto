#!/usr/bin/env python
"""Invariant / faithfulness smoke tests for Option 6 (multi-scale windowed transformer +
RoPE/ALiBi + teacher-history), CPU, deterministic.

Checks:
  D1  eval windows identical to multiarch_hic: val chr6 = 3,310 / test chr9 = 2,172 windows,
      identical target row indices; fine window / teacher input / target tensors are
      BIT-IDENTICAL to the multiarch_hic window tensors at the same start
  D2  coarse context block means equal a manual per-window computation (scales 10 and 100);
      validity mask = block fully inside the chromosome; invalid tokens are zero-filled
  D3  no cross-chromosome leakage: synthetic chr1 (all 1) + chr2 (all 7) -> every valid coarse
      token / fine value of chr2 windows equals 7 and invalid tokens are exactly 0
  D4  teacher history exact: the offline-precomputed / cached teacher_hist equals
      multiarch_hic.teacher.teacher_prob_history(teacher, x_teacher) for the same windows
  D5  batch_y perturb delta == 0: forward signature accepts only features (no target); the
      output is unchanged when the target is perturbed
  D6  reload delta == 0: best_model.pt saved and reloaded into a fresh model -> identical logp
  D7  determinism (eval): repeated forwards identical
  D8  log-prob normalisation / finite / shape [B, 16] for patch-concat, patch-gate, inv
  D9  RoPE translation invariance: RelSelfAttention(x, pos) == RelSelfAttention(x, pos + 37)
  D10 ALiBi translation invariance + slopes positive + geometric init check
  D11 the absolute baseline uses a learned per-token-index positional embedding (perturbing
      it changes the model output); the relative encodings have no learned pos embedding
  D12 gate fusion: all-coarse-masked window gives finite output (no NaN)
  D13 token geometry: n_tok = n_fine + sum N; last fine patch position == 0; newest coarse
      token position == 0; type ids
  D14 plain mode ignores teacher_hist (output unchanged with perturbed history)
  D15 teacher_history mode depends on teacher_hist and on the coarse context
Writes runs/archzoo/_smoke/opt6/smoke_opt6_invariants.json.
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
import torch
import torch.nn.functional as F

from transofritto.archzoo_hic.ms_data import (MSWindowDataset, build_ms_datasets, compute_teacher_hist_for_split,
                                              parse_scales)
from transofritto.archzoo_hic.ms_model import MSConfig, RelSelfAttention, build_ms_window_model
from transofritto.archzoo_hic.paths import ARCHZOO_RUNS_DIR, default_data_csv
from transofritto.archzoo_hic.record import write_json
from transofritto.multiarch_hic.data import build_full_chrom_arrays, build_window_data
from transofritto.multiarch_hic.run_common import load_model_state, save_checkpoint
from transofritto.multiarch_hic.teacher import load_frozen_teacher, teacher_prob_history

OUT_DIR = os.path.join(str(ARCHZOO_RUNS_DIR), "_smoke", "opt6")
RESULTS: List[Dict[str, Any]] = []


def check(name: str, ok: bool, detail: Any = None) -> None:
    RESULTS.append({"check": name, "ok": bool(ok), "detail": detail})
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}", flush=True)


def main() -> int:
    torch.manual_seed(0)
    np.random.seed(0)
    csv = str(default_data_csv("H1"))
    scales = [[10, 8], [100, 8]]
    teacher, _ = load_frozen_teacher("H1")
    # ---- D1: windows identical to multiarch_hic (val chr6 + test chr9, small train chroms) ----
    ds_m, _ = build_window_data(csv, n_features=10, train_chroms=[1, 2], val_chroms=[6], test_chroms=[9],
                                seq_len=32, label_len=16, pred_len=1, teacher_scaling="standard")
    ds, meta = build_ms_datasets(csv, n_features=10, train_chroms=[1, 2], val_chroms=[6], test_chroms=[9],
                                 seq_len=32, label_len=16, pred_len=1, scales=scales, teacher=teacher,
                                 teacher_hist_path=None)
    det: Dict[str, Any] = {}
    ok = True
    for sp, exp_n in (("val", 3310), ("test", 2172)):
        m = ds_m[sp]
        n_ok = int(ds[sp].n_total) == int(len(m)) == exp_n
        ri_ok = bool(np.array_equal(m.target_row_indices(), ds[sp].target_row_indices()))
        st = m.valid_starts
        idx = st[:, None] + np.arange(32)[None, :]
        ch = ds[sp].chunks[0]
        fine_d = float(np.abs(ch["fine"] - m.data_x[idx]).max())
        teach_d = float(np.abs(ch["teacher"] - m.data_teacher[idx]).max())
        y_d = float(np.abs(ch["y"] - m.data_y[st + 32]).max())
        det[sp] = {"multiarch_windows": int(len(m)), "ms_windows": int(ds[sp].n_total), "rows_equal": ri_ok,
                   "fine_max_diff": fine_d, "teacher_max_diff": teach_d, "y_max_diff": y_d}
        ok = ok and n_ok and ri_ok and fine_d == 0.0 and teach_d == 0.0 and y_d == 0.0
    check("D1_eval_windows_identical_to_multiarch", ok, det)

    # ---- D4: teacher history exact vs multiarch teacher_prob_history (precomputed path) ----
    m = ds_m["val"]
    st = m.valid_starts
    hist_offline = ds["val"].chunks[0]["thist"]
    # reference: multiarch_hic teacher_prob_history(teacher, x_teacher) on the same windows
    xt_ref = torch.from_numpy(np.ascontiguousarray(m.data_teacher[st[:, None] + np.arange(32)[None, :]])).float()
    with torch.no_grad():
        ref = teacher_prob_history(teacher, xt_ref, 16, 1, 16).numpy()
    d4 = float(np.abs(hist_offline - ref).max())
    # also compare a freshly computed offline split (compute_teacher_hist_for_split) with the runtime fn
    arrays_small, _ = build_full_chrom_arrays(csv, n_features=10, train_chroms=[1, 2], val_chroms=[6],
                                              test_chroms=[], teacher_scaling="standard")
    fresh = compute_teacher_hist_for_split({6: arrays_small["val"][6]}, teacher, 32, 16, 1, device="cpu", batch=256)
    d4b = float(np.abs(fresh[6] - ref).max())
    check("D4_teacher_history_exact", d4 < 1e-5 and d4b < 1e-5 and hist_offline.shape == (3310, 17, 16),
          f"offline_vs_runtime_max_diff={d4:.2e} fresh_vs_runtime_max_diff={d4b:.2e} shape={hist_offline.shape} zero_pad_last={float(np.abs(hist_offline[:, -1]).max())}")

    # ---- D2: coarse block means / mask vs manual computation ----
    X = m.data_x
    ch = ds["val"].chunks[0]
    max_d, mask_bad = 0.0, 0
    for wi in list(range(0, 300, 7)) + [1500, 2500, 3300]:
        p = int(st[wi] + 32)
        off = 0
        for P, N in [(10, 8), (100, 8)]:
            for j in range(N):
                k = N - 1 - j
                a = p - (k + 1) * P
                b = p - k * P
                exp = X[a:b].mean(0) if a >= 0 else np.zeros(X.shape[1], dtype=np.float32)
                got = ch["coarse"][wi, off + j]
                max_d = max(max_d, float(np.abs(exp - got).max()))
                mask_bad += int(((a >= 0) != (float(ch["coarse_mask"][wi, off + j]) > 0.5)))
            off += N
    check("D2_coarse_blocks_and_mask", max_d < 1e-5 and mask_bad == 0, f"max_diff={max_d:.2e} mask_mismatch={mask_bad}")

    # ---- D3: no cross-chrom leakage (synthetic chr1=1, chr2=7) ----
    L = 400
    C = 3
    X1 = np.ones((L, C), np.float32)
    X2 = np.full((L, C), 7.0, np.float32)
    syn = {1: {"X": X1, "T": np.ones((L, 9), np.float32), "Y": np.zeros((L, 16), np.float32),
               "row_idx": np.arange(L)},
           2: {"X": X2, "T": np.ones((L, 9), np.float32), "Y": np.zeros((L, 16), np.float32),
               "row_idx": np.arange(L) + L}}
    syn_ds = MSWindowDataset(syn, seq_len=32, scales=[[10, 8], [100, 8]], label_len=16, pred_len=1)
    ch2 = syn_ds.chunks[1]
    vals_valid = ch2["coarse"][ch2["coarse_mask"] > 0.5]
    vals_invalid = ch2["coarse"][ch2["coarse_mask"] <= 0.5]
    ch1 = syn_ds.chunks[0]
    ok3 = (len(vals_valid) > 0 and len(vals_invalid) > 0
           and float(np.abs(vals_valid - 7.0).max()) == 0.0 and float(np.abs(vals_invalid).max()) == 0.0
           and float(np.abs(ch2["fine"] - 7.0).max()) == 0.0
           and float(np.abs(ch1["coarse"][ch1["coarse_mask"] > 0.5] - 1.0).max()) == 0.0)
    check("D3_no_cross_chrom_leakage", ok3,
          f"chr2 valid all 7: {float(np.abs(vals_valid - 7.0).max())}; invalid all 0: {float(np.abs(vals_invalid).max())}; n_invalid_chr2={int((ch2['coarse_mask'] <= 0.5).sum())}")

    # ---- model built for invariants ----
    arch = {"fine_mode": "patch", "pos_enc": "rope", "fusion": "concat", "d_model": 32, "n_heads": 4,
            "e_layers": 2, "d_ff": 64, "patch_len": 8, "patch_stride": 4, "scales": scales, "dropout": 0.0}
    model = build_ms_window_model(10, arch, mode="teacher_history").eval()
    B = 6
    items = [ds["val"][i] for i in range(B)]
    xf = torch.stack([it[0] for it in items])
    co = torch.stack([it[1] for it in items])
    cm = torch.stack([it[2] for it in items])
    th = torch.stack([it[3] for it in items])
    yy = torch.stack([it[4] for it in items])
    with torch.no_grad():
        logp = model(xf, co, cm, th)
        logp_again = model(xf, co, cm, th)
    sig = list(inspect.signature(type(model).forward).parameters)
    with torch.no_grad():
        y_pert = torch.softmax(torch.randn_like(yy), -1)
        _ = F.kl_div(logp, y_pert, reduction="batchmean")      # target only enters the loss
    check("D5_batch_y_perturb_delta_zero", sig == ["self", "x_fine", "coarse", "coarse_mask", "teacher_hist"]
          and float((logp - logp_again).abs().max()) == 0.0, f"signature={sig}")
    # reload delta
    os.makedirs(OUT_DIR, exist_ok=True)
    tmp = os.path.join(OUT_DIR, "_tmp_model.pt")
    save_checkpoint(tmp, model, {"arch_config": arch}, {"epoch": 1})
    payload = load_model_state(tmp)
    model2 = build_ms_window_model(10, arch, mode="teacher_history").eval()
    model2.load_state_dict(payload["model_state_dict"], strict=True)
    with torch.no_grad():
        logp2 = model2(xf, co, cm, th)
    rd = float((logp - logp2).abs().max())
    os.remove(tmp)
    check("D6_reload_delta_zero", rd == 0.0, f"max_abs_diff={rd:.2e}")
    check("D7_determinism_eval", float((logp - logp_again).abs().max()) == 0.0,
          f"max_abs_diff={float((logp - logp_again).abs().max()):.2e}")

    # ---- D8: shapes for all model variants ----
    variants = {
        "patch_abs_concat": {"fine_mode": "patch", "pos_enc": "abs", "fusion": "concat"},
        "patch_rope_concat": {"fine_mode": "patch", "pos_enc": "rope", "fusion": "concat"},
        "patch_alibi_concat": {"fine_mode": "patch", "pos_enc": "alibi", "fusion": "concat"},
        "patch_rope_gate": {"fine_mode": "patch", "pos_enc": "rope", "fusion": "gate"},
        "patch_alibi_gate": {"fine_mode": "patch", "pos_enc": "alibi", "fusion": "gate"},
        "patch_noscale": {"fine_mode": "patch", "pos_enc": "rope", "fusion": "concat", "scales": []},
        "inv": {"fine_mode": "inv", "pos_enc": "abs", "fusion": "concat"},
    }
    base = {"d_model": 32, "n_heads": 4, "e_layers": 2, "d_ff": 64, "patch_len": 8, "patch_stride": 4,
            "scales": scales, "dropout": 0.0}
    shapes = {}
    ok8 = True
    for name, ov in variants.items():
        cfg = dict(base, **ov)
        mm = build_ms_window_model(10, cfg, mode="teacher_history").eval()
        with torch.no_grad():
            o = mm(xf, co, cm, th)
        ok8 = ok8 and tuple(o.shape) == (B, 16) and torch.isfinite(o).all().item() and bool(torch.allclose(o.exp().sum(-1), torch.ones(B), atol=1e-5))
        shapes[name] = tuple(o.shape)
    check("D8_all_variants_shape_norm_finite", ok8, shapes)

    # ---- D9/D10: position-encoding properties on RelSelfAttention ----
    xa = torch.randn(2, 12, 32)
    pos = torch.arange(12, dtype=torch.float32) * -4.0
    for pe, name in (("rope", "D9_rope_translation_invariance"), ("alibi", "D10_alibi_translation_invariance")):
        torch.manual_seed(1)
        att = RelSelfAttention(32, 4, dropout=0.0, pos_enc=pe).eval()
        with torch.no_grad():
            o1 = att(xa, pos)
            o2 = att(xa, pos + 37.0)
        d = float((o1 - o2).abs().max())
        inv = d < 1e-4
        extra = ""
        if pe == "alibi":
            slopes = F.softplus(att.alibi_raw)
            geo = 2.0 ** (-8.0 * torch.arange(1, 5).float() / 4.0)
            extra = f" slopes={[round(float(s), 4) for s in slopes]} init={[round(float(g), 4) for g in geo]}"
            ok = inv and bool((slopes > 0).all()) and float((slopes - geo).abs().max()) < 1e-4
        else:
            ok = inv
        check(name, ok, f"max_abs_diff_after_shift={d:.2e}{extra}")

    # D11: the absolute baseline is a learned per-token-index embedding (used), while the
    # relative encodings carry position inside attention and have no learned pos embedding
    m_abs = build_ms_window_model(10, dict(base, pos_enc="abs", fusion="concat"), mode="teacher_history").eval()
    m_rel = build_ms_window_model(10, dict(base, pos_enc="rope", fusion="concat"), mode="teacher_history").eval()
    with torch.no_grad():
        oa1 = m_abs(xf, co, cm, th)
        g = torch.Generator().manual_seed(7)
        m_abs.pos_emb.weight.add_(torch.randn(m_abs.pos_emb.weight.shape, generator=g))
        oa2 = m_abs(xf, co, cm, th)
    d_abs = float((oa1 - oa2).abs().max())
    check("D11_abs_baseline_is_learned_absolute_pe",
          m_abs.pos_emb is not None and tuple(m_abs.pos_emb.weight.shape) == (m_abs.n_tok, 32) and d_abs > 1e-4
          and m_rel.pos_emb is None and m_rel.n_tok == m_abs.n_tok,
          f"pos_emb_shape={tuple(m_abs.pos_emb.weight.shape)} perturb_delta={d_abs:.3e} rope_has_pos_emb={m_rel.pos_emb is not None}")

    # ---- D12: gate fusion with all coarse tokens masked ----
    cfg_g = dict(base, pos_enc="rope", fusion="gate")
    mg = build_ms_window_model(10, cfg_g, mode="teacher_history").eval()
    cm0 = torch.zeros_like(cm)
    with torch.no_grad():
        og = mg(xf, co, cm0, th)
    check("D12_gate_all_coarse_masked_finite", bool(torch.isfinite(og).all().item()) and tuple(og.shape) == (B, 16),
          f"finite={bool(torch.isfinite(og).all().item())}")

    # ---- D13: token geometry ----
    n_fine = (32 - 8) // 4 + 1
    exp_tok = n_fine + 16
    pos_last_fine = float(model.tok_pos[n_fine - 1])
    pos_newest_c = float(model.tok_pos[n_fine + 7])
    pos_newest_c2 = float(model.tok_pos[n_fine + 15])
    ttypes = model.tok_type[:n_fine + 16].tolist()
    check("D13_token_geometry",
          model.n_tok == exp_tok and pos_last_fine == 0.0 and pos_newest_c == 0.0 and pos_newest_c2 == 0.0
          and ttypes[:n_fine] == [0] * n_fine and ttypes[n_fine:n_fine + 8] == [1] * 8 and ttypes[n_fine + 8:] == [2] * 8,
          f"n_tok={model.n_tok} last_fine_pos={pos_last_fine} newest_coarse_pos={pos_newest_c},{pos_newest_c2}")

    # ---- D14/D15: plain ignores teacher_hist; teacher_history uses both teacher hist + coarse ----
    mp = build_ms_window_model(10, arch, mode="plain").eval()
    th_pert = th + 3.0 * torch.randn_like(th)
    co_pert = co + 3.0 * torch.randn_like(co)
    with torch.no_grad():
        op1 = mp(xf, co, cm, th)
        op2 = mp(xf, co, cm, th_pert)
        o_t1 = model(xf, co, cm, th)
        o_t2 = model(xf, co, cm, th_pert)
        o_c = model(xf, co_pert, cm, th)
    d_plain = float((op1 - op2).abs().max())
    d_teach = float((o_t1 - o_t2).abs().max())
    d_coarse = float((o_t1 - o_c).abs().max())
    check("D14_plain_ignores_teacher_hist", d_plain == 0.0, f"max_abs_diff={d_plain:.2e}")
    check("D15_teacher_and_coarse_are_used", d_teach > 1e-4 and d_coarse > 1e-4,
          f"teacher_perturb_delta={d_teach:.3e} coarse_perturb_delta={d_coarse:.3e}")

    out = {"created_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "n_checks": len(RESULTS),
           "n_pass": sum(1 for r in RESULTS if r["ok"]), "all_pass": all(r["ok"] for r in RESULTS),
           "checks": RESULTS}
    write_json(os.path.join(OUT_DIR, "smoke_opt6_invariants.json"), out)
    print(f"\n{out['n_pass']}/{out['n_checks']} checks passed (all_pass={out['all_pass']})")
    return 0 if out["all_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
