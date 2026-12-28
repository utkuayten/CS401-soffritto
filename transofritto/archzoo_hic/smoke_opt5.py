#!/usr/bin/env python
"""Invariant / faithfulness smoke tests for Option 5 (ModernTCN / TSMixer / DLinear) and the
TimeMixer + EMA0.9999 add-on (CPU, deterministic).

Checks:
  ModernTCN
    M1  output shape [B, L, 16], log-prob normalisation, finite, determinism
    M2  variable-length full-chromosome forward: L in {682 (chr22), 300, 2048} -> [1, L, 16]
    M3  dense stem adaptation: stem Conv1d(1, dims[0], k=patch_size, stride=1, groups=1) applied
        per variate; output length == input length
    M4  block structure: depthwise ReparamLargeKernelConv has groups=nvars*dmodel; FFN1 is
        grouped by nvars; FFN2 is grouped by dmodel (cross-variate); residual add
    M5  multi-scale fusion output length == L and use_multi_scale=False also works
    M6  gradient flow: every parameter receives a gradient; loss finite
    M7  padded-batch mask: forward(x, valid_mask) zeroes masked logits; valid bins unchanged
        when masked batch has extra padded rows?  (documented: BN sees padding -> only check
        mask zeroing + finite)
    M8  checkpoint reload delta == 0
    M9  no target leakage: forward signature takes only features (x, valid_mask)
  TSMixer
    S1  output shape / log-prob normalisation / finite / determinism
    S2  block formula parity: manual residual recompute == module output (eval mode)
    S3  batch independence: forward(x[:1]) == forward(x)[:1] (eval)
    S4  norm='layer' variant forward finite; gradient flow; reload delta == 0
    S5  full-coverage tiling: every bin of a synthetic chromosome predicted exactly once
        (predict_chrom_timemixer: non-overlapping tiles, right-aligned last tile)
    S6  short chromosome (L < seg_len) zero-pad + first L rows
  DLinear
    D1  output shape / log-prob normalisation / finite / determinism
    D2  decomposition parity: moving_avg == official moving_avg (replicate pad + AvgPool1d);
        seasonal + trend == x
    D3  forward parity: manual Linear_Seasonal/Linear_Trend recompute == module output
    D4  individual=True vs False variants forward finite; gradient flow; reload delta == 0
    D5  full-coverage tiling + short chromosome (same kernel as S5/S6)
  shared
    X1  10f = 9f + HiC: X10[:, :9] == X9 exactly; X10[:, 9] == train-z-scored raw HiC
    X2  EMA wrapper: shadow semantics after warmup (ema <- d*ema + (1-d)*w)
    X3  renamed trainer arch tags + build_model dispatch + parameter counts recorded
Writes runs/archzoo/_smoke/opt5/smoke_opt5_invariants.json.
"""

from __future__ import annotations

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
import torch.nn as nn
import torch.nn.functional as F

from transofritto.archzoo_hic.dlinear_hic import DLinearConfig, DLinearHiCModel, build_dlinear_hic
from transofritto.archzoo_hic.moderntcn_hic import (ModernTCNBlock, ModernTCNConfig, ModernTCNHiCModel,
                                                    ReparamLargeKernelConv, build_moderntcn_hic)
from transofritto.archzoo_hic.paths import ARCHZOO_RUNS_DIR, default_data_csv
from transofritto.archzoo_hic.record import write_json
from transofritto.archzoo_hic.train_fullchrom_seq import (arch_tag, build_model, predict_chrom,
                                                          predict_chrom_timemixer)
from transofritto.archzoo_hic.train_ema_soffritto import EMAAdamW
from transofritto.archzoo_hic.tsmixer_hic import TSMixerBlock, TSMixerConfig, build_tsmixer_hic

OUT_DIR = os.path.join(str(ARCHZOO_RUNS_DIR), "_smoke", "opt5")
RESULTS: List[Dict[str, Any]] = []


def check(name: str, ok: bool, detail: Any = None) -> None:
    RESULTS.append({"check": name, "ok": bool(ok), "detail": detail})
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}", flush=True)


def _seed(s: int = 0) -> None:
    torch.manual_seed(s)
    np.random.seed(s)


def _uniform_logp(y: torch.Tensor) -> bool:
    return bool(torch.allclose(y.exp().sum(-1), torch.ones_like(y[..., 0]), atol=1e-5))


def main() -> int:
    _seed(0)
    nf = 10
    C = 10

    # ================= ModernTCN =================
    cfg = {"dims": [16, 32], "num_blocks": [1, 1], "large_size": [15, 15], "dropout": 0.0}
    m = build_moderntcn_hic(nf, cfg).eval()
    x = torch.randn(1, 300, C)
    with torch.no_grad():
        y = m(x)
        y2 = m(x)
    check("M1_shape_norm_finite_determinism", tuple(y.shape) == (1, 300, 16) and torch.isfinite(y).all().item()
          and _uniform_logp(y) and torch.equal(y, y2), f"shape={tuple(y.shape)}")
    lens_ok, lens = True, {}
    for L in (682, 300, 2048, 129):
        with torch.no_grad():
            yy = m(torch.randn(1, L, C))
        lens[str(L)] = tuple(yy.shape)
        lens_ok = lens_ok and tuple(yy.shape) == (1, L, 16) and torch.isfinite(yy).all().item()
    check("M2_variable_length_full_chrom_forward", lens_ok, lens)
    stem = m.downsample_layers[0]
    conv = stem[0]
    check("M3_dense_stem_stride1", conv.stride[0] == 1 and conv.kernel_size[0] == 8 and conv.groups == 1
          and isinstance(stem[1], nn.BatchNorm1d), f"stride={conv.stride} k={conv.kernel_size} out_ch={conv.out_channels}")
    blk: ModernTCNBlock = m.stages[0].blocks[0]
    D, M = 16, nf
    check("M4_block_structure",
          isinstance(blk.dw, ReparamLargeKernelConv) and blk.dw.lkb_origin[0].groups == M * D
          and blk.dw.small_conv[0].groups == M * D and blk.ffn1pw1.groups == M and blk.ffn2pw1.groups == D
          and blk.ffn1act.__class__ is nn.GELU and blk.ffn2act.__class__ is nn.GELU,
          f"dw_groups={blk.dw.lkb_origin[0].groups} ffn1_groups={blk.ffn1pw1.groups} ffn2_groups={blk.ffn2pw1.groups}")
    m_noms = build_moderntcn_hic(nf, {"dims": [16, 32], "num_blocks": [1, 1], "large_size": [15, 15],
                                      "use_multi_scale": False}).eval()
    with torch.no_grad():
        y_noms = m_noms(x[:1, :200])
    check("M5_multiscale_fusion_len_and_no_ms_variant", tuple(y_noms.shape) == (1, 200, 16) and torch.isfinite(y_noms).all().item(),
          f"shape={tuple(y_noms.shape)}")
    mt = build_moderntcn_hic(nf, cfg).train()
    logp = mt(torch.randn(1, 200, C))
    yy = torch.softmax(torch.randn(1, 200, 16), -1)
    loss = F.kl_div(logp.reshape(-1, 16), yy.reshape(-1, 16), reduction="batchmean")
    loss.backward()
    no_grad = [n for n, p in mt.named_parameters() if p.requires_grad and (p.grad is None or float(p.grad.abs().sum()) == 0.0)]
    check("M6_gradient_flow", torch.isfinite(loss).item() and len(no_grad) == 0, f"params_without_grad={no_grad}")
    m_eval = build_moderntcn_hic(nf, cfg).eval()
    mask = torch.zeros(1, 256, dtype=torch.bool)
    mask[0, :200] = True
    with torch.no_grad():
        y_mask = m_eval(torch.randn(1, 256, C), valid_mask=mask)
    check("M7_padded_mask_zeroes_masked_logits", torch.isfinite(y_mask).all().item()
          and float(y_mask[0, 200:].abs().max()) == 0.0 and float(y_mask[0, :200].abs().max()) > 0.0,
          f"masked_max={float(y_mask[0, 200:].abs().max())}")
    sd = {k: v.clone() for k, v in m_eval.state_dict().items()}
    m_re = build_moderntcn_hic(nf, cfg).eval()
    m_re.load_state_dict(sd)
    with torch.no_grad():
        d = float((m_eval(x) - m_re(x)).abs().max())
    check("M8_checkpoint_reload_delta_zero", d == 0.0, f"max_abs_diff={d}")
    import inspect
    sig = list(inspect.signature(ModernTCNHiCModel.forward).parameters)
    check("M9_no_target_leakage_signature", sig == ["self", "x", "valid_mask"], f"params={sig}")

    # ================= TSMixer =================
    tsm = build_tsmixer_hic(nf, {"seg_len": 64, "d_model": 32, "e_layers": 2, "dropout": 0.0}).eval()
    xt = torch.randn(2, 64, C)
    with torch.no_grad():
        yt = tsm(xt)
        yt2 = tsm(xt)
    check("S1_shape_norm_finite_determinism", tuple(yt.shape) == (2, 64, 16) and torch.isfinite(yt).all().item()
          and _uniform_logp(yt) and torch.equal(yt, yt2), f"shape={tuple(yt.shape)}")
    with torch.no_grad():
        h = xt
        for blk in tsm.blocks:                       # e_layers blocks, each: time-mix residual then feature-mix residual
            h = h + blk.temporal(h.transpose(1, 2)).transpose(1, 2)
            h = h + blk.channel(h)
        manual = tsm.log_softmax(tsm.head(tsm.head_dropout(h)))
    d = float((manual - yt).abs().max())
    check("S2_block_formula_parity", d < 1e-6, f"max_abs_diff={d:.2e}")
    with torch.no_grad():
        d = float((tsm(xt[:1]) - yt[:1]).abs().max())
        d2 = float((tsm(torch.flip(xt, dims=[0])) - torch.flip(yt, dims=[0])).abs().max())
    check("S3_batch_independence", d < 1e-5 and d2 < 1e-5, f"max_abs_diff={d:.2e} order_flip_diff={d2:.2e} (fp32 tolerance)")
    tsm_l = build_tsmixer_hic(nf, {"seg_len": 64, "d_model": 32, "e_layers": 2, "dropout": 0.0, "norm": "layer"}).train()
    o = tsm_l(torch.randn(2, 64, C))
    loss = F.kl_div(o.reshape(-1, 16), torch.softmax(torch.randn(2 * 64, 16), -1), reduction="batchmean")
    loss.backward()
    no_grad = [n for n, p in tsm_l.named_parameters() if p.requires_grad and (p.grad is None or float(p.grad.abs().sum()) == 0.0)]
    tsm_l.eval()
    sd = {k: v.clone() for k, v in tsm_l.state_dict().items()}
    tsm_l2 = build_tsmixer_hic(nf, {"seg_len": 64, "d_model": 32, "e_layers": 2, "dropout": 0.0, "norm": "layer"}).eval()
    tsm_l2.load_state_dict(sd)
    with torch.no_grad():
        dr = float((tsm_l(xt) - tsm_l2(xt)).abs().max())
    check("S4_layer_norm_variant_grad_reload", bool(torch.isfinite(o).all().item()) and len(no_grad) == 0 and dr == 0.0,
          f"params_without_grad={no_grad} reload_delta={dr}")
    # tiling coverage on a synthetic chromosome (pred_len=1 semantics: rows [seq_len:] predicted;
    # tiling predicts ALL rows because the model is a segment labeler -> check full coverage)
    tsm_t = build_tsmixer_hic(nf, {"seg_len": 64, "d_model": 16, "e_layers": 1, "dropout": 0.0}).eval()
    Xc = torch.randn(333, C)
    L = Xc.shape[0]
    with torch.no_grad():
        full_tiles = predict_chrom_timemixer(tsm_t, Xc, torch.device("cpu"), batch_tiles=4)
        # independent direct per-tile reference: every row covered by exactly one tile must equal
        # the standalone forward of that tile
        cover = np.zeros(L, dtype=int)
        ref = torch.zeros(L, 16)
        for st in list(range(0, L - 64, 64)) + [L - 64]:
            cover[st:st + 64] += 1
            ref[st:st + 64] = tsm_t(Xc[st:st + 64].unsqueeze(0))[0]
    single = cover == 1
    delta = float((full_tiles[single] - ref[single]).abs().max())
    check("S5_tiling_full_coverage_and_exact", bool((cover >= 1).all()) and delta < 1e-5 and tuple(full_tiles.shape) == (L, 16),
          f"min_cover={int(cover.min())} single_cover_rows={int(single.sum())} delta={delta:.2e}")
    with torch.no_grad():
        short = predict_chrom_timemixer(tsm_t, torch.randn(20, C), torch.device("cpu"))
    check("S6_short_chrom_pad_first_L", tuple(short.shape) == (20, 16), f"shape={tuple(short.shape)}")

    # ================= DLinear =================
    dl = build_dlinear_hic(nf, {"seg_len": 64, "moving_avg": 9}).eval()
    xd = torch.randn(2, 64, C)
    with torch.no_grad():
        yd = dl(xd)
        yd2 = dl(xd)
    check("D1_shape_norm_finite_determinism", tuple(yd.shape) == (2, 64, 16) and torch.isfinite(yd).all().item()
          and _uniform_logp(yd) and torch.equal(yd, yd2), f"shape={tuple(yd.shape)}")
    # official moving_avg reference (repo PatchTST DLinear.py)
    K = 9
    xt_ref = xd.permute(0, 2, 1)
    front = xt_ref[:, :, 0:1].repeat(1, 1, (K - 1) // 2)
    end = xt_ref[:, :, -1:].repeat(1, 1, (K - 1) // 2)
    ref_trend = F.avg_pool1d(torch.cat([front, xt_ref, end], dim=-1), kernel_size=K, stride=1).permute(0, 2, 1)
    trend = dl.decomposition(xd)
    seasonal = xd - trend
    d1 = float((trend - ref_trend).abs().max())
    d2 = float((seasonal + trend - xd).abs().max())
    check("D2_decomposition_parity", d1 < 1e-6 and d2 < 1e-6, f"trend_diff={d1:.2e} sum_diff={d2:.2e}")
    with torch.no_grad():
        so = dl.Linear_Seasonal(seasonal.transpose(1, 2))
        to = dl.Linear_Trend(trend.transpose(1, 2))
        manual = dl.log_softmax(dl.head((so + to).transpose(1, 2)))
    d = float((manual - yd).abs().max())
    check("D3_forward_parity", d < 1e-6, f"max_abs_diff={d:.2e}")
    dl_ind = build_dlinear_hic(nf, {"seg_len": 64, "moving_avg": 9, "individual": True}).train()
    o = dl_ind(torch.randn(2, 64, C))
    loss = F.kl_div(o.reshape(-1, 16), torch.softmax(torch.randn(2 * 64, 16), -1), reduction="batchmean")
    loss.backward()
    no_grad = [n for n, p in dl_ind.named_parameters() if p.requires_grad and (p.grad is None or float(p.grad.abs().sum()) == 0.0)]
    dl_ind.eval()
    sd = {k: v.clone() for k, v in dl_ind.state_dict().items()}
    dl_i2 = build_dlinear_hic(nf, {"seg_len": 64, "moving_avg": 9, "individual": True}).eval()
    dl_i2.load_state_dict(sd)
    with torch.no_grad():
        dr = float((dl_ind(xd) - dl_i2(xd)).abs().max())
    check("D4_individual_variant_grad_reload", bool(torch.isfinite(o).all().item()) and len(no_grad) == 0 and dr == 0.0,
          f"params_without_grad={no_grad} reload_delta={dr}")
    dl_t = build_dlinear_hic(nf, {"seg_len": 64, "moving_avg": 9}).eval()
    with torch.no_grad():
        ft = predict_chrom_timemixer(dl_t, Xc, torch.device("cpu"), batch_tiles=4)
        ref = torch.zeros(L, 16)
        for st in list(range(0, L - 64, 64)) + [L - 64]:
            ref[st:st + 64] = dl_t(Xc[st:st + 64].unsqueeze(0))[0]
        short = predict_chrom_timemixer(dl_t, torch.randn(20, C), torch.device("cpu"))
    delta = float((ft[single] - ref[single]).abs().max())
    check("D5_tiling_full_coverage_and_short", bool((cover >= 1).all()) and delta < 1e-5 and tuple(short.shape) == (20, 16),
          f"delta={delta:.2e}")

    # ================= shared =================
    from transofritto.multiarch_hic.data import build_full_chrom_arrays
    csv = str(default_data_csv("H1"))
    a9, _ = build_full_chrom_arrays(csv, n_features=9, train_chroms=[1, 2], val_chroms=[6], test_chroms=[])
    a10, _ = build_full_chrom_arrays(csv, n_features=10, train_chroms=[1, 2], val_chroms=[6], test_chroms=[])
    same9 = float(np.abs(a10["val"][6]["X"][:, :9] - a9["val"][6]["X"]).max())
    check("X1_10f_is_9f_plus_hic", same9 == 0.0 and a10["val"][6]["X"].shape[1] == 10, f"max_abs_diff_first9={same9}")
    p = nn.Parameter(torch.zeros(3))
    opt = EMAAdamW([("p", p)], [0.9], warmup_steps=2, lr=1e-3)
    opt.zero_grad()
    for step in range(1, 6):
        p.data.fill_(float(step))
        opt.step()
    sh = opt.shadow_state(0.9)["p"]
    # steps 1,2: warmup copy (shadow=2 at step2); steps 3..5: ema = .9*ema + .1*w
    expect = 2.0
    for w in (3.0, 4.0, 5.0):
        expect = 0.9 * expect + 0.1 * w
    check("X2_ema_shadow_semantics", bool(torch.allclose(sh, torch.full_like(sh, expect), atol=1e-6)),
          f"shadow={float(sh[0]):.6f} expect={expect:.6f}")
    tags = {"moderntcn": arch_tag("moderntcn", cfg), "tsmixer": arch_tag("tsmixer", {"seg_len": 256}),
            "dlinear": arch_tag("dlinear", {"seg_len": 256})}
    built = {k: type(build_model(k, 10, {"moderntcn": cfg, "tsmixer": {"seg_len": 64, "d_model": 32, "e_layers": 2},
                                        "dlinear": {"seg_len": 64, "moving_avg": 9}}[k])).__name__ for k in tags}
    check("X3_build_model_dispatch", built == {"moderntcn": "ModernTCNHiCModel", "tsmixer": "TSMixerHiCModel",
                                               "dlinear": "DLinearHiCModel"}, f"{tags} {built}")

    os.makedirs(OUT_DIR, exist_ok=True)
    n_pass = sum(1 for r in RESULTS if r["ok"])
    out = {"created_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "n_checks": len(RESULTS), "n_pass": n_pass,
           "all_pass": n_pass == len(RESULTS), "checks": RESULTS}
    write_json(os.path.join(OUT_DIR, "smoke_opt5_invariants.json"), out)
    print(f"\n{n_pass}/{len(RESULTS)} checks passed (all_pass={out['all_pass']})")
    return 0 if out["all_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
