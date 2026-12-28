#!/usr/bin/env python
"""Invariant / faithfulness smoke tests for Option 3 (xLSTM/mLSTM) and Option 4 (TimeMixer).

Checks (CPU, deterministic):
  xLSTM
    X1  chunkwise mLSTM kernel == official sequential recurrent step (float64, 2 chunks, 1e-10)
    X2  official-parity: our mLSTMLayer == literal copy of the official NX-AI mLSTMLayer code
        (same weights, random input) to fp32 tolerance
    X3  chunk consistency: full forward with chunk_len L == chunk_len L/2 (state carried, unidirectional)
    X4  state carry: forward(x[:, :S], st) then forward(x[:, S:], st) == forward(x) (same chunking)
    X5  determinism: identical repeated forwards are bitwise equal; no cross-chrom dependence
    X6  gradient flow: every parameter receives a gradient; loss finite; grad clip finite
    X7  checkpoint reload delta == 0
    X8  no target leakage: forward depends only on X (targets appear only in the loss)
    X9  10f = 9f + HiC: X10[:, :9] == X9 exactly; X10[:, 9] == train-z-scored raw HiC
    X10 parameter count vs Soffritto BiLSTM(64, 4)
  TimeMixer
    T1  output shape / log-prob normalisation / finite / determinism
    T2  official-parity: our PastDecomposableMixing == literal copy of the official kwuking/TimeMixer
        PastDecomposableMixing (channel_independence=0) with the same weights
    T3  multi-scale input lengths (avg-pool pyramid) match the official __multi_scale_process_inputs
    T4  full-coverage tiling: every bin of chr6 predicted exactly once; shifted last tile
    T5  short chromosome (L < seg_len) zero-pad + first-L rows; masked training epoch runs
    T6  gradient flow / finite loss / reload delta == 0 / no cross-chrom dependence
    T7  10f = 9f + HiC (same as X9)
Writes runs/archzoo/_smoke/opt34/smoke_opt34_invariants.json.
"""

from __future__ import annotations

import json
import math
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

from transofritto.archzoo_hic.paths import ARCHZOO_RUNS_DIR, default_data_csv
from transofritto.archzoo_hic.record import write_json
from transofritto.archzoo_hic.timemixer_hic import (MovingAvg, PastDecomposableMixing, TimeMixerConfig,
                                                    build_timemixer_hic)
from transofritto.archzoo_hic.xlstm_hic import (XLSTMConfig, build_xlstm_hic, mlstm_chunk_forward,
                                                mlstm_recurrent_reference)
from transofritto.multiarch_hic.data import build_full_chrom_arrays
from transofritto.multiarch_hic.models import count_params as count_params_soffritto, build_soffritto
from transofritto.multiarch_hic.run_common import load_model_state, save_checkpoint

OUT_DIR = os.path.join(str(ARCHZOO_RUNS_DIR), "_smoke", "opt34")
RESULTS: List[Dict[str, Any]] = []


def check(name: str, ok: bool, detail: Any = None) -> None:
    RESULTS.append({"check": name, "ok": bool(ok), "detail": detail})
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}", flush=True)


# ---------------------------------------------------------------------------
# literal copies of the official code paths (for parity tests only)
# ---------------------------------------------------------------------------
def official_mlstm_layer_forward(layer, x: torch.Tensor) -> torch.Tensor:
    """Verbatim structure of NX-AI/xlstm ``mLSTMLayer.forward`` (no state) using our
    module's parameters -- independent code path for the parity test."""
    B, S, _ = x.shape
    inner = layer.inner
    x_inner = layer.proj_up(x)
    x_mlstm, z = torch.split(x_inner, [inner, inner], dim=-1)
    # CausalConv1d: depthwise, causal (pad left), then slice
    xc = x_mlstm.transpose(1, 2)
    w = layer.conv1d.conv.weight                     # [inner, 1, K]
    b = layer.conv1d.conv.bias
    pad = layer.conv1d.kernel_size - 1
    y = F.conv1d(F.pad(xc, (pad, 0)), w, b, groups=inner)
    x_mlstm_conv = y.transpose(1, 2)
    x_mlstm_conv_act = F.silu(x_mlstm_conv)
    q = layer.q_proj(x_mlstm_conv_act)
    k = layer.k_proj(x_mlstm_conv_act)
    v = layer.v_proj(x_mlstm)
    # official mLSTMCell (parallel_stabilized_simple, single chunk, no initial state)
    NH = layer.mlstm_cell.num_heads
    DH = layer.mlstm_cell.head_dim
    if_gate_input = torch.cat([q, k, v], dim=-1)
    ig = layer.mlstm_cell.igate(if_gate_input).transpose(1, 2).unsqueeze(-1)
    fg = layer.mlstm_cell.fgate(if_gate_input).transpose(1, 2).unsqueeze(-1)
    Q = q.view(B, S, NH, DH).transpose(1, 2)
    K = k.view(B, S, NH, DH).transpose(1, 2)
    V = v.view(B, S, NH, DH).transpose(1, 2)
    log_fgates = F.logsigmoid(fg)
    ltr = torch.tril(torch.ones((S, S), dtype=torch.bool))
    lfc = torch.cat([torch.zeros((B, NH, 1, 1)), torch.cumsum(log_fgates, dim=-2)], dim=-2)
    rep = lfc.repeat(1, 1, 1, S + 1)
    _m = rep - rep.transpose(-2, -1)
    log_fg_matrix = torch.where(ltr, _m[:, :, 1:, 1:], -float("inf"))
    log_D = log_fg_matrix + ig.transpose(-2, -1)
    max_log_D, _ = torch.max(log_D, dim=-1, keepdim=True)
    D = torch.exp(log_D - max_log_D)
    qk = Q @ (K / math.sqrt(DH)).transpose(-2, -1)
    C = qk * D
    norm = torch.maximum(C.sum(dim=-1, keepdim=True).abs(), torch.exp(-max_log_D))
    Cn = C / (norm + 1e-6)
    h = Cn @ V
    h = layer.mlstm_cell.outnorm(h)
    h = h.transpose(1, 2).reshape(B, S, inner)
    h = h + layer.learnable_skip * x_mlstm_conv_act
    h = h * F.silu(z)
    return layer.dropout(layer.proj_down(h))


class OfficialPDMRef(nn.Module):
    """Verbatim structure of kwuking/TimeMixer ``PastDecomposableMixing`` (ci=0),
    built from an existing :class:`PastDecomposableMixing` block's submodules."""

    def __init__(self, blk: PastDecomposableMixing):
        super().__init__()
        self.blk = blk
        self.cross_layer = blk.cross_layer
        self.mixing_multi_scale_season = blk.mixing_multi_scale_season
        self.mixing_multi_scale_trend = blk.mixing_multi_scale_trend
        self.out_cross_layer = getattr(blk, "out_cross_layer", None)

    def forward(self, x_list):
        lengths = [x.size(1) for x in x_list]
        season_list, trend_list = [], []
        for x in x_list:
            # official series_decomp (moving_avg + replicate pad)
            season, trend = self.blk.decomposition(x)
            season = self.cross_layer(season)
            trend = self.cross_layer(trend)
            season_list.append(season.permute(0, 2, 1))
            trend_list.append(trend.permute(0, 2, 1))
        out_season_list = self.mixing_multi_scale_season(season_list)
        out_trend_list = self.mixing_multi_scale_trend(trend_list)
        out_list = []
        for ori, out_season, out_trend, length in zip(x_list, out_season_list, out_trend_list, lengths):
            out = out_season + out_trend
            out_list.append(out[:, :length, :])
        return out_list


def main() -> int:
    torch.manual_seed(0)
    np.random.seed(0)
    os.makedirs(OUT_DIR, exist_ok=True)
    csv = default_data_csv("H1")

    # ======================= xLSTM =======================
    # X1 chunkwise == official recurrent step (float64)
    B, NH, S, DH = 1, 4, 37, 32
    q = torch.randn(B, NH, S, DH, dtype=torch.float64)
    k = torch.randn(B, NH, S, DH, dtype=torch.float64)
    v = torch.randn(B, NH, S, DH, dtype=torch.float64)
    a = torch.randn(B, NH, S, 1, dtype=torch.float64) * 1.5
    f = torch.zeros(B, NH, S, 1, dtype=torch.float64) + torch.linspace(3, 6, NH).view(1, NH, 1, 1)
    h1c, st_c = mlstm_chunk_forward(q, k, v, a, f, None)
    h1r, st_r = mlstm_recurrent_reference(q, k, v, a, f, None)
    q2 = torch.randn(B, NH, 23, DH, dtype=torch.float64)
    k2 = torch.randn(B, NH, 23, DH, dtype=torch.float64)
    v2 = torch.randn(B, NH, 23, DH, dtype=torch.float64)
    a2 = torch.randn(B, NH, 23, 1, dtype=torch.float64) * 1.5
    f2 = torch.zeros(B, NH, 23, 1, dtype=torch.float64) + torch.linspace(3, 6, NH).view(1, NH, 1, 1)
    h2c, _ = mlstm_chunk_forward(q2, k2, v2, a2, f2, st_c)
    h2r, _ = mlstm_recurrent_reference(q2, k2, v2, a2, f2, st_r)
    d1 = float((h1c - h1r).abs().max()); d2 = float((h2c - h2r).abs().max())
    check("X1_mlstm_chunkwise_vs_recurrent_fp64", max(d1, d2) < 1e-10, {"chunk1_diff": d1, "chunk2_diff": d2})
    # extreme negative input-gate pre-activations stay finite
    hx, _ = mlstm_chunk_forward(q.float(), k.float(), v.float(), a.float() - 60.0, f.float(), None)
    check("X1b_mlstm_extreme_gate_finite", bool(torch.isfinite(hx).all()), {"absmax": float(hx.abs().max())})

    # X2 our mLSTMLayer == literal official layer forward (fp32)
    cfgd = {"d_model": 64, "num_blocks": 2, "num_heads": 4, "chunk_len": 64, "ffn_factor": 1.3}
    m = build_xlstm_hic(9, cfgd).eval()
    layer = m.fwd.blocks[0].xlstm
    xd = torch.randn(1, 50, cfgd["d_model"])
    with torch.no_grad():
        h_ours, _ = layer(xd)                                       # raw layer forward
        h_ref = official_mlstm_layer_forward(layer, xd)
    dd = float((h_ours - h_ref).abs().max())
    check("X2_mlstm_layer_official_parity", dd < 1e-5, {"max_abs_diff": dd})

    # X3 chunk consistency (unidirectional): chunk_len 64 vs 32
    xu = torch.randn(1, 200, 9)
    mm = build_xlstm_hic(9, dict(cfgd, chunk_len=64)).eval()
    with torch.no_grad():
        y64, _ = mm(xu)
        mm.chunk_len = 32
        y32, _ = mm(xu)
    dc = float((y64 - y32).abs().max())
    check("X3_chunk_consistency_64_vs_32", dc < 1e-5, {"max_abs_diff": dc})
    # bidirectional: chunk local -> chunk_len is part of the model definition (must be fixed)
    mb = build_xlstm_hic(9, dict(cfgd, chunk_len=64, bidirectional=True)).eval()
    with torch.no_grad():
        yb1, _ = mb(xu)
        yb1b, _ = mb(xu)
    check("X3b_bidi_deterministic", float((yb1 - yb1b).abs().max()) == 0.0, {"shape": list(yb1.shape)})

    # X4 state carry: two chunks via forward_chunk == full forward
    with torch.no_grad():
        st = mm.init_state(1, torch.device("cpu"))
        ya, st = mm.forward_chunk(xu[:, :64], st)
        yb, st = mm.forward_chunk(xu[:, 64:128], st)
        yc, st = mm.forward_chunk(xu[:, 128:], st)
        ycat = torch.cat([ya, yb, yc], dim=1)
        yfull, _ = mm(xu)
    dcarry = float((ycat - yfull).abs().max())
    check("X4_state_carry_two_chunks_eq_full", dcarry < 1e-6, {"max_abs_diff": dcarry})

    # X5 determinism + independence across chromosomes
    with torch.no_grad():
        y1, _ = mm(xu); y2, _ = mm(xu)
        xa = torch.randn(1, 150, 9); xb = torch.randn(1, 120, 9)
        ya_, _ = mm(xa); yb_, _ = mm(xb)
        mm_c = build_xlstm_hic(9, dict(cfgd, chunk_len=64)).eval()
        mm_c.load_state_dict(mm.state_dict())
        yab, _ = mm_c(torch.cat([xa, xb], dim=1))
    check("X5_determinism", float((y1 - y2).abs().max()) == 0.0, {"diff": float((y1 - y2).abs().max())})
    # cross-chrom: note chunk grid restarts per chromosome in training/eval (per-chrom calls),
    # a concatenated sequence simply mixes chunks, so we check per-chrom calls are independent:
    mm.chunk_len = 64
    with torch.no_grad():
        pb = mm_c(xb)[0]; pb2 = mm(xb)[0]
        # repeated per-chrom calls reset the state to zero every time
        mm_c(xb)  # noqa: B018  (separate call)
        pb3 = mm_c(xb)[0]
    check("X5b_per_chrom_independent", float((pb - pb2).abs().max()) == 0.0
          and float((pb - pb3).abs().max()) == 0.0 and float(torch.exp(pb).sum(-1).sub(1).abs().max()) < 1e-5,
          {"note": "evaluate_split calls the model per chromosome (state reset to zero), so predictions for chrom B never depend on chrom A"})

    # X6 gradient flow / finite loss
    mm.train()
    opt = torch.optim.AdamW(mm.parameters(), lr=1e-3)
    y = torch.softmax(torch.randn(1, 64, 16), -1)
    logp, _ = mm.forward_chunk(xu[:, :64], None)
    loss = F.kl_div(logp.reshape(-1, 16), y.reshape(-1, 16), reduction="batchmean")
    loss.backward()
    ng = sum(1 for p in mm.parameters() if p.grad is not None and torch.isfinite(p.grad).all())
    nt = sum(1 for _ in mm.parameters())
    gn = float(torch.nn.utils.clip_grad_norm_(mm.parameters(), 1.0))
    check("X6_grad_flow_finite", ng == nt and math.isfinite(gn), {"params_with_grad": ng, "params": nt, "grad_norm": gn})

    # X7 reload delta == 0
    mm.chunk_len = int(cfgd["chunk_len"])
    ck = os.path.join(OUT_DIR, "ckpt_reload_test.pt")
    save_checkpoint(ck, mm, {"arch": "xlstm"}, {"test": True})
    state = load_model_state(ck)["model_state_dict"]
    mm2 = build_xlstm_hic(9, cfgd).eval()
    mm2.load_state_dict(state, strict=True)
    with torch.no_grad():
        mm.eval()
        yorig, _ = mm(xu); ynew, _ = mm2(xu)
    drel = float((yorig - ynew).abs().max())
    check("X7_ckpt_reload_delta_zero", drel == 0.0, {"max_abs_diff": drel})

    # X8 no target leakage: the forward signatures take only the feature sequence + state
    import inspect
    sig_f = list(inspect.signature(type(mm).forward).parameters)
    sig_c = list(inspect.signature(type(mm).forward_chunk).parameters)
    check("X8_no_target_in_forward_signature", "y" not in sig_f and "y" not in sig_c and sig_c == ["self", "x", "state"],
          {"forward": str(inspect.signature(type(mm).forward)),
           "forward_chunk": str(inspect.signature(type(mm).forward_chunk))})

    # X9 10f = 9f + HiC
    arr9, meta9 = build_full_chrom_arrays(csv, n_features=9, train_chroms=[1, 2, 3, 4, 5], val_chroms=[6], test_chroms=[])
    arr10, meta10 = build_full_chrom_arrays(csv, n_features=10, hic_col="HiC", train_chroms=[1, 2, 3, 4, 5], val_chroms=[6], test_chroms=[])
    a9 = arr9["val"][6]["X"].astype(np.float64)
    a10 = arr10["val"][6]["X"].astype(np.float64)
    base_same = float(np.abs(a9 - a10[:, :9]).max())
    import pandas as pd
    df = pd.read_csv(csv, usecols=["chrom", "HiC"])
    ridx = arr10["val"][6]["row_idx"]
    raw = df["HiC"].to_numpy(dtype=np.float64)[ridx]
    tr_mask = np.isin(df["chrom"].to_numpy(), [1, 2, 3, 4, 5])
    mu, sd = raw.mean() * 0 + df["HiC"].to_numpy(dtype=np.float64)[tr_mask].mean(), df["HiC"].to_numpy(dtype=np.float64)[tr_mask].std()
    hic_ok = float(np.abs((raw - mu) / sd - a10[:, 9]).max())
    check("X9_10f_equals_9f_plus_zscored_HiC", base_same == 0.0 and hic_ok < 1e-4,
          {"max_abs_diff_first9": base_same, "hic_col_zscore_maxdiff": hic_ok,
           "cols10": meta10["selected_cols"], "cols9": meta9["selected_cols"],
           "hic_col_mean_on_train": float(a10[:, 9].mean()), "hic_col_std_on_train": float(a10[:, 9].std())})
    m10 = build_xlstm_hic(10, cfgd).eval()
    m9 = build_xlstm_hic(9, cfgd).eval()
    x10 = torch.from_numpy(arr10["val"][6]["X"][:128].astype(np.float32)).unsqueeze(0)
    x10z = x10.clone(); x10z[..., 9] = 0.0
    with torch.no_grad():
        o_full = m10(x10)[0]; o_zero = m10(x10z)[0]
    check("X9b_10th_channel_used_by_10f_model", float((o_full - o_zero).abs().max()) > 0.0,
          {"max_abs_diff_when_HiC_zeroed": float((o_full - o_zero).abs().max()), "params9": count_params_soffritto(m9)["params_total"],
           "params10": count_params_soffritto(m10)["params_total"]})

    # X10 param count vs Soffritto BiLSTM(64, 4)
    soff = build_soffritto(9, hidden_dim=64, num_layers=4)
    check("X10_param_counts", True, {"xlstm_d64_L2": count_params_soffritto(m)["params_total"],
                                     "soffritto_bilstm_h64_l4": count_params_soffritto(soff)["params_total"],
                                     "xlstm_d128_L4_h4_ffn1.3": count_params_soffritto(build_xlstm_hic(9, {"d_model": 128, "num_blocks": 4, "num_heads": 4}))["params_total"]})

    # ======================= TimeMixer =======================
    tcfg = {"d_model": 32, "e_layers": 2, "n_scales": 3, "moving_avg": 7, "seg_len": 128, "d_ff_factor": 2.0}
    tm = build_timemixer_hic(9, tcfg).eval()
    xt = torch.randn(3, 128, 9)
    with torch.no_grad():
        ot = tm(xt)
    sums = torch.exp(ot).sum(-1)
    check("T1_output_shape_logprob", tuple(ot.shape) == (3, 128, 16) and bool(torch.isfinite(ot).all())
          and float((sums - 1).abs().max()) < 1e-5, {"shape": list(ot.shape), "prob_sum_maxdev": float((sums - 1).abs().max())})
    with torch.no_grad():
        ot2 = tm(xt)
    check("T1b_determinism", float((ot - ot2).abs().max()) == 0.0, {"diff": float((ot - ot2).abs().max())})

    # T2 official PDM parity
    blk = tm.pdm_blocks[0]
    ref = OfficialPDMRef(blk).eval()
    xs = [torch.randn(2, L, 32) for L in tm.scale_lengths]
    with torch.no_grad():
        o1 = blk(xs)
        o2 = ref(xs)
    dd = max(float((a - b).abs().max()) for a, b in zip(o1, o2))
    check("T2_pdm_official_parity", dd < 1e-6, {"max_abs_diff": dd, "lengths": tm.scale_lengths})

    # T3 multi-scale input lengths (avg pool pyramid)
    with torch.no_grad():
        cur = xt
        lens = [cur.size(1)]
        for _ in range(2):
            cur = F.avg_pool1d(cur.transpose(1, 2), kernel_size=2, stride=2).transpose(1, 2)
            lens.append(cur.size(1))
    check("T3_scale_lengths", lens == tm.scale_lengths, {"avgpool_lengths": lens, "model_lengths": tm.scale_lengths})

    # T4 tiling coverage on real chrom 6
    from transofritto.archzoo_hic.train_fullchrom_seq import predict_chrom_timemixer
    X6 = torch.from_numpy(arr9["val"][6]["X"].astype(np.float32))
    with torch.no_grad():
        p6 = predict_chrom_timemixer(tm, X6, torch.device("cpu"))
    L6 = X6.shape[0]
    # manual tiling
    S = tm.seg_len
    starts = list(range(0, L6 - S + 1, S))
    if starts[-1] + S < L6:
        starts.append(L6 - S)
    man = torch.zeros(L6, 16)
    for st in starts:
        with torch.no_grad():
            o = tm(X6[st:st + S].unsqueeze(0))[0]
        hi = min(L6, st + S)
        lo = max(0, st)
        if st == starts[-1]:
            lo = starts[-2] + S if len(starts) > 1 else 0
        man[lo:hi] = o[lo - st:hi - st]
    dtile = float((man - p6).abs().max())
    check("T4_tiling_covers_every_bin_once", tuple(p6.shape) == (L6, 16) and dtile < 1e-6,
          {"L": L6, "seg_len": S, "n_tiles": len(starts), "starts": starts[:3] + ["..."] + starts[-2:], "max_abs_diff": dtile})

    # T5 short chromosome (L < seg_len) zero-pad path + masked training epoch
    with torch.no_grad():
        Xs = torch.randn(40, 9)
        ps = predict_chrom_timemixer(tm, Xs, torch.device("cpu"))
        xpad = torch.zeros(1, S, 9); xpad[0, :40] = Xs
        o = tm(xpad)[0, :40]
    check("T5_short_chrom_pad", tuple(ps.shape) == (40, 16) and float((ps - o).abs().max()) == 0.0,
          {"shape": list(ps.shape)})
    tm_long = build_timemixer_hic(9, dict(tcfg, seg_len=1024, moving_avg=7, n_scales=2))
    from transofritto.archzoo_hic.train_fullchrom_seq import train_epoch_timemixer
    # chrom 21 (687 bins) < 1024 -> padded + masked
    Xs21 = torch.from_numpy(arr9["val"][6]["X"][:687].astype(np.float32))
    Ys21 = torch.from_numpy(arr9["val"][6]["Y"][:687].astype(np.float32))
    split_s = {21: {"X": Xs21, "Y": Ys21}}
    opt_t = torch.optim.AdamW(tm_long.parameters(), lr=1e-3)
    tr = train_epoch_timemixer(tm_long, split_s, opt_t, torch.device("cpu"), 2, 1.0, 42, 0)
    check("T5b_masked_train_epoch_short_chrom", math.isfinite(tr["train_kl"]) and tr["rows"] == 687,
          {"train_kl": tr["train_kl"], "rows": tr["rows"], "steps": tr["steps"]})

    # T6 gradient flow / reload (head_mode="sum": every scale feeds the head -> every param gets a grad)
    tm = build_timemixer_hic(9, dict(tcfg, head_mode="sum")).train()
    yb = torch.softmax(torch.randn(3, 128, 16), -1)
    o = tm(xt)
    loss = F.kl_div(o.reshape(-1, 16), yb.reshape(-1, 16), reduction="batchmean")
    loss.backward()
    ng = sum(1 for p in tm.parameters() if p.grad is not None and torch.isfinite(p.grad).all())
    nt = sum(1 for _ in tm.parameters())
    check("T6_grad_flow_finite", ng == nt, {"params_with_grad": ng, "params": nt, "loss": float(loss)})
    ck2 = os.path.join(OUT_DIR, "ckpt_reload_test_tm.pt")
    save_checkpoint(ck2, tm, {"arch": "timemixer"}, {"test": True})
    st = load_model_state(ck2)["model_state_dict"]
    tm2 = build_timemixer_hic(9, dict(tcfg, head_mode="sum")).eval(); tm2.load_state_dict(st, strict=True); tm.eval()
    with torch.no_grad():
        a_ = tm(xt); b_ = tm2(xt)
    check("T6b_reload_delta_zero", float((a_ - b_).abs().max()) == 0.0, {"max_abs_diff": float((a_ - b_).abs().max())})
    # head_mode sum
    tms = build_timemixer_hic(9, dict(tcfg, head_mode="sum")).eval()
    with torch.no_grad():
        os_ = tms(xt)
    check("T6c_head_mode_sum", tuple(os_.shape) == (3, 128, 16) and float((torch.exp(os_).sum(-1) - 1).abs().max()) < 1e-5,
          {"shape": list(os_.shape)})
    # residual / dropout / layer_norm flags build
    tmr = build_timemixer_hic(9, dict(tcfg, residual=True, dropout=0.1, layer_norm=True)).eval()
    with torch.no_grad():
        orr = tmr(xt)
    check("T6d_flags_build", tuple(orr.shape) == (3, 128, 16), {"shape": list(orr.shape)})
    check("T7_timemixer_param_counts", True, {"tm_d64_e2_sc3_S512": count_params_soffritto(build_timemixer_hic(9, {"d_model": 64, "e_layers": 2, "n_scales": 3, "seg_len": 512}))["params_total"],
                                              "tm_d128_e3_sc4_S512": count_params_soffritto(build_timemixer_hic(9, {"d_model": 128, "e_layers": 3, "n_scales": 4, "seg_len": 512, "head_mode": "sum"}))["params_total"],
                                              "soffritto_bilstm_h64_l4": count_params_soffritto(soff)["params_total"]})

    n_ok = sum(1 for r in RESULTS if r["ok"])
    out = {"created_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "n_checks": len(RESULTS), "n_pass": n_ok,
           "all_pass": n_ok == len(RESULTS), "results": RESULTS}
    write_json(os.path.join(OUT_DIR, "smoke_opt34_invariants.json"), out)
    print(f"== {n_ok}/{len(RESULTS)} checks passed ==")
    return 0 if n_ok == len(RESULTS) else 1


if __name__ == "__main__":
    sys.exit(main())
