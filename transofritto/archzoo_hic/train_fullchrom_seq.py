#!/usr/bin/env python
"""Honest full-chromosome trainer for the Option 3 (xLSTM/mLSTM), Option 4 (TimeMixer) and
Option 5 (ModernTCN / TSMixer / DLinear) sequence-labeling backbones.

Protocol (identical to the Soffritto baselines / ``train_soffritto_ext.py``):

* train = chromosomes 1..22 \\ {6, 9}; scalers fit on the training chromosomes only
  (``multiarch_hic.data.build_full_chrom_arrays``); val = chr6 (selection / early stop);
  test = chr9 is built + evaluated ONCE at the end of a final run with the best-val
  checkpoint; ``--val_only`` never builds the test split (test_chroms=[]).
* Inputs per chromosome: standardised feature matrix ``X`` ``[L, 9 or 10]`` (10f = 9 base
  columns + ``HiC`` eig100 as the 10th channel).  Targets ``Y`` (16 fractions) are used in
  the loss only — never in the forward pass.
* Loss = ``F.kl_div(logp.reshape(-1,16), y.reshape(-1,16), reduction='batchmean')`` = mean
  per-row KL(q || p) (identical to the Soffritto / multiarch objective).
* Optimiser: AdamW, constant LR, grad clip 1.0.  One step per chunk (xLSTM) / per segment
  batch (TimeMixer).

Architecture-specific training:

* ``xlstm``: one chromosome at a time (batch 1), chunks of ``chunk_len`` bins, mLSTM state
  (C, n, m) + causal-conv state carried across chunks of the same chromosome and detached
  between chunks (truncated BPTT), reset to zero at every chromosome.  Evaluation: the same
  chunkwise kernel run over the full chromosome with the state carried (full-chromosome
  forward, chunking consistent with training).
* ``timemixer`` / ``tsmixer`` / ``dlinear``: random crops of ``seg_len`` bins per
  chromosome (``round(L / seg_len)`` crops per chromosome per epoch), shuffled into batches
  of ``batch_size`` segments; chromosomes shorter than ``seg_len`` are zero-padded and
  masked out of the loss.  Evaluation: deterministic full coverage — non-overlapping tiles
  of ``seg_len`` bins, last tile right-aligned to the chromosome end, only uncovered bins
  kept (zero padding + masking only when L < seg_len).
* ``moderntcn``: fully convolutional dense-stem ModernTCN — one forward/optimizer step per
  chromosome (whole chromosome, batch 1, no padding, no tiling; shuffled chromosome order
  per epoch); evaluation = one full-chromosome forward.  No cross-chromosome state.

Optional EMA arm (``--ema_decay > 0``, used for the TimeMixer + EMA0.9999 add-on): the
optimizer is an ``EMAAdamW`` shadow-weight wrapper (same semantics as
``train_ema_soffritto.py``: shadow tracks the weights for the first ``ema_warmup_epochs``
epochs, then ``ema <- d*ema + (1-d)*w`` after every step).  Raw and EMA each keep their own
best-val chr6 checkpoint; early stopping is driven by the raw arm (identical trajectory to
the baseline); at the end each arm's best-val checkpoint is evaluated on val chr6 and test
chr9 ONCE (test never touched during training/HPO).  ``--val_only`` never builds test.

Run directory ``<runs_root>/<run_id>/``: best_model.pt, metrics.json, config.json,
run_meta.json, train.log, test_predictions.npz (+ ``.ivmex`` record in final mode).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

if __package__ in (None, ""):
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
    __package__ = "transofritto.archzoo_hic"

import numpy as np
import torch
import torch.nn.functional as F

from transofritto.hic_hybrid.data import (DEFAULT_TEST_CHROMS, DEFAULT_TRAIN_CHROMS,
                                          DEFAULT_VAL_CHROMS)
from transofritto.hic_hybrid.exp import (Logger, compute_metrics_from_logp, environment_info,
                                         git_info, mem_stats, now_iso, select_device, set_seed,
                                         system_memory_info)
from transofritto.multiarch_hic.data import (DEFAULT_HIC_COL, HIC_COL_CHOICES,
                                             build_full_chrom_arrays, feature_cols)
from transofritto.multiarch_hic.record import format_command
from transofritto.multiarch_hic.run_common import (TrainingDiverged, load_model_state,
                                                   save_checkpoint)
from transofritto.archzoo_hic.paths import ARCHZOO_RUNS_DIR, EXP_ROOT_DEFAULT, default_data_csv
from transofritto.archzoo_hic.record import jsonable, write_experiment_record, write_json
from transofritto.archzoo_hic.dlinear_hic import build_dlinear_hic
from transofritto.archzoo_hic.moderntcn_hic import build_moderntcn_hic
from transofritto.archzoo_hic.timemixer_hic import build_timemixer_hic
from transofritto.archzoo_hic.train_ema_soffritto import EMAAdamW
from transofritto.archzoo_hic.tsmixer_hic import build_tsmixer_hic
from transofritto.archzoo_hic.xlstm_hic import build_xlstm_hic

OPT34_HPO_DIR = os.path.join(str(ARCHZOO_RUNS_DIR), "_opt34_hpo")
OPT5_HPO_DIR = os.path.join(str(ARCHZOO_RUNS_DIR), "_opt5_hpo")
ARCHS = ("xlstm", "timemixer", "moderntcn", "tsmixer", "dlinear")
SEGMENT_ARCHS = ("timemixer", "tsmixer", "dlinear")   # fixed-seg_len tiled segment models
FULLCHROM_ARCHS = ("moderntcn",)                      # fully convolutional full-chromosome models


# ---------------------------------------------------------------------------
# model construction / tags
# ---------------------------------------------------------------------------
def build_model(arch: str, n_features: int, arch_config: Dict[str, Any]) -> torch.nn.Module:
    if arch == "xlstm":
        return build_xlstm_hic(n_features, arch_config)
    if arch == "timemixer":
        return build_timemixer_hic(n_features, arch_config)
    if arch == "moderntcn":
        return build_moderntcn_hic(n_features, arch_config)
    if arch == "tsmixer":
        return build_tsmixer_hic(n_features, arch_config)
    if arch == "dlinear":
        return build_dlinear_hic(n_features, arch_config)
    raise ValueError(f"unknown arch {arch!r}")


def arch_tag(arch: str, c: Dict[str, Any]) -> str:
    if arch == "xlstm":
        return (f"d{int(c.get('d_model', 128))}_L{int(c.get('num_blocks', 4))}_h{int(c.get('num_heads', 4))}"
                f"_ffn{float(c.get('ffn_factor', 1.3)):g}_bi{int(bool(c.get('bidirectional', False)))}"
                f"_ck{int(c.get('chunk_len', 128))}_dr{float(c.get('dropout', 0.0)):g}")
    if arch == "moderntcn":
        dims = c.get("dims", [32, 64])
        nb = c.get("num_blocks", [2, 2])
        ls = c.get("large_size", [51, 51])
        return (f"d{'-'.join(str(int(x)) for x in dims)}_b{'-'.join(str(int(x)) for x in nb)}"
                f"_k{'-'.join(str(int(x)) for x in ls)}_ps{int(c.get('patch_size', 8))}_dr{float(c.get('dropout', 0.1)):g}")
    if arch == "tsmixer":
        return (f"d{int(c.get('d_model', 128))}_e{int(c.get('e_layers', 4))}_S{int(c.get('seg_len', 256))}"
                f"_dr{float(c.get('dropout', 0.1)):g}_n{c.get('norm', 'none')}")
    if arch == "dlinear":
        return (f"S{int(c.get('seg_len', 256))}_ma{int(c.get('moving_avg', 25))}"
                f"_ind{int(bool(c.get('individual', False)))}")
    return (f"d{int(c.get('d_model', 64))}_e{int(c.get('e_layers', 2))}_sc{int(c.get('n_scales', 3))}"
            f"_ma{int(c.get('moving_avg', 25))}_S{int(c.get('seg_len', 512))}_ff{float(c.get('d_ff_factor', 2.0)):g}"
            f"_res{int(bool(c.get('residual', False)))}_hd{c.get('head_mode', 'finest')}_dr{float(c.get('dropout', 0.0)):g}")


def count_params(model: torch.nn.Module) -> Dict[str, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"params_total": int(total), "params_trainable": int(trainable)}


def torch_split(arrays_split: Dict[int, Dict[str, np.ndarray]]) -> Dict[int, Dict[str, torch.Tensor]]:
    out = {}
    for c in sorted(arrays_split.keys()):
        e = arrays_split[c]
        out[int(c)] = {"X": torch.from_numpy(np.ascontiguousarray(e["X"], dtype=np.float32)),
                       "Y": torch.from_numpy(np.ascontiguousarray(e["Y"], dtype=np.float32))}
    return out


# ---------------------------------------------------------------------------
# full-chromosome prediction / evaluation
# ---------------------------------------------------------------------------
@torch.no_grad()
def predict_chrom_xlstm(model, X: torch.Tensor, device: torch.device) -> torch.Tensor:
    """X: [L, C] tensor -> log-probs [L, 16] (CPU float32); full-chromosome chunked forward."""
    model.eval()
    logp, _ = model(X.unsqueeze(0).to(device))
    return logp[0].float().cpu()


@torch.no_grad()
def predict_chrom_timemixer(model, X: torch.Tensor, device: torch.device,
                            batch_tiles: int = 16) -> torch.Tensor:
    """X: [L, C] tensor -> log-probs [L, 16] (CPU float32), exact full coverage.

    Tiles: starts 0, S, 2S, ...; if the last tile would exceed L it is shifted to L - S and
    only the bins not covered by earlier tiles are taken.  L < S: zero-pad to S and keep
    the first L rows.
    """
    model.eval()
    S = int(model.seg_len)
    L = int(X.shape[0])
    if L <= S:
        xpad = torch.zeros(1, S, X.shape[1], dtype=torch.float32)
        xpad[0, :L] = X
        y = model(xpad.to(device))[0, :L].float().cpu()
        return y
    starts: List[int] = []
    s = 0
    while s + S < L:
        starts.append(s)
        s += S
    starts.append(L - S)                     # right-aligned last tile
    out = torch.zeros(L, 16, dtype=torch.float32)
    prev_end = 0
    for b0 in range(0, len(starts), int(batch_tiles)):
        chunk = starts[b0:b0 + int(batch_tiles)]
        xb = torch.stack([X[st:st + S] for st in chunk], dim=0)
        yb = model(xb.to(device)).float().cpu()             # [B, S, 16]
        for i, st in enumerate(chunk):
            lo = max(prev_end, st)
            hi = min(L, st + S)
            if hi > lo:
                out[lo:hi] = yb[i, lo - st:hi - st]
            prev_end = max(prev_end, hi)
    if prev_end < L:  # pragma: no cover  (should not happen: last tile ends at L)
        raise RuntimeError(f"TimeMixer tiling left bins uncovered: {prev_end} < {L}")
    return out


@torch.no_grad()
def predict_chrom_fullconv(model, X: torch.Tensor, device: torch.device) -> torch.Tensor:
    """X: [L, C] -> log-probs [L, 16] (CPU float32) in ONE full-chromosome forward."""
    model.eval()
    logp = model(X.unsqueeze(0).to(device))
    out = logp[0].float().cpu()
    if out.shape[0] != X.shape[0]:
        raise RuntimeError(f"full-chromosome model returned {out.shape[0]} rows for {X.shape[0]} bins")
    return out


def predict_chrom(arch: str, model, X: torch.Tensor, device: torch.device) -> torch.Tensor:
    if arch == "xlstm":
        return predict_chrom_xlstm(model, X, device)
    if arch in FULLCHROM_ARCHS:
        return predict_chrom_fullconv(model, X, device)
    return predict_chrom_timemixer(model, X, device)


def evaluate_split(arch: str, model, split_arrays: Dict[int, Dict[str, np.ndarray]],
                   device: torch.device, compute_metrics: bool = True) -> Dict[str, Any]:
    """Full-coverage evaluation over a split; KL = row-weighted mean of per-row KL."""
    t0 = time.time()
    was_training = model.training
    model.eval()
    per: Dict[str, Any] = {}
    logps, ys, idxs = [], [], []
    kl_sum, n_rows = 0.0, 0
    for c in sorted(split_arrays.keys()):
        e = split_arrays[c]
        X = torch.from_numpy(np.ascontiguousarray(e["X"], dtype=np.float32))
        logp_t = predict_chrom(arch, model, X, device)             # [L,16] CPU
        y = e["Y"].astype(np.float32)
        kl = float(F.kl_div(logp_t, torch.from_numpy(y), reduction="batchmean").item())
        if not math.isfinite(kl):
            raise TrainingDiverged(f"non-finite eval KL on chrom {c}")
        kl_sum += kl * len(y)
        n_rows += len(y)
        if compute_metrics:
            logp_np = logp_t.numpy()
            m = compute_metrics_from_logp(logp_np, y.astype(np.float64))
            m["KL_batchmean_rows"] = kl
            per[str(int(c))] = {"rows": int(len(y)), "metrics": m}
            logps.append(logp_np)
            ys.append(y.astype(np.float64))
            idxs.append(e["row_idx"])
        else:
            per[str(int(c))] = {"rows": int(len(y)), "full": {"KL": kl}}
    if was_training:
        model.train()
    kl_mean = float(kl_sum / max(1, n_rows))
    out: Dict[str, Any] = {"kl": kl_mean, "per_chrom": per, "n_rows": n_rows, "sec": time.time() - t0}
    if compute_metrics and n_rows:
        lp = np.concatenate(logps)
        yy = np.concatenate(ys)
        mm = compute_metrics_from_logp(lp, yy)
        mm["KL_batchmean_rows"] = kl_mean
        out.update({"metrics": mm, "logp": lp, "y": yy, "row_idx": np.concatenate(idxs)})
    else:
        out.update({"metrics": {"KL": kl_mean, "KL_batchmean_rows": kl_mean},
                    "logp": np.zeros((0, 16), np.float32), "y": np.zeros((0, 16), np.float32),
                    "row_idx": np.zeros((0,), np.int64)})
    return out


# ---------------------------------------------------------------------------
# training epochs
# ---------------------------------------------------------------------------
def _mem(device: torch.device) -> Dict[str, Any]:
    ms = mem_stats(device)
    return {"mem_rss_mb": ms.get("rss_mb"), "mem_peak_rss_mb": ms.get("peak_rss_mb"),
            "mem_mps_driver_mb": ms.get("mps_driver_mb")}


def train_epoch_xlstm(model, split_t: Dict[int, Dict[str, torch.Tensor]], opt, device: torch.device,
                      grad_clip: float, seed: int, epoch: int, max_chunks: Optional[int] = None
                      ) -> Dict[str, Any]:
    """One pass over the training chromosomes in random chromosome order.

    Chunks of ``model.chunk_len`` bins; mLSTM + conv state carried across chunks of the
    same chromosome (detached between chunks), zero at chromosome start; one step per chunk.
    """
    model.train()
    chunk_len = int(model.chunk_len)
    rng = random.Random(int(seed) * 100003 + int(epoch))
    chroms = list(split_t.keys())
    rng.shuffle(chroms)
    loss_sum, kl_sum = 0.0, 0.0
    n_rows, n_steps = 0, 0
    last_gn = float("nan")
    t_epoch = time.time()
    for chrom in chroms:
        X = split_t[chrom]["X"]
        Y = split_t[chrom]["Y"]
        L = int(X.shape[0])
        state = model.init_state(1, device)
        for s in range(0, L, chunk_len):
            if max_chunks is not None and n_steps >= int(max_chunks):
                break
            e = min(L, s + chunk_len)
            xb = X[s:e].unsqueeze(0).to(device)
            yb = Y[s:e].unsqueeze(0).to(device)
            logp, state = model.forward_chunk(xb, state)
            loss = F.kl_div(logp.reshape(-1, 16), yb.reshape(-1, 16), reduction="batchmean")
            lv = float(loss.detach().item())
            if not math.isfinite(lv):
                raise TrainingDiverged(f"non-finite loss ({lv}) epoch {epoch+1} chrom {chrom} chunk {s}")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if grad_clip:
                last_gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), float(grad_clip)))
            opt.step()
            state = model.detach_state(state)
            t = e - s
            loss_sum += lv * t
            kl_sum += lv * t
            n_rows += t
            n_steps += 1
    sec = time.time() - t_epoch
    return {"train_loss": loss_sum / max(1, n_rows), "train_kl": kl_sum / max(1, n_rows),
            "steps": n_steps, "rows": n_rows, "epoch_sec": sec,
            "ms_per_step": 1000.0 * sec / max(1, n_steps), "last_grad_norm": last_gn, **_mem(device)}


def make_timemixer_segments(model, split_t: Dict[int, Dict[str, torch.Tensor]], rng: random.Random
                            ) -> List[Tuple[int, int, int]]:
    """Random crops of seg_len bins: round(L / seg_len) crops per chromosome."""
    S = int(model.seg_len)
    segs: List[Tuple[int, int, int]] = []
    for chrom in sorted(split_t.keys()):
        L = int(split_t[chrom]["X"].shape[0])
        n_crop = max(1, int(round(L / float(S))))
        for _ in range(n_crop):
            if L > S:
                st = rng.randint(0, L - S)
                segs.append((int(chrom), int(st), S))
            else:
                segs.append((int(chrom), 0, L))
    return segs


def train_epoch_timemixer(model, split_t: Dict[int, Dict[str, torch.Tensor]], opt, device: torch.device,
                          batch_size: int, grad_clip: float, seed: int, epoch: int,
                          max_chunks: Optional[int] = None) -> Dict[str, Any]:
    """One pass over random crops of the training chromosomes, batched segments."""
    model.train()
    S = int(model.seg_len)
    C = int(model.n_features)
    rng = random.Random(int(seed) * 100003 + int(epoch))
    segs = make_timemixer_segments(model, split_t, rng)
    rng.shuffle(segs)
    loss_sum, kl_sum = 0.0, 0.0
    n_rows, n_steps = 0, 0
    last_gn = float("nan")
    t_epoch = time.time()
    for b0 in range(0, len(segs), int(batch_size)):
        if max_chunks is not None and n_steps >= int(max_chunks):
            break
        batch = segs[b0:b0 + int(batch_size)]
        B = len(batch)
        xb = torch.zeros(B, S, C, dtype=torch.float32)
        yb = torch.zeros(B, S, 16, dtype=torch.float32)
        mb = torch.zeros(B, S, dtype=torch.float32)
        for i, (c, st, vl) in enumerate(batch):
            xb[i, :vl] = split_t[c]["X"][st:st + vl]
            yb[i, :vl] = split_t[c]["Y"][st:st + vl]
            mb[i, :vl] = 1.0
        logp = model(xb.to(device))                                # [B,S,16] log-probs
        yb_d = yb.to(device)
        kl_rows = F.kl_div(logp.reshape(-1, 16), yb_d.reshape(-1, 16), reduction="none").sum(-1).reshape(B, S)
        mb_d = mb.to(device)
        loss = (kl_rows * mb_d).sum() / mb_d.sum().clamp_min(1.0)
        lv = float(loss.detach().item())
        if not math.isfinite(lv):
            raise TrainingDiverged(f"non-finite loss ({lv}) epoch {epoch+1} batch {n_steps}")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if grad_clip:
            last_gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), float(grad_clip)))
        opt.step()
        nv = float(mb.sum().item())
        loss_sum += lv * nv
        kl_sum += lv * nv
        n_rows += int(nv)
        n_steps += 1
    sec = time.time() - t_epoch
    return {"train_loss": loss_sum / max(1, n_rows), "train_kl": kl_sum / max(1, n_rows),
            "steps": n_steps, "rows": n_rows, "epoch_sec": sec,
            "ms_per_step": 1000.0 * sec / max(1, n_steps), "last_grad_norm": last_gn, **_mem(device)}


def train_epoch_moderntcn(model, split_t: Dict[int, Dict[str, torch.Tensor]], opt, device: torch.device,
                         grad_clip: float, seed: int, epoch: int,
                         max_chunks: Optional[int] = None) -> Dict[str, Any]:
    """One pass over the training chromosomes: ONE full-chromosome forward/step per chromosome.

    ModernTCN is fully convolutional, so the whole chromosome (batch 1, no padding, no
    tiling) is processed in a single forward/backward; chromosomes are visited in random
    order each epoch.  No state is carried across chromosomes.
    """
    model.train()
    rng = random.Random(int(seed) * 100003 + int(epoch))
    chroms = list(split_t.keys())
    rng.shuffle(chroms)
    loss_sum, n_rows, n_steps = 0.0, 0, 0
    last_gn = float("nan")
    t_epoch = time.time()
    for chrom in chroms:
        if max_chunks is not None and n_steps >= int(max_chunks):
            break
        X = split_t[chrom]["X"]
        Y = split_t[chrom]["Y"]
        logp = model(X.unsqueeze(0).to(device))                    # [1, L, 16]
        loss = F.kl_div(logp.reshape(-1, 16), Y.unsqueeze(0).to(device).reshape(-1, 16), reduction="batchmean")
        lv = float(loss.detach().item())
        if not math.isfinite(lv):
            raise TrainingDiverged(f"non-finite loss ({lv}) epoch {epoch+1} chrom {chrom}")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if grad_clip:
            last_gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), float(grad_clip)))
        opt.step()
        t = int(X.shape[0])
        loss_sum += lv * t
        n_rows += t
        n_steps += 1
    sec = time.time() - t_epoch
    return {"train_loss": loss_sum / max(1, n_rows), "train_kl": loss_sum / max(1, n_rows),
            "steps": n_steps, "rows": n_rows, "epoch_sec": sec,
            "ms_per_step": 1000.0 * sec / max(1, n_steps), "last_grad_norm": last_gn, **_mem(device)}


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--arch", type=str, required=True, choices=list(ARCHS))
    p.add_argument("--arch_config", type=str, default="{}", help="JSON dict of backbone hyperparameters")
    p.add_argument("--cell", type=str, default="H1")
    p.add_argument("--data_csv", type=str, default=None)
    p.add_argument("--n_features", type=int, default=9, choices=[9, 10])
    p.add_argument("--hic_col", type=str, default=DEFAULT_HIC_COL, choices=list(HIC_COL_CHOICES))
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--patience", type=int, default=30)
    p.add_argument("--min_delta", type=float, default=1e-5)
    p.add_argument("--batch_size", type=int, default=8, help="segment archs: segments per batch (ignored by moderntcn/xlstm)")
    p.add_argument("--ema_decay", type=float, default=0.0,
                   help="if > 0: track an EMA weight shadow with this decay (e.g. 0.9999) as a second arm")
    p.add_argument("--ema_warmup_epochs", type=float, default=1.0,
                   help="EMA shadow copies the weights during the first N epochs")
    p.add_argument("--train_chroms", nargs="+", type=int, default=list(DEFAULT_TRAIN_CHROMS))
    p.add_argument("--val_chroms", nargs="+", type=int, default=list(DEFAULT_VAL_CHROMS))
    p.add_argument("--test_chroms", nargs="+", type=int, default=list(DEFAULT_TEST_CHROMS))
    p.add_argument("--val_only", action="store_true", help="never build / touch the test split")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "mps", "cuda"])
    p.add_argument("--cpu_threads", type=int, default=1,
                   help="torch.set_num_threads when running on CPU (default 1 for process concurrency)")
    p.add_argument("--log_every", type=int, default=0)
    p.add_argument("--max_chunks_per_epoch", type=int, default=None, help="smoke only")
    p.add_argument("--run_id", type=str, default=None)
    p.add_argument("--runs_root", type=str, default=None)
    p.add_argument("--exp_root", type=str, default=str(EXP_ROOT_DEFAULT))
    p.add_argument("--no_record", action="store_true")
    p.add_argument("--objective", type=str, default=None)
    p.add_argument("--notes", type=str, default="")
    p.add_argument("--tags", nargs="*", default=[])
    return p.parse_args(argv)


def arch_config_from_args(a: argparse.Namespace) -> Dict[str, Any]:
    cfg = json.loads(a.arch_config) if a.arch_config.strip() else {}
    if not isinstance(cfg, dict):
        raise ValueError("--arch_config must be a JSON object")
    return cfg


def resolve_config(a: argparse.Namespace) -> Dict[str, Any]:
    nf = int(a.n_features)
    seed = int(a.seed)
    arch_cfg = arch_config_from_args(a)
    tag = arch_tag(a.arch, arch_cfg)
    run_id = a.run_id or f"az_{a.arch}_{tag}_{nf}f_s{seed}"
    if a.arch in ("moderntcn", "tsmixer", "dlinear"):
        default_hpo_dir = OPT5_HPO_DIR
    else:
        default_hpo_dir = OPT34_HPO_DIR
    runs_root = a.runs_root or (default_hpo_dir if a.val_only else str(ARCHZOO_RUNS_DIR))
    run_dir = os.path.join(runs_root, run_id)
    exp_dir = os.path.join(a.exp_root, run_id)
    return {
        "run_id": run_id, "arch": a.arch, "cell": a.cell,
        "data_csv": os.path.abspath(a.data_csv or default_data_csv(a.cell)),
        "n_features": nf, "hic_col": (a.hic_col if nf == 10 else None),
        "selected_cols": feature_cols(nf, a.hic_col),
        "train_chroms": [int(c) for c in a.train_chroms], "val_chroms": [int(c) for c in a.val_chroms],
        "test_chroms": ([] if a.val_only else [int(c) for c in a.test_chroms]),
        "val_only": bool(a.val_only),
        "arch_config": arch_cfg, "tag": tag,
        "lr": float(a.lr), "weight_decay": float(a.weight_decay), "grad_clip": float(a.grad_clip),
        "lr_schedule": "constant",
        "optimizer": ("AdamW+EMA" if float(a.ema_decay) > 0 else "AdamW"),
        "ema_decay": float(a.ema_decay), "ema_warmup_epochs": float(a.ema_warmup_epochs),
        "batch_size": int(a.batch_size),
        "epochs": int(a.epochs), "patience": int(a.patience), "min_delta": float(a.min_delta),
        "seed": seed, "device": a.device, "cpu_threads": int(a.cpu_threads),
        "log_every": int(a.log_every), "max_chunks_per_epoch": a.max_chunks_per_epoch,
        "run_dir": run_dir, "exp_dir": exp_dir, "runs_root": runs_root, "exp_root": a.exp_root,
        "write_record": (not a.no_record and not a.val_only),
        "objective": a.objective, "notes": a.notes, "tags": list(a.tags or []),
        "protocol": ("honest Soffritto protocol: train chroms excl. val/test; scalers fit on train only; "
                     "select/early-stop on val chr6 full-chromosome KL; test chr9 built+evaluated once at "
                     "the end (final mode only) with the best-val checkpoint"),
    }


def main(argv=None) -> int:
    a = parse_args(argv)
    cfg = resolve_config(a)
    run_dir, exp_dir = cfg["run_dir"], cfg["exp_dir"]
    os.makedirs(run_dir, exist_ok=True)
    log = Logger(os.path.join(run_dir, "train.log"), prefix=f"[{cfg['run_id']}]")
    command = format_command()
    t_start = time.time()
    device = select_device(cfg["device"])
    if device.type == "cpu":
        try:
            torch.set_num_threads(int(cfg["cpu_threads"]))
        except Exception as e:  # noqa: BLE001
            log(f"set_num_threads failed: {e!r}")
    try:
        set_seed(cfg["seed"])
        log(f"=== START {cfg['run_id']} arch={cfg['arch']} nf={cfg['n_features']} seed={cfg['seed']} "
            f"val_only={cfg['val_only']} device={device} threads={torch.get_num_threads()} "
            f"arch_config={json.dumps(cfg['arch_config'])} lr={cfg['lr']} wd={cfg['weight_decay']} ===")
        write_json(os.path.join(run_dir, "config.json"), jsonable(cfg))
        arrays, data_meta = build_full_chrom_arrays(
            cfg["data_csv"], n_features=cfg["n_features"],
            hic_col=(cfg.get("hic_col") or DEFAULT_HIC_COL),
            train_chroms=cfg["train_chroms"], val_chroms=cfg["val_chroms"],
            test_chroms=(cfg["test_chroms"] if len(cfg["test_chroms"]) else []),
            teacher_scaling="standard")
        if cfg["val_only"]:
            assert arrays["test"] == {}, "val_only must not build the test split"
        log("data rows: " + json.dumps({sp: {str(c): int(v["X"].shape[0]) for c, v in d.items()}
                                        for sp, d in arrays.items()}))
        train_t = torch_split(arrays["train"])
        model = build_model(cfg["arch"], cfg["n_features"], cfg["arch_config"]).to(device)
        params = count_params(model)
        named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
        if cfg["arch"] == "xlstm":
            steps_est = sum(max(1, int(v["X"].shape[0]) // int(model.chunk_len)) for v in arrays["train"].values())
        elif cfg["arch"] in FULLCHROM_ARCHS:
            steps_est = len(arrays["train"])
        else:
            steps_est = sum(max(1, int(round(v["X"].shape[0] / float(model.seg_len)))) for v in arrays["train"].values())
            steps_est = int(math.ceil(steps_est / max(1, cfg["batch_size"])))
        eval_ema = None
        if cfg["ema_decay"] > 0:
            warmup_steps = int(round(cfg["ema_warmup_epochs"] * steps_est))
            opt = EMAAdamW(named, [cfg["ema_decay"]], warmup_steps=warmup_steps, lr=cfg["lr"],
                           weight_decay=cfg["weight_decay"])
            eval_ema = build_model(cfg["arch"], cfg["n_features"], cfg["arch_config"]).to(device)
            eval_ema.eval()
        else:
            opt = torch.optim.AdamW([p for _, p in named], lr=cfg["lr"], weight_decay=cfg["weight_decay"])
        log(f"model: {type(model).__name__} params={params['params_total']} arch_config="
            f"{json.dumps(cfg['arch_config'])} steps/epoch~{steps_est} batch_size={cfg['batch_size']} "
            f"ema_decay={cfg['ema_decay']}")

        tcfg = {"grad_clip": cfg["grad_clip"], "seed": cfg["seed"], "batch_size": cfg["batch_size"],
                "max_chunks": cfg["max_chunks_per_epoch"]}
        val_chrom = int(cfg["val_chroms"][0])
        val_arrays = {val_chrom: arrays["val"][val_chrom]}
        history: List[Dict[str, Any]] = []
        best_val = float("inf")
        best_epoch = -1
        best_state: Optional[Dict[str, torch.Tensor]] = None
        best_ema_val = float("inf")
        best_ema_epoch = -1
        best_ema_state: Optional[Dict[str, torch.Tensor]] = None
        bad_epochs = 0
        epochs_run = 0
        for epoch in range(cfg["epochs"]):
            if cfg["arch"] == "xlstm":
                tr = train_epoch_xlstm(model, train_t, opt, device, tcfg["grad_clip"], cfg["seed"], epoch,
                                       tcfg["max_chunks"])
            elif cfg["arch"] in FULLCHROM_ARCHS:
                tr = train_epoch_moderntcn(model, train_t, opt, device, tcfg["grad_clip"], cfg["seed"], epoch,
                                           tcfg["max_chunks"])
            else:
                tr = train_epoch_timemixer(model, train_t, opt, device, cfg["batch_size"], tcfg["grad_clip"],
                                           cfg["seed"], epoch, tcfg["max_chunks"])
            ev = evaluate_split(cfg["arch"], model, val_arrays, device, compute_metrics=False)
            vkl = float(ev["kl"])
            if not math.isfinite(vkl):
                raise TrainingDiverged(f"non-finite val KL at epoch {epoch+1}")
            epochs_run = epoch + 1
            if vkl < best_val - cfg["min_delta"]:
                best_val, best_epoch, bad_epochs = vkl, epochs_run, 0
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            else:
                bad_epochs += 1
            rec: Dict[str, Any] = {"epoch": epochs_run, "train_kl": tr["train_kl"], "train_loss": tr["train_loss"],
                                   "val_kl": vkl, "best_val_kl": best_val, "best_epoch": best_epoch,
                                   "epoch_sec": tr["epoch_sec"], "ms_per_step": tr["ms_per_step"],
                                   "steps": tr["steps"], "rows": tr["rows"],
                                   "grad_norm": tr["last_grad_norm"], **_mem(device)}
            if cfg["ema_decay"] > 0:
                st_ema = opt.shadow_state(cfg["ema_decay"])
                eval_ema.load_state_dict({k: v.to(device) for k, v in st_ema.items()}, strict=True)
                ev_e = evaluate_split(cfg["arch"], eval_ema, val_arrays, device, compute_metrics=False)
                ema_kl = float(ev_e["kl"])
                if not math.isfinite(ema_kl):
                    raise TrainingDiverged(f"non-finite EMA val KL at epoch {epoch+1}")
                rec[f"ema{cfg['ema_decay']}_val_kl"] = ema_kl
                rec["best_ema_val_kl"] = best_ema_val
                rec["best_ema_epoch"] = best_ema_epoch
                if ema_kl < best_ema_val - cfg["min_delta"]:
                    best_ema_val, best_ema_epoch = ema_kl, epochs_run
                    best_ema_state = st_ema
            if device.type == "mps":
                try:
                    rec["mem_mps_driver_peak_mb"] = round(torch.mps.driver_allocated_memory() / 1024 ** 2, 1)
                except Exception:
                    pass
            history.append(rec)
            if cfg["log_every"] and (epochs_run % int(cfg["log_every"]) == 0 or epochs_run == 1):
                log(f"epoch {epochs_run}/{cfg['epochs']} loss={tr['train_loss']:.5f} train_kl={tr['train_kl']:.5f} "
                    f"val_kl={vkl:.5f} best={best_val:.5f}@{best_epoch} ep_sec={tr['epoch_sec']:.2f} "
                    f"rss={rec.get('mem_rss_mb')}MB"
                    + (f" ema{cfg['ema_decay']}_val_kl={rec.get('ema' + str(cfg['ema_decay']) + '_val_kl', float('nan')):.5f}"
                       f" best_ema={best_ema_val:.5f}@{best_ema_epoch}" if cfg["ema_decay"] > 0 else ""))
            if bad_epochs >= cfg["patience"]:
                log(f"early stop at epoch {epochs_run} (val no improvement for {cfg['patience']} epochs)")
                break
        if best_state is None:
            raise TrainingDiverged("no finite val KL reached")
        tr_med = sorted(h["epoch_sec"] for h in history)[len(history) // 2]

        # ---- persist best checkpoints per arm + reload-verified eval ----
        best_path = os.path.join(run_dir, "best_model.pt")
        arms_best = [("raw", best_val, best_epoch, best_state, best_path)]
        if cfg["ema_decay"] > 0 and best_ema_state is not None:
            ema_name = f"ema{cfg['ema_decay']}"
            arms_best.append((ema_name, best_ema_val, best_ema_epoch, best_ema_state,
                              os.path.join(run_dir, f"ema_{cfg['ema_decay']}_best_model.pt")))
        primary_arm = f"ema{cfg['ema_decay']}" if cfg["ema_decay"] > 0 else "raw"
        eval_model = build_model(cfg["arch"], cfg["n_features"], cfg["arch_config"]).to(device)
        final: Dict[str, Any] = {"best_epoch": best_epoch, "epochs_run": epochs_run, "epochs_cap": cfg["epochs"],
                                 "cap_binding": bool(epochs_run >= cfg["epochs"]), "arms": {},
                                 "primary_arm": primary_arm}
        preds: Dict[str, Any] = {}
        arm: Dict[str, Any] = {}
        for arm_name, bval, bepoch, bstate, ckpt_path in arms_best:
            eval_model.load_state_dict({k: v.to(device) for k, v in bstate.items()}, strict=True)
            save_checkpoint(ckpt_path, eval_model, jsonable(cfg), {"arm": arm_name, "epoch": bepoch, "val_kl": bval})
            payload = load_model_state(ckpt_path)
            state = payload["model_state_dict"]
            eval_model.load_state_dict({k: v.to(device) for k, v in state.items()}, strict=True)
            eval_model.eval()
            ve = evaluate_split(cfg["arch"], eval_model, arrays["val"], device, compute_metrics=True)
            rd = abs(float(ve["metrics"]["KL_batchmean_rows"]) - float(bval))
            a: Dict[str, Any] = {"best_val_kl": bval, "best_epoch": bepoch, "val": ve["metrics"],
                                 "val_per_chrom": ve["per_chrom"], "val_reload_check_abs_delta": rd}
            log(f"VAL [{arm_name}] @ep{bepoch}: KL={ve['metrics']['KL']:.5f} Sp={ve['metrics']['SpearmanR']:.4f} "
                f"(reload delta {rd:.2e})")
            arm_preds: Dict[str, Any] = {"val_logp": ve["logp"], "val_y": ve["y"].astype(np.float32),
                                         "val_row_indices": ve["row_idx"]}
            if not cfg["val_only"] and arrays.get("test"):
                te = evaluate_split(cfg["arch"], eval_model, arrays["test"], device, compute_metrics=True)
                a["test"] = te["metrics"]
                a["test_per_chrom"] = te["per_chrom"]
                arm_preds.update({"test_logp": te["logp"], "test_y": te["y"].astype(np.float32),
                                  "test_row_indices": te["row_idx"]})
                log(f"TEST (once) [{arm_name}] @ep{bepoch}: KL={te['metrics']['KL']:.5f} "
                    f"Sp={te['metrics']['SpearmanR']:.4f}")
            final["arms"][arm_name] = a
            if arm_name == primary_arm:
                arm = a
                preds = arm_preds
        np.savez_compressed(os.path.join(run_dir, "test_predictions.npz"),
                            **{k: v for k, v in preds.items() if k.startswith(("val_", "test_"))})
        duration = time.time() - t_start
        peak_rss = max((h.get("mem_peak_rss_mb") or 0) for h in history)
        peak_mps = max((h.get("mem_mps_driver_peak_mb") or h.get("mem_mps_driver_mb") or 0) for h in history)
        hardware = {"device": str(device), "cpu_threads": (torch.get_num_threads() if device.type == "cpu" else None),
                    "gpu_count": 1 if device.type != "cpu" else 0,
                    "peak_memory": f"peak RSS {peak_rss:.0f} MB; peak mps_driver_allocated {peak_mps:.0f} MB",
                    "system_memory": system_memory_info(), "epoch_sec_median": tr_med,
                    "steps_per_epoch": (history[0]["steps"] if history else None),
                    "process_concurrency_note": "one model per process; see OPT3/OPT4 reports for measured concurrency"}
        model_info = {"name": f"{type(model).__name__}(enc_in={cfg['n_features']})", **params,
                      "arch": cfg["arch"], "arch_hparams": cfg["arch_config"],
                      "averaging": ({"ema_decay": cfg["ema_decay"], "ema_warmup_epochs": cfg["ema_warmup_epochs"]}
                                    if cfg["ema_decay"] > 0 else None)}
        metrics_json = {"final": final, "history": history, "duration_seconds": duration,
                        "hardware": hardware, "model": model_info, "run_id": cfg["run_id"], "arch": cfg["arch"],
                        "n_features": cfg["n_features"], "hic_col": cfg["hic_col"], "seed": cfg["seed"],
                        "cell": cfg["cell"], "data_csv": cfg["data_csv"], "csv_sha256": data_meta["csv_sha256"],
                        "tag": cfg["tag"], "arch_config": cfg["arch_config"], "trainer": cfg, "primary_arm": "raw",
                        "val_only": cfg["val_only"], "lr": cfg["lr"], "weight_decay": cfg["weight_decay"]}
        write_json(os.path.join(run_dir, "metrics.json"), metrics_json)
        env = environment_info(device)
        env["created_at"] = now_iso()
        env["system_memory"] = system_memory_info()
        git = git_info()
        meta = {"run_id": cfg["run_id"], "created_at": env["created_at"], "git": git, "environment": env,
                "command": command, "config": jsonable(cfg),
                "data": {"csv": cfg["data_csv"], "csv_sha256": data_meta["csv_sha256"], "rows": data_meta["csv_rows"],
                         "selected_cols": cfg["selected_cols"], "train_chroms": cfg["train_chroms"],
                         "val_chroms": cfg["val_chroms"], "test_chroms": cfg["test_chroms"]},
                "status": "completed", "duration_seconds": duration}
        write_json(os.path.join(run_dir, "run_meta.json"), jsonable(meta))

        concl = (f"{cfg['arch']}[{cfg['tag']}] {cfg['n_features']}f seed {cfg['seed']}: "
                 f"{primary_arm} best val {arm.get('best_val_kl', float('nan')):.5f}"
                 f"@ep{arm.get('best_epoch', -1)} (run {epochs_run}/{cfg['epochs']} epochs, cap_binding={final['cap_binding']})")
        if "test" in arm:
            concl += f"; test {arm['test']['KL']:.5f}@{arm.get('best_epoch', -1)}"
        if cfg["ema_decay"] > 0 and "raw" in final["arms"]:
            ra = final["arms"]["raw"]
            concl += (f"; raw best val {ra['best_val_kl']:.5f}@ep{ra['best_epoch']}"
                      + (f" test {ra['test']['KL']:.5f}" if "test" in ra else ""))
        if cfg["write_record"]:
            write_experiment_record(
                exp_dir, run_dir, run_id=cfg["run_id"], created_at=env["created_at"],
                objective=cfg.get("objective") or f"{cfg['arch']} full-chromosome sequence labeling",
                status="completed", model_info=model_info,
                dataset={"name": os.path.basename(cfg["data_csv"]), "version_or_hash": data_meta["csv_sha256"],
                         "split": f"train={cfg['train_chroms']} val={cfg['val_chroms']} test={cfg['test_chroms']}",
                         "rows": data_meta["csv_rows"], "n_features": cfg["n_features"], "hic_col": cfg["hic_col"],
                         "selected_cols": cfg["selected_cols"]},
                seed=cfg["seed"],
                code={"git_commit": git.get("git_commit"), "branch": git.get("branch"), "dirty": git.get("dirty"),
                      "entrypoint": "transofritto/archzoo_hic/train_fullchrom_seq.py"},
                environment=env,
                hyperparameters={k: cfg[k] for k in ("arch", "arch_config", "lr", "weight_decay", "grad_clip",
                                                     "lr_schedule", "optimizer", "batch_size", "epochs", "patience",
                                                     "min_delta", "tag", "n_features", "hic_col", "ema_decay",
                                                     "ema_warmup_epochs")},
                metrics={"best_val_kl": best_val, "best_epoch": best_epoch, "final": final},
                eval_protocol=cfg["protocol"],
                artifacts={"run_dir": run_dir, "best_model": best_path, "metrics_json": os.path.join(run_dir, "metrics.json"),
                           "predictions": os.path.join(run_dir, "test_predictions.npz"),
                           "train_log": os.path.join(run_dir, "train.log")},
                hardware=hardware, duration_seconds=duration, tags=(cfg["tags"] or [cfg["arch"]]) + [f"{cfg['n_features']}f"],
                conclusion=concl, notes=cfg["notes"], history=history, command=command)
        log(f"=== DONE {cfg['run_id']} duration={duration:.1f}s {concl} ===")
        return 0
    except Exception as e:  # noqa: BLE001
        log(f"!!! FAILED {cfg['run_id']}: {type(e).__name__}: {e}")
        try:
            write_json(os.path.join(run_dir, "failure.json"),
                       {"run_id": cfg["run_id"], "error": f"{type(e).__name__}: {e}", "config": jsonable(cfg)})
        except Exception:
            pass
        raise


if __name__ == "__main__":
    sys.exit(main())
