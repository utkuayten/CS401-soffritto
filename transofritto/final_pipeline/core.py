"""Training / evaluation primitives for the three families (protocol-agnostic, key-generic).

All loops are key-generic versions of the original archzoo_hic / multiarch_hic loops:

* Soffritto — one chromosome at a time, chunks of ``chunk_len`` bins, hidden state carried
  across chunks of a chromosome (detached) and reset at every chromosome; one AdamW step per
  chunk (== ``multiarch_hic.run_common.train_one_epoch_soffritto`` for int-keyed arrays).
* TimeMixer — random crops of ``seg_len`` bins per chromosome, shuffled into batches of
  ``batch_size`` segments; masked batchmean KL (== ``train_fullchrom_seq.train_epoch_timemixer``).
* Stack — segments of ``seg_len`` bins with halo ``k``; batch = ``seg_batch`` segments;
  loss = KL(batchmean) + lam * mean_rows sum_c delta^2 (== ``archzoo_hic.stack_train.fit_stack``).

Canonical iteration order of a split is its dict insertion order (``data.build_protocol_data``
inserts keys sorted by (cell index, chrom), which equals the old ascending-chrom order for a
single cell => single-cell runs reproduce the old trajectories bit-identically).
"""

from __future__ import annotations

import math
import random
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from transofritto.archzoo_hic.stack_data import evaluate_stack_chrom, kl_batchmean_np
from transofritto.archzoo_hic.stack_model import kl_rows
from transofritto.archzoo_hic.train_fullchrom_seq import predict_chrom_timemixer
from transofritto.hic_hybrid.exp import compute_metrics_from_logp, mem_stats
from transofritto.multiarch_hic.metrics import kl_loss
from transofritto.multiarch_hic.run_common import TrainingDiverged

from .data import key_order
from .models import N_CLASSES


# ---------------------------------------------------------------------------
# input preparation
# ---------------------------------------------------------------------------
def prepare_tensors(splits: Dict[str, Dict[str, Any]], keys: Sequence[str] = ("train", "val", "test")
                    ) -> Dict[str, Dict[str, Dict[str, torch.Tensor]]]:
    """soffritto / timemixer: {split: {key: {"X": tensor[L,nf], "Y": tensor[L,16]}}}."""
    out: Dict[str, Dict[str, Dict[str, torch.Tensor]]] = {}
    for sp in keys:
        out[sp] = {}
        for k, e in splits.get(sp, {}).items():
            out[sp][k] = {"X": torch.from_numpy(np.ascontiguousarray(e["X"], dtype=np.float32)),
                          "Y": torch.from_numpy(np.ascontiguousarray(e["Y"], dtype=np.float32))}
    return out


def prepare_stack_inputs(splits: Dict[str, Dict[str, Any]], teacher_logp: Dict[str, Dict[str, np.ndarray]],
                         n_features: int, keys: Sequence[str] = ("train", "val", "test")
                         ) -> Dict[str, Dict[str, Dict[str, np.ndarray]]]:
    """stack: inp = concat([teacher_logp (16), X (nf)]) float32; Y float32."""
    nf = int(n_features)
    out: Dict[str, Dict[str, Dict[str, np.ndarray]]] = {}
    for sp in keys:
        out[sp] = {}
        for k, e in splits.get(sp, {}).items():
            lp = teacher_logp[sp][k]
            if lp.shape[1] != N_CLASSES or lp.shape[0] != e["X"].shape[0]:
                raise ValueError(f"teacher logp shape mismatch for {sp}:{k}: {lp.shape} vs X {e['X'].shape}")
            inp = np.ascontiguousarray(np.concatenate([lp, e["X"].astype(np.float32)], axis=-1),
                                       dtype=np.float32)
            if inp.shape[1] != N_CLASSES + nf:
                raise ValueError(f"stack input dim {inp.shape[1]} != {N_CLASSES + nf}")
            out[sp][k] = {"inp": inp, "Y": np.ascontiguousarray(e["Y"], dtype=np.float32)}
    return out


# ---------------------------------------------------------------------------
# Soffritto epoch (chunked full-chromosome BPTT)
# ---------------------------------------------------------------------------
def train_epoch_soffritto(model, train_t: Dict[str, Dict[str, torch.Tensor]], optimizer,
                          device: torch.device, chunk_len: int, grad_clip: float, seed: int,
                          epoch: int, max_chunks: Optional[int] = None) -> Dict[str, Any]:
    model.train()
    max_chunks = None if max_chunks is None else int(max_chunks)
    rng = random.Random(int(seed) * 100003 + int(epoch))
    chroms = list(train_t.keys())
    rng.shuffle(chroms)
    loss_sum, n_rows, n_steps = 0.0, 0, 0
    grad_norm = float("nan")
    t_epoch = time.time()
    for key in chroms:
        if max_chunks is not None and n_steps >= max_chunks:
            break
        X = train_t[key]["X"]
        Y = train_t[key]["Y"]
        L = int(X.shape[0])
        hx = model.init_hidden(1, device=device)
        for s in range(0, L, int(chunk_len)):
            if max_chunks is not None and n_steps >= max_chunks:
                break
            e = min(L, s + int(chunk_len))
            if e - s < 2:
                continue
            xb = X[s:e].unsqueeze(0).to(device)
            yb = Y[s:e].unsqueeze(0).to(device)
            logp, hx = model.forward_with_state(xb, hx)
            loss = kl_loss(logp, yb)
            lv = float(loss.detach().item())
            if not math.isfinite(lv):
                raise TrainingDiverged(f"non-finite Soffritto loss ({lv}) epoch {epoch + 1} key {key} chunk {s}")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if grad_clip not in (None, 0, 0.0):
                grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), float(grad_clip)))
            optimizer.step()
            hx = (hx[0].detach(), hx[1].detach())
            t = e - s
            loss_sum += lv * t
            n_rows += t
            n_steps += 1
    sec = time.time() - t_epoch
    return {"train_kl": float(loss_sum / n_rows) if n_rows else float("nan"), "steps": n_steps,
            "rows": n_rows, "epoch_sec": sec, "ms_per_step": 1000.0 * sec / max(1, n_steps),
            "last_grad_norm": grad_norm}


# ---------------------------------------------------------------------------
# TimeMixer epoch (random crops, batched segments)
# ---------------------------------------------------------------------------
def make_timemixer_segments(train_t: Dict[str, Dict[str, torch.Tensor]], seg_len: int,
                            rng: random.Random) -> List[Tuple[str, int, int]]:
    S = int(seg_len)
    segs: List[Tuple[str, int, int]] = []
    for key in sorted(train_t.keys(), key=key_order):
        L = int(train_t[key]["X"].shape[0])
        n_crop = max(1, int(round(L / float(S))))
        for _ in range(n_crop):
            if L > S:
                segs.append((key, int(rng.randint(0, L - S)), S))
            else:
                segs.append((key, 0, L))
    return segs


def train_epoch_timemixer(model, train_t: Dict[str, Dict[str, torch.Tensor]], optimizer,
                          device: torch.device, batch_size: int, grad_clip: float, seed: int,
                          epoch: int, max_chunks: Optional[int] = None) -> Dict[str, Any]:
    model.train()
    S = int(model.seg_len)
    C = int(model.n_features)
    max_chunks = None if max_chunks is None else int(max_chunks)
    rng = random.Random(int(seed) * 100003 + int(epoch))
    segs = make_timemixer_segments(train_t, S, rng)
    rng.shuffle(segs)
    loss_sum, n_rows, n_steps = 0.0, 0, 0
    grad_norm = float("nan")
    t_epoch = time.time()
    for b0 in range(0, len(segs), int(batch_size)):
        if max_chunks is not None and n_steps >= max_chunks:
            break
        batch = segs[b0:b0 + int(batch_size)]
        B = len(batch)
        xb = torch.zeros(B, S, C, dtype=torch.float32)
        yb = torch.zeros(B, S, N_CLASSES, dtype=torch.float32)
        mb = torch.zeros(B, S, dtype=torch.float32)
        for i, (k, st, vl) in enumerate(batch):
            xb[i, :vl] = train_t[k]["X"][st:st + vl]
            yb[i, :vl] = train_t[k]["Y"][st:st + vl]
            mb[i, :vl] = 1.0
        logp = model(xb.to(device))
        yb_d = yb.to(device)
        kl_rows_t = F.kl_div(logp.reshape(-1, N_CLASSES), yb_d.reshape(-1, N_CLASSES),
                             reduction="none").sum(-1).reshape(B, S)
        mb_d = mb.to(device)
        loss = (kl_rows_t * mb_d).sum() / mb_d.sum().clamp_min(1.0)
        lv = float(loss.detach().item())
        if not math.isfinite(lv):
            raise TrainingDiverged(f"non-finite TimeMixer loss ({lv}) epoch {epoch + 1} batch {n_steps}")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if grad_clip not in (None, 0, 0.0):
            grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), float(grad_clip)))
        optimizer.step()
        nv = float(mb.sum().item())
        loss_sum += lv * nv
        n_rows += int(nv)
        n_steps += 1
    sec = time.time() - t_epoch
    return {"train_kl": float(loss_sum / max(1, n_rows)), "steps": n_steps, "rows": n_rows,
            "epoch_sec": sec, "ms_per_step": 1000.0 * sec / max(1, n_steps), "last_grad_norm": grad_norm}


# ---------------------------------------------------------------------------
# Stack: keyed segment index + epoch
# ---------------------------------------------------------------------------
class StackSegments:
    """All (key, start, t_valid) segments of a set of chromosomes (halo k, output length T)."""

    def __init__(self, inp: Dict[str, np.ndarray], y: Dict[str, np.ndarray], T: int, k: int):
        self.T = int(T)
        self.k = int(k)
        self.keys = list(inp.keys())
        self.in_c = int(inp[self.keys[0]].shape[1])
        self.padded = {key: np.ascontiguousarray(np.pad(inp[key], ((self.k, self.k), (0, 0))))
                       for key in self.keys}
        self.y = {key: np.ascontiguousarray(y[key], dtype=np.float32) for key in self.keys}
        self.lengths = {key: int(inp[key].shape[0]) for key in self.keys}
        self.items: List[Tuple[str, int, int]] = []
        for key in self.keys:
            L = self.lengths[key]
            for s in range(0, L, self.T):
                self.items.append((key, s, min(self.T, L - s)))

    def __len__(self) -> int:
        return len(self.items)

    def batch(self, idx: Sequence[int], device: torch.device):
        B = len(idx)
        T, k = self.T, self.k
        C = self.in_c
        x = np.zeros((B, T + 2 * k, C), dtype=np.float32)
        y = np.zeros((B, T, N_CLASSES), dtype=np.float32)
        t = np.zeros((B, T, N_CLASSES), dtype=np.float32)
        mask = np.zeros((B, T), dtype=np.float32)
        for b, i in enumerate(idx):
            key, s, tv = self.items[i]
            p = self.padded[key]
            chunk = p[s:s + T + 2 * k]
            x[b, :chunk.shape[0]] = chunk
            y[b, :tv] = self.y[key][s:s + tv]
            if C >= N_CLASSES:
                t[b, :tv] = p[s + k:s + k + tv, :N_CLASSES]
            mask[b, :tv] = 1.0
        return (torch.from_numpy(x).to(device), torch.from_numpy(y).to(device),
                torch.from_numpy(t).to(device), torch.from_numpy(mask).to(device))


def train_epoch_stack(model, seg: StackSegments, optimizer, device: torch.device, seg_len: int,
                      seg_batch: int, lam: float, grad_clip: float, rng: np.random.Generator,
                      epoch: int, max_chunks: Optional[int] = None) -> Dict[str, Any]:
    model.train()
    t_ep = time.time()
    order = rng.permutation(len(seg))
    kl_sum = reg_sum = 0.0
    nrows = nsteps = 0
    t_ep_loss = time.time()
    for b0 in range(0, len(order), int(seg_batch)):
        if max_chunks is not None and nsteps >= int(max_chunks):
            break
        idx = order[b0:b0 + int(seg_batch)]
        x, y, t, mask = seg.batch(idx, device)
        delta = model(x)
        logp = F.log_softmax(t + delta, dim=-1)
        per_row = kl_rows(logp, y) * mask
        n_valid = mask.sum().clamp(min=1.0)
        kl = per_row.sum() / n_valid
        if lam > 0:
            reg = ((delta ** 2).sum(dim=-1) * mask).sum() / n_valid
        else:
            reg = torch.zeros((), device=device)
        loss = kl + float(lam) * reg
        lv = float(loss.detach().item())
        if not math.isfinite(lv):
            raise TrainingDiverged(f"non-finite stack loss ({lv}) epoch {epoch + 1} step {nsteps}")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if grad_clip not in (None, 0, 0.0):
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(grad_clip))
        optimizer.step()
        kl_sum += float(kl.detach().item()) * float(n_valid.item())
        reg_sum += float(reg.detach().item()) * float(n_valid.item())
        nrows += int(n_valid.item())
        nsteps += 1
    epoch_sec = time.time() - t_ep
    return {"train_kl": kl_sum / max(1, nrows), "train_reg": reg_sum / max(1, nrows),
            "steps": nsteps, "rows": nrows, "epoch_sec": epoch_sec,
            "ms_per_step": 1000.0 * epoch_sec / max(1, nsteps)}


# ---------------------------------------------------------------------------
# Evaluation / prediction
# ---------------------------------------------------------------------------
@torch.no_grad()
def predict_key(family: str, model, entry: Dict[str, Any], device: torch.device,
                eval_len: int = 1024, batch_tiles: int = 16) -> np.ndarray:
    """Log-probs [L, 16] float32 (CPU) for one chromosome/key."""
    if family == "soffritto":
        model.eval()
        X = entry["X"]
        return model(X.unsqueeze(0).to(device))[0].float().cpu().numpy()
    if family == "timemixer":
        return predict_chrom_timemixer(model, entry["X"], device, batch_tiles=batch_tiles).numpy()
    if family == "stack":
        ev = evaluate_stack_chrom(model, entry["inp"], device, eval_len=int(eval_len))
        return ev["logp"]
    raise ValueError(family)


def evaluate_split(family: str, model, split_in: Dict[str, Dict[str, Any]], device: torch.device,
                   compute_metrics: bool = False, eval_len: int = 1024, batch_tiles: int = 16
                   ) -> Dict[str, Any]:
    """Full-coverage evaluation over every key of a split; KL = row-weighted mean of per-key KL."""
    t0 = time.time()
    was_training = model.training
    model.eval()
    per: Dict[str, Any] = {}
    logps, ys, idxs = [], [], []
    kl_sum, n_rows = 0.0, 0
    for k, e in split_in.items():
        logp = predict_key(family, model, e, device, eval_len=eval_len, batch_tiles=batch_tiles)
        y = e["Y"]
        if family == "stack":
            kl = kl_batchmean_np(logp, y)
        else:
            yf = np.ascontiguousarray(y, dtype=np.float32)
            kl = float(F.kl_div(torch.from_numpy(logp), torch.from_numpy(yf), reduction="batchmean").item())
        if not math.isfinite(kl):
            raise TrainingDiverged(f"non-finite eval KL on {k}")
        kl_sum += kl * len(y)
        n_rows += len(y)
        if compute_metrics:
            m = compute_metrics_from_logp(np.asarray(logp, dtype=np.float32), np.asarray(y, dtype=np.float64))
            m["KL_batchmean_rows"] = kl
            per[k] = {"rows": int(len(y)), "metrics": m}
            logps.append(np.asarray(logp, dtype=np.float32))
            ys.append(np.asarray(y, dtype=np.float64))
            idxs.append(np.asarray(e.get("row_idx", np.zeros(len(y), dtype=np.int64))))
        else:
            per[k] = {"rows": int(len(y)), "kl": kl}
    if was_training:
        model.train()
    kl_mean = float(kl_sum / max(1, n_rows))
    out: Dict[str, Any] = {"kl": kl_mean, "per_key": per, "n_rows": n_rows, "sec": time.time() - t0}
    if compute_metrics and n_rows:
        lp = np.concatenate(logps)
        yy = np.concatenate(ys)
        mm = compute_metrics_from_logp(lp, yy)
        mm["KL_batchmean_rows"] = kl_mean
        out.update({"metrics": mm, "logp": lp, "y": yy, "row_idx": np.concatenate(idxs)})
    return out


def split_key_to_cell_chrom(key: str) -> Tuple[str, int]:
    c, ch = key.rsplit(":", 1)
    return c, int(ch)


def mem_row(device: torch.device) -> Dict[str, Any]:
    ms = mem_stats(device)
    return {"mem_rss_mb": ms.get("rss_mb"), "mem_peak_rss_mb": ms.get("peak_rss_mb"),
            "mem_mps_driver_mb": ms.get("mps_driver_mb")}
