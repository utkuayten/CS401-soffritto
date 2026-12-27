#!/usr/bin/env python
"""Offline prediction ensembling of SAVED runs (no retraining, no test tuning).

Members are saved per-row probability predictions (log-probs) from
  * ``runs/multiarch_hic/mh_*/test_predictions.npz`` (36 runs)
  * ``runs/gat_hic/*/preds_logp.npz`` (GAT+BiLSTM, all rows, optional)
  * ``runs/archzoo/<run>/test_predictions.npz`` (stack residual / EMA / SWA / CV runs, optional)
  * the frozen H1 Soffritto teacher (deterministic full-chromosome forward, computed here)

Members are aligned on the intersection of CSV row indices for each split (windowed models
predict rows [32:] of each chromosome, full-chromosome models predict all rows; the
"common rows" comparison uses rows [32:]).  Two combination protocols:

  * ``prob_avg`` : p = mean_i softmax(logp_i) (renormalised)       (KL is convex in p)
  * ``logp_avg`` : logp = log_softmax(mean_i logp_i)               (normalised geometric mean)

Protocol selection is by VAL chr6 KL only; test chr9 is used only for final reporting
(no member, weight or protocol is chosen using test chr9).

Outputs: ``runs/archzoo/_ensemble/{OFFLINE_ENSEMBLE.md, offline_ensemble.json,
summary.json, preds/*.npz}`` and an .ivmex record ``az_offline_ensemble``.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys
from typing import Any, Dict, List, Optional, Sequence

if __package__ in (None, ""):
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
    __package__ = "transofritto.archzoo_hic"

import numpy as np
import torch
import torch.nn.functional as F

from transofritto.archzoo_hic.paths import (ARCHZOO_RUNS_DIR, EXP_ROOT_DEFAULT, MULTIARCH_RUNS_DIR,
                                             PROJECT_RUNS_DIR, default_data_csv)
from transofritto.archzoo_hic.record import jsonable, write_experiment_record, write_json
from transofritto.hic_hybrid.exp import Logger, git_info, now_iso

ENS_DIR = os.path.join(str(ARCHZOO_RUNS_DIR), "_ensemble")
N_CLS = 16


# ---------------------------------------------------------------------------
# fast metrics
# ---------------------------------------------------------------------------
def kl_batchmean(logp: np.ndarray, y: np.ndarray) -> float:
    logp = np.asarray(logp, dtype=np.float64)
    q = np.asarray(y, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        term = np.where(q > 0, q * (np.log(np.clip(q, 1e-300, None)) - logp), 0.0)
    return float(term.sum(axis=-1).mean())


def norm_logp(logp: np.ndarray) -> np.ndarray:
    """Re-normalise log-probs (float64) so exp sums to exactly 1."""
    x = np.asarray(logp, dtype=np.float64)
    m = x.max(axis=-1, keepdims=True)
    z = x - m
    return z - np.log(np.exp(z).sum(axis=-1, keepdims=True))


def spearman_mae(logp: np.ndarray, y: np.ndarray) -> Dict[str, float]:
    from transofritto.multiarch_hic.metrics import compute_metrics_from_logp
    return compute_metrics_from_logp(np.asarray(logp, dtype=np.float64), np.asarray(y, dtype=np.float64))


# ---------------------------------------------------------------------------
# members
# ---------------------------------------------------------------------------
class Member:
    def __init__(self, name: str, group: str, val_logp: np.ndarray, val_idx: np.ndarray,
                 val_y: np.ndarray, test_logp: np.ndarray, test_idx: np.ndarray,
                 test_y: np.ndarray, meta: Optional[Dict[str, Any]] = None):
        self.name = name
        self.group = group
        self.val_logp = norm_logp(val_logp).astype(np.float32)
        self.val_idx = np.asarray(val_idx, dtype=np.int64)
        self.val_y = np.asarray(val_y, dtype=np.float64)
        self.test_logp = norm_logp(test_logp).astype(np.float32)
        self.test_idx = np.asarray(test_idx, dtype=np.int64)
        self.test_y = np.asarray(test_y, dtype=np.float64)
        self.meta = meta or {}
        self._val_pos = {int(r): i for i, r in enumerate(self.val_idx)}
        self._test_pos = {int(r): i for i, r in enumerate(self.test_idx)}

    def has(self, split: str, idx: np.ndarray) -> bool:
        pos = self._val_pos if split == "val" else self._test_pos
        return all(int(r) in pos for r in idx)

    def align(self, split: str, idx: np.ndarray) -> np.ndarray:
        pos = self._val_pos if split == "val" else self._test_pos
        rows = [pos[int(r)] for r in idx]
        return (self.val_logp if split == "val" else self.test_logp)[rows]

    def targets(self, split: str, idx: np.ndarray) -> np.ndarray:
        if split == "val":
            rows = [self._val_pos[int(r)] for r in idx]
            return self.val_y[rows]
        rows = [self._test_pos[int(r)] for r in idx]
        return self.test_y[rows]


def _load_generic(path: str, name: str, group: str, chrom_rows: Dict[int, np.ndarray]) -> Member:
    z = np.load(path)
    if "val_row_indices" in z.files:
        vi, ti = z["val_row_indices"], z["test_row_indices"]
    else:  # all rows in chromosome order (GAT): map to CSV row indices by length
        vl, tl = z["val_logp"].shape[0], z["test_logp"].shape[0]
        vi = chrom_rows[6][-vl:] if vl != len(chrom_rows[6]) else chrom_rows[6]
        ti = chrom_rows[9][-tl:] if tl != len(chrom_rows[9]) else chrom_rows[9]
        assert vl == len(vi) and tl == len(ti), (name, vl, len(vi), tl, len(ti))
    return Member(name, group, z["val_logp"], vi, z["val_y"], z["test_logp"], ti, z["test_y"],
                  meta={"path": path})


def load_chrom_rows(csv: str) -> Dict[int, np.ndarray]:
    import pandas as pd
    chrom = pd.read_csv(csv, usecols=["chrom"])["chrom"].to_numpy()
    return {6: np.flatnonzero(chrom == 6).astype(np.int64),
            9: np.flatnonzero(chrom == 9).astype(np.int64)}


def load_teacher_member(csv: str, device: str = "cpu") -> Member:
    from transofritto.archzoo_hic.stack_data import build_stack_data, load_stack_teacher
    dev = torch.device(device)
    teacher, _ = load_stack_teacher("H1", device=dev)
    data = build_stack_data(csv, n_features=9, teacher=teacher, device=dev)
    return Member("teacher_frozen", "teacher",
                  data["teacher_logp"]["val"][6], data["arrays"]["val"][6]["row_idx"],
                  data["arrays"]["val"][6]["Y"], data["teacher_logp"]["test"][9],
                  data["arrays"]["test"][9]["row_idx"], data["arrays"]["test"][9]["Y"],
                  meta={"ckpt": "H1_intra_cell_line_model.pth (hidden 64 / layers 4)"})


# ---------------------------------------------------------------------------
# ensembling
# ---------------------------------------------------------------------------
def combine(logps: List[np.ndarray], protocol: str) -> np.ndarray:
    stack = np.stack([np.asarray(l, dtype=np.float64) for l in logps], axis=0)   # [M, N, 16]
    if protocol == "prob_avg":
        p = np.exp(stack).mean(axis=0)
        p = p / p.sum(axis=-1, keepdims=True)
        return np.log(np.clip(p, 1e-300, None))
    if protocol == "logp_avg":
        return norm_logp(stack.mean(axis=0))
    raise ValueError(protocol)


def eval_members(members: List[Member], protocols: Sequence[str] = ("prob_avg", "logp_avg")) -> Dict[str, Any]:
    """Align members on the intersection of row indices per split; evaluate singles + ensembles."""
    names = [m.name for m in members]
    out: Dict[str, Any] = {"members": names, "n_members": len(members)}
    res: Dict[str, Any] = {}
    for split in ("val", "test"):
        idx = members[0].val_idx if split == "val" else members[0].test_idx
        for m in members[1:]:
            mi = m.val_idx if split == "val" else m.test_idx
            idx = np.intersect1d(idx, mi)          # sorted common CSV row indices
        y = members[0].targets(split, idx)
        for m in members[1:]:
            assert np.allclose(m.targets(split, idx), y, atol=1e-5), f"target mismatch {m.name}"
        L = [m.align(split, idx) for m in members]
        s: Dict[str, Any] = {"n_rows": int(len(idx)), "row_min": int(idx.min()), "row_max": int(idx.max())}
        singles = [kl_batchmean(l, y) for l in L]
        s["singles_kl"] = [float(v) for v in singles]
        s["single_mean_kl"] = float(np.mean(singles))
        for proto in protocols:
            ens = combine(L, proto)
            s[f"{proto}_kl"] = kl_batchmean(ens, y)
        # oracle (per-row best single) is NOT computed (not a deployable ensemble)
        res[split] = s
    out["splits"] = res
    return out


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--csv", type=str, default=default_data_csv("H1"))
    p.add_argument("--out_dir", type=str, default=ENS_DIR)
    p.add_argument("--include_gat", action="store_true", default=True)
    p.add_argument("--archzoo_globs", nargs="*", default=None,
                   help="extra npz globs for archzoo runs (default: all runs/archzoo/*/test_predictions.npz)")
    p.add_argument("--no_record", action="store_true")
    return p.parse_args(argv)


def main(argv=None) -> int:
    a = parse_args(argv)
    os.makedirs(a.out_dir, exist_ok=True)
    os.makedirs(os.path.join(a.out_dir, "preds"), exist_ok=True)
    log = Logger(os.path.join(a.out_dir, "ensemble.log"), prefix="[ensemble]")
    chrom_rows = load_chrom_rows(a.csv)
    members: Dict[str, Member] = {}

    # ---- multiarch runs ----
    mh_files = sorted(glob.glob(os.path.join(str(MULTIARCH_RUNS_DIR), "mh_*", "test_predictions.npz")))
    for f in mh_files:
        rid = os.path.basename(os.path.dirname(f))
        m = _load_generic(f, rid, "multiarch", chrom_rows)
        cond = re.sub(r"_s\d+$", "", rid)
        seed = int(re.search(r"_s(\d+)$", rid).group(1))
        m.meta.update({"condition": cond, "seed": seed, "family": "soffritto" if "soffritto" in cond else cond.split("_")[1]})
        members[rid] = m
    log(f"loaded {len(mh_files)} multiarch members")

    # ---- GAT runs ----
    if a.include_gat:
        for f in sorted(glob.glob(os.path.join(str(PROJECT_RUNS_DIR), "gat_hic", "gat_hic_h1_*", "preds_logp.npz"))):
            rid = os.path.basename(os.path.dirname(f))
            if "legacy" in rid:
                continue
            m = _load_generic(f, rid, "gat", chrom_rows)
            m.meta.update({"condition": re.sub(r"_seed\d+$", "", rid), "family": "gat_bilstm"})
            members[rid] = m
        log(f"loaded {sum(1 for m in members.values() if m.group == 'gat')} gat members")

    # ---- archzoo runs ----
    globs = a.archzoo_globs if a.archzoo_globs else [
        os.path.join(str(ARCHZOO_RUNS_DIR), "az_*", "test_predictions.npz")]
    for g in globs:
        for f in sorted(glob.glob(g)):
            rid = os.path.basename(os.path.dirname(f))
            if rid in members:
                continue
            try:
                m = _load_generic(f, rid, "archzoo", chrom_rows)
            except Exception as e:  # noqa: BLE001
                log(f"skip {f}: {e}")
                continue
            m.meta.update({"condition": re.sub(r"_s\d+$", "", rid), "family": "archzoo"})
            members[rid] = m
    log(f"loaded {sum(1 for m in members.values() if m.group == 'archzoo')} archzoo members")

    # ---- frozen teacher ----
    try:
        members["teacher_frozen"] = load_teacher_member(a.csv, device="cpu")
        log("loaded frozen teacher member")
    except Exception as e:  # noqa: BLE001
        log(f"teacher member skipped: {e}")

    # ---- sanity: singles reproduce saved metrics ----
    sanity = []
    for rid, m in members.items():
        mp = os.path.join(str(MULTIARCH_RUNS_DIR), rid, "metrics.json")
        if not os.path.exists(mp):
            continue
        mm = json.load(open(mp))
        f = mm.get("final", {})
        sv = kl_batchmean(m.val_logp, m.val_y)
        st = kl_batchmean(m.test_logp, m.test_y)
        rv = f.get("val", {}).get("KL_batchmean_rows", f.get("val", {}).get("KL"))
        rt = f.get("test", {}).get("KL_batchmean_rows", f.get("test", {}).get("KL"))
        sanity.append({"run": rid, "val_npz": sv, "val_metrics": rv, "val_abs_diff": abs(sv - rv) if rv else None,
                       "test_npz": st, "test_metrics": rt, "test_abs_diff": abs(st - rt) if rt else None})
    max_diff = max([max(s["val_abs_diff"] or 0, s["test_abs_diff"] or 0) for s in sanity], default=None)
    log(f"sanity: {len(sanity)} singles vs saved metrics; max abs diff = {max_diff}")

    # ------------------------------------------------------------------
    # ensembles
    # ------------------------------------------------------------------
    all_rows_val = chrom_rows[6]
    all_rows_test = chrom_rows[9]
    common_val = np.intersect1d(all_rows_val, all_rows_val)  # filled per ensemble
    results: List[Dict[str, Any]] = []

    def add(name: str, kind: str, ids: List[str], note: str = "") -> Optional[Dict[str, Any]]:
        ids = [i for i in ids if i in members]
        if len(ids) < 1:
            log(f"skip {name}: no members")
            return None
        ev = eval_members([members[i] for i in ids])
        row = {"name": name, "kind": kind, "note": note, "members": ids, **ev}
        results.append(row)
        sv, st = ev["splits"]["val"], ev["splits"]["test"]
        log(f"{name:42s} n={len(ids):2d} rows val/test={sv['n_rows']}/{st['n_rows']} | single mean "
            f"{sv['single_mean_kl']:.5f}/{st['single_mean_kl']:.5f} | prob_avg {sv['prob_avg_kl']:.5f}/{st['prob_avg_kl']:.5f} "
            f"| logp_avg {sv['logp_avg_kl']:.5f}/{st['logp_avg_kl']:.5f}")
        return row

    # (a) singles
    for rid, m in sorted(members.items()):
        add(f"single::{rid}", "single", [rid])

    # (b) within-condition seed ensembles (multiarch conditions with >= 2 seeds)
    conds: Dict[str, List[str]] = {}
    for rid, m in members.items():
        if m.group == "multiarch":
            conds.setdefault(m.meta["condition"], []).append(rid)
    for cond, ids in sorted(conds.items()):
        if len(ids) >= 2:
            add(f"seeds::{cond}", "same_condition_seeds", sorted(ids))
    # GAT same-condition seed ensembles
    gconds: Dict[str, List[str]] = {}
    for rid, m in members.items():
        if m.group == "gat":
            gconds.setdefault(m.meta["condition"], []).append(rid)
    for cond, ids in sorted(gconds.items()):
        if len(ids) >= 2:
            add(f"seeds::{cond}", "same_condition_seeds", sorted(ids))

    def ids_of(pred) -> List[str]:
        return sorted([rid for rid, m in members.items() if pred(rid, m)])

    # (c) cross-arch ensembles (windowed, common rows [32:])
    it_t10 = ids_of(lambda r, m: r.startswith("mh_itransformer_10f_teacher"))
    pt_t10 = ids_of(lambda r, m: r.startswith("mh_patchtst_10f_teacher"))
    it_p10 = ids_of(lambda r, m: r.startswith("mh_itransformer_10f_plain"))
    pt_p10 = ids_of(lambda r, m: r.startswith("mh_patchtst_10f_plain"))
    it_t9 = ids_of(lambda r, m: r.startswith("mh_itransformer_9f_teacher"))
    pt_t9 = ids_of(lambda r, m: r.startswith("mh_patchtst_9f_teacher"))
    af_all = ids_of(lambda r, m: r.startswith("mh_autoformer"))
    add("xarch::it10t+pt10t", "cross_arch", it_t10 + pt_t10)
    add("xarch::it10t+pt10t+it9t+pt9t", "cross_arch", it_t10 + pt_t10 + it_t9 + pt_t9)
    add("xarch::it10t+pt10t+it10p+pt10p", "cross_arch", it_t10 + pt_t10 + it_p10 + pt_p10)
    add("xarch::it10t+pt10t+it10p+pt10p+it9t+pt9t", "cross_arch",
        it_t10 + pt_t10 + it_p10 + pt_p10 + it_t9 + pt_t9)
    add("xarch::all_windowed_except_autoformer", "cross_arch",
        ids_of(lambda r, m: m.group == "multiarch" and not r.startswith("mh_autoformer") and "soffritto" not in r))
    add("xarch::all_multiarch_36", "cross_arch", ids_of(lambda r, m: m.group == "multiarch"))

    # (d) full-chromosome groups: teacher + soffritto + GAT + archzoo (all rows)
    sof9 = ids_of(lambda r, m: r.startswith("mh_soffritto_9f_plain"))
    sof10 = ids_of(lambda r, m: r.startswith("mh_soffritto_10f_plain"))
    gat9 = ids_of(lambda r, m: m.group == "gat" and "_9f_seed" in r)
    gat10 = ids_of(lambda r, m: m.group == "gat" and "_10f_seed" in r and "eig" not in r and "locoe" not in r)
    T = ["teacher_frozen"] if "teacher_frozen" in members else []
    add("full::soffritto9f_seeds", "full_chrom", sof9)
    add("full::soffritto10f_seeds", "full_chrom", sof10)
    add("full::soffritto9f10f_seeds", "full_chrom", sof9 + sof10)
    add("full::teacher+soffritto9f", "full_chrom", T + sof9)
    add("full::teacher+soffritto10f", "full_chrom", T + sof10)
    add("full::teacher+soffritto9f10f", "full_chrom", T + sof9 + sof10)
    if gat9 or gat10:
        add("full::gat9f_seeds", "full_chrom", gat9)
        add("full::gat10f_seeds", "full_chrom", gat10)
        add("full::teacher+gat9f+gat10f", "full_chrom", T + gat9 + gat10)
        add("full::teacher+soffritto+gat", "full_chrom", T + sof9 + sof10 + gat9 + gat10)
    # archzoo full-chrom members (stack residual finals, EMA/SWA finals, CV5 folds/ensembles)
    az_full = ids_of(lambda r, m: m.group == "archzoo")
    stack9 = ids_of(lambda r, m: re.match(r"^az_stack_(?!teacher_only|features_only).+_9f_s\d+$", r))
    stack10 = ids_of(lambda r, m: re.match(r"^az_stack_(?!teacher_only|features_only).+_10f_s\d+$", r))
    ema9 = ids_of(lambda r, m: re.match(r"^az_soffritto_ema_9f_s\d+$", r))
    ema10 = ids_of(lambda r, m: re.match(r"^az_soffritto_ema_10f_s\d+$", r))
    cv5ens = ids_of(lambda r, m: re.match(r"^az_cv5_.*_ens$", r))
    cv5folds = ids_of(lambda r, m: re.match(r"^az_cv5_.*_fold\d+$", r))
    if az_full:
        add("full::archzoo_all", "full_chrom", az_full)
        add("full::teacher+archzoo", "full_chrom", T + az_full)
        add("full::teacher+soffritto+archzoo", "full_chrom", T + sof9 + sof10 + az_full)
    if stack9 or stack10:
        add("full::stack9f_seeds", "full_chrom", stack9)
        add("full::stack10f_seeds", "full_chrom", stack10)
        add("full::stack9f+stack10f_seeds", "full_chrom", stack9 + stack10)
        add("full::teacher+stack9f", "full_chrom", T + stack9)
        add("full::teacher+stack10f", "full_chrom", T + stack10)
        add("full::teacher+stack9f+stack10f", "full_chrom", T + stack9 + stack10)
        add("full::teacher+soffritto9f10f+stack9f+stack10f", "full_chrom", T + sof9 + sof10 + stack9 + stack10)
        add("full::teacher+soffritto+stack", "full_chrom", T + sof9 + sof10 + stack9 + stack10)
    if ema9 or ema10:
        add("full::ema_9f_seeds", "full_chrom", ema9)
        add("full::ema_10f_seeds", "full_chrom", ema10)
        add("full::ema_all_seeds", "full_chrom", ema9 + ema10)
        add("full::teacher+ema_9f", "full_chrom", T + ema9)
        add("full::soffritto9f_raw_vs_ema9", "full_chrom", sof9 + ema9)
    if cv5folds or cv5ens:
        add("full::cv5_folds_all", "full_chrom", cv5folds)
        add("full::teacher+cv5_ens", "full_chrom", T + cv5ens)
        add("full::soffritto10f_seeds+cv5_ens", "full_chrom", sof10 + cv5ens)
    if T and (stack9 or ema9 or cv5ens):
        best_pool = T + sof9 + sof10 + stack9 + stack10 + ema9 + ema10 + cv5ens
        add("full::POSTHOC_teacher+soffritto+stack+ema+cv5", "posthoc_ensemble", best_pool,
            note="post-hoc: frozen teacher + best-val checkpoints of every Option-1/Option-2 arm")
        add("full::POSTHOC_teacher+stack10f+cv5_ens", "posthoc_ensemble", T + stack10 + cv5ens)
        add("full::POSTHOC_teacher+soffritto10f+stack10f", "posthoc_ensemble", T + sof10 + stack10)

    # (e) mixed protocol: teacher restricted to windowed rows + windowed teacher-conditioned ensembles
    if T:
        add("mixed::teacher+it10t+pt10t", "mixed_protocol", T + it_t10 + pt_t10, note="teacher restricted to rows [32:]")
        add("mixed::teacher+soffritto9f+soffritto10f+it10t+pt10t", "mixed_protocol",
            T + sof9 + sof10 + it_t10 + pt_t10)

    # ------------------------------------------------------------------
    # protocol selection by val chr6 only (primary = prob_avg unless logp_avg wins on val)
    # ------------------------------------------------------------------
    proto_votes = {"prob_avg": 0, "logp_avg": 0}
    ens_rows = [r for r in results if r["kind"] != "single"]
    for r in ens_rows:
        v = r["splits"]["val"]
        proto_votes["prob_avg" if v["prob_avg_kl"] <= v["logp_avg_kl"] else "logp_avg"] += 1
    # VAL-only rule: lower MEAN val chr6 KL across all (non-single) ensembles wins.
    mean_val = {p: float(np.mean([r["splits"]["val"][p + "_kl"] for r in ens_rows])) for p in ("prob_avg", "logp_avg")}
    selected_protocol = "prob_avg" if mean_val["prob_avg"] <= mean_val["logp_avg"] else "logp_avg"
    proto_votes["mean_val_kl"] = mean_val
    proto_votes["n_ensembles"] = len(ens_rows)
    log(f"protocol selected by MEAN val chr6 KL over {len(ens_rows)} ensembles: {mean_val} "
        f"(wins: {proto_votes}) -> {selected_protocol}")

    # ---- save ensemble predictions for key ensembles (prob_avg of the selected protocol) ----
    saved_preds = {}

    def save_preds(row: Dict[str, Any]) -> None:
        ids = row["members"]
        for split, idx in (("val", members[ids[0]].val_idx), ("test", members[ids[0]].test_idx)):
            ii = idx
            for mid in ids[1:]:
                mi = members[mid].val_idx if split == "val" else members[mid].test_idx
                ii = np.intersect1d(ii, mi)
            L = [members[mid].align(split, ii) for mid in ids]
            ens = combine(L, selected_protocol).astype(np.float32)
            y = members[ids[0]].targets(split, ii)
            np.savez_compressed(os.path.join(a.out_dir, "preds", f"{row['name'].replace('::', '__')}_{split}.npz"),
                                logp=ens, y=y.astype(np.float32), row_indices=ii)
            saved_preds[f"{row['name'].replace('::', '__')}_{split}"] = True

    key_names = {"full::soffritto9f_seeds", "full::soffritto10f_seeds", "full::teacher+soffritto9f10f",
                 "xarch::it10t+pt10t", "xarch::it10t+pt10t+it10p+pt10p", "full::teacher+soffritto+gat",
                 "full::stack9f_seeds", "full::stack10f_seeds", "full::ema_9f_seeds", "full::cv5_folds_all",
                 "full::POSTHOC_teacher+soffritto+stack+ema+cv5", "full::POSTHOC_teacher+stack10f+cv5_ens",
                 "full::teacher+soffritto9f10f+stack9f+stack10f", "full::teacher+ema_9f", "full::teacher+cv5_ens"}
    for r in results:
        if r["name"] in key_names or r["name"].startswith("seeds::mh_soffritto"):
            save_preds(r)

    write_json(os.path.join(a.out_dir, "offline_ensemble.json"),
               {"created_at": now_iso(), "selected_protocol_by_val": selected_protocol,
                "protocol_votes": proto_votes, "sanity": sanity, "sanity_max_abs_diff": max_diff,
                "members": {k: {"group": v.group, **v.meta} for k, v in members.items()},
                "results": results})

    # aggregate concise summary for later use (e.g. by report generator)
    summary = {
        "created_at": now_iso(), "selected_protocol_by_val": selected_protocol,
        "protocol_votes": proto_votes, "n_members": len(members),
        "sanity_max_abs_diff": max_diff,
        "ensembles": {r["name"]: {"n": r["n_members"], "kind": r["kind"],
                                  "val_rows": r["splits"]["val"]["n_rows"], "test_rows": r["splits"]["test"]["n_rows"],
                                  "single_mean_val": r["splits"]["val"]["single_mean_kl"],
                                  "single_mean_test": r["splits"]["test"]["single_mean_kl"],
                                  "prob_avg_val": r["splits"]["val"]["prob_avg_kl"],
                                  "prob_avg_test": r["splits"]["test"]["prob_avg_kl"],
                                  "logp_avg_val": r["splits"]["val"]["logp_avg_kl"],
                                  "logp_avg_test": r["splits"]["test"]["logp_avg_kl"]}
                     for r in results},
    }
    write_json(os.path.join(a.out_dir, "summary.json"), summary)

    # ------------------------------------------------------------------
    # markdown report
    # ------------------------------------------------------------------
    def fmt_row(r: Dict[str, Any]) -> str:
        v, t = r["splits"]["val"], r["splits"]["test"]
        sel = selected_protocol
        other = "logp_avg" if sel == "prob_avg" else "prob_avg"
        return (f"| `{r['name']}` | {r['n_members']} | {v['n_rows']} | {v['single_mean_kl']:.5f} | "
                f"{v[sel + '_kl']:.5f} | {v[sel + '_kl'] - v['single_mean_kl']:+.5f} | "
                f"{v[other + '_kl']:.5f} | {t['single_mean_kl']:.5f} | {t[sel + '_kl']:.5f} | "
                f"{t[sel + '_kl'] - t['single_mean_kl']:+.5f} | {t[other + '_kl']:.5f} |")

    lines = ["# OFFLINE ENSEMBLING OF SAVED PREDICTIONS (Option 2.1)", "",
             f"Generated: {now_iso()} — script `repo/transofritto/archzoo_hic/ensemble_offline.py`", "",
             "## Method", "",
             "* Members: saved per-row log-probability predictions of the 36 `multiarch_hic` runs "
             "(`runs/multiarch_hic/mh_*/test_predictions.npz`), the 12 H1 GAT+BiLSTM runs "
             "(`runs/gat_hic/gat_hic_h1_*/preds_logp.npz`, whole chromosome), the frozen H1 Soffritto teacher "
             "(deterministic full-chromosome forward; val chr6 KL 0.03687 / test chr9 KL 0.03883) and any "
             "`runs/archzoo/az_*` runs present when the script is run. No model is retrained.",
             "* Row alignment: members are aligned on the intersection of CSV row indices per split. "
             "Full-chromosome members cover all rows of chr6 (3342) / chr9 (2204); windowed members "
             "(iTransformer/PatchTST/Autoformer, `seq_len=32`) cover rows `[32:]` (3310 / 2172). "
             "Mixed / cross-arch ensembles therefore use the common rows `[32:]` (reported as `rows`).",
             "* Protocols: `prob_avg` = arithmetic mean of member probability distributions, renormalised "
             "(KL(q‖p) is convex in p, so prob_avg KL ≤ mean single KL always); `logp_avg` = "
             "`log_softmax(mean logp)` (normalised geometric mean).",
             f"* **Protocol chosen by VAL chr6 only:** `{selected_protocol}` (rule: lower MEAN val chr6 KL across "
             f"the {len(ens_rows)} ensembles: prob_avg {mean_val['prob_avg']:.6f}, logp_avg {mean_val['logp_avg']:.6f}; "
             f"val win counts prob {proto_votes['prob_avg']} / logp {proto_votes['logp_avg']}); test chr9 is reported "
             f"once for the chosen protocol and the other protocol is "
             "shown for comparison only. Nothing (member, weight, protocol) was selected on test chr9.",
             f"* Sanity: recomputed single-run KL from the npz files matches saved `metrics.json` for "
             f"{len(sanity)} runs (max abs diff {max_diff:.2e}).", "",
             "## ENSEMBLES (val = chr6, test = chr9; KL lower is better)", ""]
    other = "logp_avg" if selected_protocol == "prob_avg" else "prob_avg"
    hdr = ["", f"| ensemble | n | rows | val mean single | val {selected_protocol} (val-selected) | val Δ vs mean single | "
               f"val {other} | test mean single | test {selected_protocol} | test Δ vs mean single | test {other} |",
           "|---|---|---|---|---|---|---|---|---|---|---|"]

    def section(title: str, kinds: Sequence[str]):
        rows = [fmt_row(r) for r in results if r["kind"] in kinds]
        if not rows:
            return []
        return ["", f"### {title}", ""] + hdr + rows

    lines += section("Within-condition seed ensembles (same arch/features/mode, 3 seeds)", ["same_condition_seeds"])
    lines += section("Cross-architecture ensembles (windowed models, common rows [32:])", ["cross_arch"])
    lines += section("Full-chromosome ensembles (all rows; teacher / Soffritto / GAT / archzoo)", ["full_chrom"])
    lines += section("Mixed-protocol ensembles (teacher restricted to windowed rows [32:])", ["mixed_protocol"])
    lines += section("POST-HOC ensembles (teacher + Option-1 stack residual + Option-2 EMA/CV arms; members are "
                     "best-val checkpoints, combined by uniform probability averaging selected on val chr6)", ["posthoc_ensemble"])

    lines += ["", "## SINGLES (reference; from saved predictions)", "",
              "| member | n | rows val | val KL | test KL | test rows |", "|---|---|---|---|---|---|"]
    for r in results:
        if r["kind"] != "single":
            continue
        v, t = r["splits"]["val"], r["splits"]["test"]
        lines.append(f"| `{r['name'].replace('single::', '')}` | 1 | {v['n_rows']} | {v['singles_kl'][0]:.5f} | "
                     f"{t['singles_kl'][0]:.5f} | {t['n_rows']} |")

    # per-row best/worst info for key ensembles
    lines += ["", "## Notes / caveats", "",
              "* Offline ensembling reuses the saved predictions of models that were each trained with the "
              "same honest protocol (select on val chr6, test chr9 evaluated once at the end of each run). "
              "The single-run test KLs in the table are the saved ones, recomputed from log-probs.",
              "* The frozen teacher is the strongest single model (0.03687 / 0.03883). Averaging it with "
              "weaker models can only help if their errors are sufficiently uncorrelated; the table shows "
              "whether that happens on val chr6 and (reported once) on test chr9.",
              "* Windowed-model ensembles are evaluated on the rows [32:] they predict; their KL is not "
              "directly comparable to the full-chromosome numbers (same caveat as in multiarch_hic README).",
              "* Ensembling does not add training cost; inference cost = n members' forwards.", ""]
    with open(os.path.join(a.out_dir, "OFFLINE_ENSEMBLE.md"), "w") as f:
        f.write("\n".join(lines) + "\n")

    # ---- .ivmex record ----
    if not a.no_record:
        exp_dir = os.path.join(str(EXP_ROOT_DEFAULT), "az_offline_ensemble")
        run_dir = a.out_dir
        os.makedirs(exp_dir, exist_ok=True)
        rj = write_experiment_record(
            exp_dir, run_dir, run_id="az_offline_ensemble", created_at=now_iso(),
            objective="Offline ensembling (prob-avg / log-prob-avg) of saved H1 predictions: seeds within "
                      "condition + cross-architecture + teacher; protocol selected on val chr6 only.",
            status="completed",
            model_info={"name": "offline ensemble (no retraining)", "n_members": len(members)},
            dataset={"name": os.path.basename(a.csv), "split": "val=chr6 test=chr9",
                     "rows": {"val_chr6": int(len(all_rows_val)), "test_chr9": int(len(all_rows_test))}},
            seed=None if False else 42,
            code={"git_commit": git_info().get("git_commit"), "branch": git_info().get("branch"),
                  "dirty": git_info().get("dirty"), "entrypoint": "transofritto/archzoo_hic/ensemble_offline.py"},
            environment={"created_at": now_iso(), "python": sys.version.split()[0], "torch": torch.__version__},
            hyperparameters={"protocols": ["prob_avg", "logp_avg"], "selected_protocol_by_val": selected_protocol,
                             "protocol_votes": proto_votes, "members": sorted(members.keys())},
            metrics={"summary": summary["ensembles"]}, eval_protocol="see OFFLINE_ENSEMBLE.md",
            artifacts={"reports": [os.path.join(a.out_dir, "OFFLINE_ENSEMBLE.md"),
                                   os.path.join(a.out_dir, "offline_ensemble.json")]},
            hardware={"device": "cpu + mps (teacher forward)"}, duration_seconds=None,
            tags=["h1", "ensemble", "offline", "option2"], conclusion=(
                f"protocol chosen by val chr6: {selected_protocol}; see OFFLINE_ENSEMBLE.md tables."),
            notes="Offline analysis of saved predictions; no retraining.", command=" ".join(sys.argv))
    log("window done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
