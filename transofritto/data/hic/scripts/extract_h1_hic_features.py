#!/usr/bin/env python
"""Round 2 — H1 Hi-C 1D features on the 50 kb Soffritto bins (all 22 human chroms).

Inputs (read-only):
  - transofritto/data/hic/raw/H1/4DNFI82R42AD.mcool   (4DN 4DNESX75DD7R primary, GRCh38)
  - transofritto/data/hic/raw/H1/4DNFI4C2O47L.bw      (4DN 250 kb compartments, 0.2 MB)
  - transofritto/data/hic/raw/H1/4DNFIUK3UVZX.bw      (4DN 5 kb insulation score-diamond, 8.5 MB)
  - transofritto/repo/transofritto/data/H1_genomic.csv (52,770 rows; input features only,
    no target_* column is ever used in any computation — only copied through when
    building the augmented CSV)

Outputs:
  - transofritto/data/hic/features/H1_hic50kb.csv   (one row per repo CSV bin, same order)
  - transofritto/data/hic/features/QC.json          (machine-readable QC + full stats)
  - transofritto/data/hic/features/eig100_per_chrom.json (100 kb eigen diagnostics)

Algorithms (see DISCOVERY.md §4 and round-2 task):
  hic_eig100 : per chromosome on the 100 kb balanced cis matrix M (weight column)
               E(d) = nanmean of M on offset d; O/E = M / E(|i-j|);
               ignore offsets |i-j| <= 2 (set NaN);
               keep bins with finite row coverage >= 10% of the non-ignored entries;
               NaN -> 0 on the kept submatrix; centre columns; C = corrcoef(rows);
               eigenvector of C with the largest |eigenvalue|;
               orient sign per chromosome via corr with the repo `gene_density` column
               (flip if negative; fallback to `2-stage` sign if |corr(gene_density)| < 0.05);
               z-score across all valid 100 kb bins genome-wide; map to 50 kb rows with
               eig[(date // 100000) * 100000]; invalid -> 0.0 + hic_eig100_valid = 0.
  hic_locoe50: 50 kb balanced matrix; E50(d) = nanmean of offset d (d=1..20);
               local_oe(i) = mean_{d=1..min(20, n-1-i)} M[i, i+d] / E50(d);
               hic_locoe50 = log2(max(local_oe, 1e-3)); masked -> NaN -> 0.0 in the CSV column.
  hic_eig250 : 4DN 250 kb compartments bigWig records; per chromosome orient sign via
               gene_density (same rule), z-score genome-wide across finite 250 kb bins,
               map: eig250[(date // 250000) * 250000]; missing -> 0.0.
  hic_insul50: 4DN 5 kb insulation records; hic_insul50 = nanmean of the five-kb records
               whose start falls in [date, date+50000); missing -> 0.0 (raw units, no flip).
"""
import json
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
import h5py
import cooler
from scipy.linalg import eigh as sp_eigh

warnings.filterwarnings("ignore", category=RuntimeWarning)

ROOT = "/Users/ozgun/ivmeX/Default Project/transofritto"
MCOOL = f"{ROOT}/data/hic/raw/H1/4DNFI82R42AD.mcool"
BW_COMP = f"{ROOT}/data/hic/raw/H1/4DNFI4C2O47L.bw"
BW_INSUL = f"{ROOT}/data/hic/raw/H1/4DNFIUK3UVZX.bw"
CSV = f"{ROOT}/repo/transofritto/data/H1_genomic.csv"
FEAT_DIR = f"{ROOT}/data/hic/features"
OUT_FEAT = f"{FEAT_DIR}/H1_hic50kb.csv"
OUT_AUG = f"{ROOT}/data/H1_genomic_hic.csv"
OUT_QC = f"{FEAT_DIR}/QC.json"
OUT_EIG100 = f"{FEAT_DIR}/eig100_per_chrom.json"

CHROMS = [str(i) for i in range(1, 23)]  # CSV convention: '1'..'22' (no 'chr')
IGNORE_DIAGS = 2
COV_FRAC = 0.10
LOCOE_MAX_D = 20
LOCOE_FLOOR = 1e-3
SIGN_FALLBACK_ABS_R = 0.05


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def diag_nanmean(M, max_d=None):
    """E[d] = nanmean of the d-th upper diagonal of M (d = 0..max_d or all)."""
    n = M.shape[0]
    top = n - 1 if max_d is None else min(max_d, n - 1)
    E = np.full(top + 1, np.nan)
    for d in range(top + 1):
        v = np.diagonal(M, offset=d)
        if np.isfinite(v).any():
            E[d] = np.nanmean(v)
    return E


def compartment_eig(M, ignore_diags=IGNORE_DIAGS, cov_frac=COV_FRAC):
    """Return (eig_full, valid_mask, diag dict) for one chromosome's 100 kb balanced matrix.

    eig_full : length-n array, NaN for bins not kept (masked / low coverage / zero variance)
    valid_mask: bool length-n, True where eig_full is finite
    """
    n = M.shape[0]
    info = {"n_bins": int(n)}
    E = diag_nanmean(M)
    info["E_finite"] = int(np.isfinite(E).sum())
    idx = np.arange(n)
    D = np.abs(idx[:, None] - idx[None, :])
    Emat = E[D]
    with np.errstate(divide="ignore", invalid="ignore"):
        OE = M / Emat
    OE[D <= ignore_diags] = np.nan
    OE[~np.isfinite(OE)] = np.nan
    finite = np.isfinite(OE)
    denom = np.maximum((D > ignore_diags).sum(axis=1), 1)
    cov = finite.sum(axis=1) / denom
    cov_ok = cov >= cov_frac
    info["n_cov_pass"] = int(cov_ok.sum())

    kept = np.where(cov_ok)[0]
    S = OE[np.ix_(kept, kept)]
    S = np.where(np.isfinite(S), S, 0.0)
    S = S - S.mean(axis=0, keepdims=True)  # centre columns
    # row spread after centring (rows that are constant -> undefined correlation)
    sd = S.std(axis=1)
    row_ok = sd > 0
    info["n_dropped_zero_var"] = int((~row_ok).sum())

    eig = np.full(n, np.nan)
    if row_ok.sum() < 3:
        info["status"] = "failed_too_few_bins"
        return eig, np.zeros(n, dtype=bool), info

    Sk = S[row_ok]
    C = np.corrcoef(Sk)  # rows = kept bins, variables = kept columns
    C = np.nan_to_num(C, nan=0.0, posinf=0.0, neginf=0.0)
    np.fill_diagonal(C, 1.0)
    m = C.shape[0]
    ev_top, vec_top = sp_eigh(C, subset_by_index=[m - 2, m - 1])
    ev_bot, vec_bot = sp_eigh(C, subset_by_index=[0, 1])
    lam = np.array([ev_top[0], ev_top[1], ev_bot[0], ev_bot[1]])
    k = int(np.argmax(np.abs(lam)))
    if k == 0:
        vec = vec_top[:, 0]
    elif k == 1:
        vec = vec_top[:, 1]
    elif k == 2:
        vec = vec_bot[:, 0]
    else:
        vec = vec_bot[:, 1]
    info["eig_candidates"] = [float(x) for x in lam]
    info["chosen_eigenvalue"] = float(lam[k])
    info["chosen_is_largest_abs"] = True
    info["n_kept"] = int(m)
    info["variance_explained_frac"] = float(lam[k] / m)
    info["trace"] = float(np.trace(C))

    kept_ok = kept[row_ok]
    eig[kept_ok] = vec
    valid = np.isfinite(eig)
    info["status"] = "ok"
    return eig, valid, info


def locoe50(M, max_d=LOCOE_MAX_D):
    """local_oe(i) = mean_{d=1..min(max_d, n-1-i)} M[i, i+d] / E(d); log2(max(., floor))."""
    n = M.shape[0]
    E = diag_nanmean(M, max_d=max_d)  # E[0] unused
    num = np.zeros(n)
    cnt = np.zeros(n)
    idx = np.arange(n)
    for d in range(1, min(max_d, n - 1) + 1):
        r = M[idx[: n - d], idx[d:]] / E[d]
        f = np.isfinite(r)
        num[: n - d] += np.where(f, r, 0.0)
        cnt[: n - d] += f.astype(float)
    out = np.full(n, np.nan)
    has = cnt > 0
    local = num[has] / cnt[has]
    out[has] = np.log2(np.maximum(local, LOCOE_FLOOR))
    return out


def pearson(a, b):
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 3:
        return float("nan")
    a = a[m] - a[m].mean()
    b = b[m] - b[m].mean()
    d = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / d) if d > 0 else float("nan")


def spearman(a, b):
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 3:
        return float("nan")
    ra = pd.Series(a[m]).rank().to_numpy()
    rb = pd.Series(b[m]).rank().to_numpy()
    return pearson(ra, rb)


def orient_and_zscores(eig_full, rows_by_chrom):
    """eig_full: {chrom: array over ALL 100 kb bins of the chrom (NaN = invalid)}.
    rows_by_chrom: {chrom: dict(eig_idx = CSV-row 100kb bin index, gene_density, two_stage)}.

    Sign orientation per chromosome using the repo CSV `gene_density` (fallback `2-stage`
    when |r| < SIGN_FALLBACK_ABS_R), then z-score across ALL valid 100 kb bins genome-wide.
    Returns (z_full dict, orientation record, z info).
    """
    rec = {}
    signed = {}
    for c in CHROMS:
        e = eig_full[c]
        rows = rows_by_chrom[c]
        if len(e) == 0 or not np.isfinite(e).any():
            rec[c] = {"status": "missing_or_failed", "sign": 1, "orientation_method": "none"}
            signed[c] = e
            continue
        ev = e[rows["eig_idx"]]  # value at each CSV row's 100 kb bin
        fin = np.isfinite(ev)
        gd = rows["gene_density"]
        ts = rows["two_stage"]
        r_gd = pearson(ev[fin], gd[fin]) if fin.sum() >= 3 else float("nan")
        r_ts = pearson(ev[fin], ts[fin]) if fin.sum() >= 3 else float("nan")
        if np.isfinite(r_gd) and abs(r_gd) >= SIGN_FALLBACK_ABS_R:
            sign = 1 if r_gd >= 0 else -1
            method = "gene_density"
        elif np.isfinite(r_ts) and r_ts != 0:
            sign = 1 if r_ts >= 0 else -1
            method = "fallback_2stage"
        else:
            sign = 1
            method = "none_default_plus"
        rec[c] = {
            "status": "ok",
            "n_valid_100kb_bins": int(np.isfinite(e).sum()),
            "n_csv_rows_with_value": int(fin.sum()),
            "r_gene_density_raw": r_gd,
            "r_2stage_raw": r_ts,
            "sign": int(sign),
            "orientation_method": method,
        }
        signed[c] = e * sign

    allv = np.concatenate([e[np.isfinite(e)] for e in signed.values() if len(e)])
    mu = float(allv.mean())
    sd = float(allv.std(ddof=0))
    z_full = {}
    for c in CHROMS:
        e = signed[c]
        z = (e - mu) / sd if len(e) else e
        z_full[c] = z
        if rec[c]["status"] == "ok":
            rows = rows_by_chrom[c]
            ev = z[rows["eig_idx"]]
            fin = np.isfinite(ev)
            rec[c]["r_gene_density_oriented"] = pearson(ev[fin], rows["gene_density"][fin])
            rec[c]["r_2stage_oriented"] = pearson(ev[fin], rows["two_stage"][fin])
    return z_full, rec, {"z_mean_all_valid_100kb_bins": mu, "z_std_all_valid_100kb_bins": sd,
                         "n_valid_100kb_bins_total": int(len(allv))}


def bigwig_records(path):
    """Read all bigWig records -> {chrom: (starts ndarray, values ndarray)} (raw intervals)."""
    import pybigtools
    b = pybigtools.open(path)
    ch = b.chroms()
    out = {}
    for c, L in ch.items():
        recs = b._rust.records(c, 0, int(L))
        s = []
        v = []
        for a, bb, val in recs:
            s.append(a)
            v.append(val)
        out[c] = (np.asarray(s, dtype=np.int64), np.asarray(v, dtype=np.float64))
    return out, dict(ch)


def main():
    t_start = time.time()
    os.makedirs(FEAT_DIR, exist_ok=True)
    df = pd.read_csv(CSV)
    n_rows = len(df)
    log(f"CSV rows: {n_rows}, columns: {list(df.columns)}")
    assert list(df["chrom"].astype(int).astype(str)) == list(df["chrom"].astype(str))
    chrom_col = df["chrom"].astype(str).to_numpy()
    date_col = df["date"].astype(np.int64).to_numpy()
    gd_all = df["gene_density"].to_numpy(float)
    ts_all = df["2-stage"].to_numpy(float)

    # per-chrom CSV row positions
    row_pos = {c: np.where(chrom_col == c)[0] for c in CHROMS}
    for c in CHROMS:
        assert len(row_pos[c]) > 0, c

    # ------------------------------------------------------------------ mcool
    h = h5py.File(MCOOL, "r")
    res = sorted(h["resolutions"].keys(), key=int)
    log(f"mcool resolutions: {res}")
    c100 = cooler.Cooler(h["resolutions/100000"])
    c50 = cooler.Cooler(h["resolutions/50000"])
    log(f"100kb bins cols: {list(c100.bins().columns)}; 50kb bins cols: {list(c50.bins().columns)}")
    res_info = {"resolutions_bp": [int(r) for r in res],
                "bins_cols_100kb": list(map(str, c100.bins().columns)),
                "bins_cols_50kb": list(map(str, c50.bins().columns))}

    eig100_full = {c: None for c in CHROMS}
    eig100_z = {c: None for c in CHROMS}
    n100_full = {}
    locoe = {c: None for c in CHROMS}
    eig100_diag = {}
    locoe_diag = {}
    bin_check = {}

    for c in CHROMS:
        name = f"chr{c}"
        tc = time.time()
        # ---------------- 100 kb ----------------
        b100 = c100.bins().fetch(name).reset_index(drop=True)
        n100 = len(b100)
        assert np.array_equal(b100["start"].to_numpy(), np.arange(n100) * 100000), f"100kb grid {name}"
        w100 = b100["weight"].to_numpy(float)
        n_weight_nan_100 = int(np.isnan(w100).sum())
        M100 = c100.matrix(balance=True).fetch(name)
        assert M100.shape == (n100, n100)
        n_inf_100 = int(np.isinf(M100).sum())
        eig, valid, info = compartment_eig(M100)
        del M100
        info.update({"n_weight_nan_100kb": n_weight_nan_100, "n_inf_100kb": n_inf_100,
                     "n_valid_bins": int(valid.sum())})
        eig100_diag[c] = info
        eig100_full[c] = eig
        n100_full[c] = n100
        rp = row_pos[c]
        d = date_col[rp]

        # ---------------- 50 kb locoe ----------------
        b50 = c50.bins().fetch(name).reset_index(drop=True)
        n50 = len(b50)
        assert np.array_equal(b50["start"].to_numpy(), np.arange(n50) * 50000), f"50kb grid {name}"
        # every CSV bin present in the cooler 50 kb tiling?
        start_to_idx = {int(s): i for i, s in enumerate(b50["start"].to_numpy())}
        present = np.array([int(x) in start_to_idx for x in d])
        i50 = np.array([start_to_idx.get(int(x), -1) for x in d])
        w50 = b50["weight"].to_numpy(float)
        M50 = c50.matrix(balance=True).fetch(name)
        assert M50.shape == (n50, n50)
        n_inf_50 = int(np.isinf(M50).sum())
        lo = locoe50(M50)
        del M50
        lv = np.full(len(rp), np.nan)
        lv[present] = lo[i50[present]]
        locoe[c] = lv
        locoe_diag[c] = {"n_bins_50kb": int(n50), "n_csv_rows": int(len(rp)),
                         "n_csv_rows_present_in_50kb_cooler": int(present.sum()),
                         "n_weight_nan_50kb": int(np.isnan(w50).sum()),
                         "n_valid_locoe_bins": int(np.isfinite(lo).sum()),
                         "n_inf_50kb": n_inf_50,
                         "n_csv_rows_valid_locoe": int(np.isfinite(lv).sum())}
        bin_check[c] = {"n_csv_rows": int(len(rp)), "all_present_50kb": bool(present.all()),
                        "n_present": int(present.sum())}
        log(f"chr{c}: 100kb n={n100} kept={info.get('n_kept')} lam={info.get('chosen_eigenvalue'):.1f} "
            f"varfrac={info.get('variance_explained_frac'):.3f} | 50kb n={n50} csv_rows={len(rp)} "
            f"locoe_valid={int(np.isfinite(lv).sum())} | {time.time()-tc:.1f}s")

    # ---------------- orientation + z-score (100 kb) ----------------
    rows_by_chrom = {}
    for c in CHROMS:
        rp = row_pos[c]
        i100 = date_col[rp] // 100000
        i100 = np.where(i100 < n100_full[c], i100, -1)
        rows_by_chrom[c] = {"eig_idx": i100, "gene_density": gd_all[rp], "two_stage": ts_all[rp]}
    z_full, orient_rec, zinfo = orient_and_zscores(eig100_full, rows_by_chrom)
    for c in CHROMS:
        rp = row_pos[c]
        idx = rows_by_chrom[c]["eig_idx"]
        zr = np.full(len(rp), np.nan)
        ok = idx >= 0
        zr[ok] = z_full[c][idx[ok]]
        eig100_z[c] = zr
        orient_rec[c].update({k: eig100_diag[c].get(k) for k in
                              ("n_bins", "n_cov_pass", "n_dropped_zero_var", "n_kept",
                               "chosen_eigenvalue", "variance_explained_frac", "status")})
        orient_rec[c]["n_weight_nan_100kb"] = eig100_diag[c].get("n_weight_nan_100kb")

    # ---------------- assemble per-row vectors ----------------
    hic_eig100 = np.full(n_rows, np.nan)
    hic_locoe50 = np.full(n_rows, np.nan)
    for c in CHROMS:
        rp = row_pos[c]
        hic_eig100[rp] = eig100_z[c]
        hic_locoe50[rp] = locoe[c]
    valid_eig100 = np.isfinite(hic_eig100)
    valid_locoe = np.isfinite(hic_locoe50)
    log(f"valid eig100 rows: {valid_eig100.sum()}/{n_rows}; valid locoe50 rows: {valid_locoe.sum()}/{n_rows}")

    # ------------------------------------------------------------------ bigWigs
    extra = {}
    all_chroms_bw_ok = True
    try:
        recs, chs = bigwig_records(BW_COMP)
        # 250 kb compartments
        eig250 = np.full(n_rows, np.nan)
        diag250 = {}
        raw250_store = {}
        for c in CHROMS:
            name = f"chr{c}"
            rp = row_pos[c]
            starts, vals = recs[name]
            if len(starts) == 0:
                diag250[c] = {"n_records": 0}
                continue
            bi = starts // 250000
            assert np.array_equal(starts, bi * 250000), f"compartment bw not on 250kb grid {name}"
            # per-record values (each record is exactly 250 kb)
            n250 = int(max(bi.max() + 1, date_col[rp].max() // 250000 + 1))
            arr = np.full(n250, np.nan)
            arr[bi] = vals
            i250 = date_col[rp] // 250000
            ev = arr[np.clip(i250, 0, n250 - 1)]
            ev[i250 >= n250] = np.nan
            raw250_store[c] = (arr, ev)
            diag250[c] = {"n_records": int(len(starts)), "n_finite_records": int(np.isfinite(vals).sum())}
        # orientation per chromosome on 250 kb (same rule), using CSV rows
        sign250 = {}
        for c in CHROMS:
            if c not in raw250_store:
                continue
            arr, ev = raw250_store[c]
            rp = row_pos[c]
            fin = np.isfinite(ev)
            r_gd = pearson(ev[fin], gd_all[rp][fin])
            r_ts = pearson(ev[fin], ts_all[rp][fin])
            if np.isfinite(r_gd) and abs(r_gd) >= SIGN_FALLBACK_ABS_R:
                sign = 1 if r_gd >= 0 else -1
                method = "gene_density"
            elif np.isfinite(r_ts) and r_ts != 0:
                sign = 1 if r_ts >= 0 else -1
                method = "fallback_2stage"
            else:
                sign = 1
                method = "none_default_plus"
            sign250[c] = {"sign": int(sign), "orientation_method": method,
                          "r_gene_density_raw": r_gd, "r_2stage_raw": r_ts}
            raw250_store[c] = (arr * sign, ev * sign)
        # genome-wide z-score over finite 250 kb bins
        finvals = np.concatenate([a[np.isfinite(a)] for a, _ in raw250_store.values()])
        mu250, sd250 = float(finvals.mean()), float(finvals.std(ddof=0))
        for c in CHROMS:
            if c not in raw250_store:
                continue
            arr, ev = raw250_store[c]
            rp = row_pos[c]
            d = date_col[rp]
            i250 = d // 250000
            n250 = len(arr)
            evz = np.full(len(rp), np.nan)
            ok = i250 < n250
            evz[ok] = ((arr - mu250) / sd250)[i250[ok]]
            eig250[rp] = evz
            fin = np.isfinite(evz)
            sign250[c]["r_gene_density_oriented"] = pearson(evz[fin], gd_all[rp][fin])
            sign250[c]["r_2stage_oriented"] = pearson(evz[fin], ts_all[rp][fin])
        extra["hic_eig250"] = eig250
        extra["hic_eig250_valid"] = np.isfinite(eig250)
        extra_meta_eig250 = {"bw": BW_COMP, "accession": "4DNFI4C2O47L", "z_mean": mu250, "z_std": sd250,
                             "n_finite_250kb_bins": int(len(finvals)), "per_chrom": sign250, "diag": diag250}
        log(f"eig250: finite rows {int(np.isfinite(eig250).sum())}/{n_rows}")
    except Exception as e:  # noqa
        log(f"eig250 FAILED: {type(e).__name__}: {e}")
        extra_meta_eig250 = {"error": f"{type(e).__name__}: {e}"}
        all_chroms_bw_ok = False

    try:
        recs_i, chs_i = bigwig_records(BW_INSUL)
        insul = np.full(n_rows, np.nan)
        diag_ins = {}
        for c in CHROMS:
            name = f"chr{c}"
            rp = row_pos[c]
            starts, vals = recs_i[name]
            d = date_col[rp]
            # records are 5 kb blocks aligned on a 5 kb grid (not necessarily on the 50 kb
            # grid: e.g. a block may start at 895,000); each 5 kb block lies inside exactly one
            # 50 kb bin, assigned by its start // 50000. Non-finite record values are ignored.
            assert np.all((starts % 5000) == 0), f"insul bw grid {name}"
            bi = starts // 50000
            nb = int(max(bi.max() + 1 if len(bi) else 0, d.max() // 50000 + 1))
            ssum = np.zeros(nb)
            scnt = np.zeros(nb)
            ok = np.isfinite(vals)
            np.add.at(ssum, bi[ok], vals[ok])
            np.add.at(scnt, bi[ok], 1.0)
            arr = np.full(nb, np.nan)
            arr[scnt > 0] = ssum[scnt > 0] / scnt[scnt > 0]
            i = d // 50000
            iv = arr[np.clip(i, 0, nb - 1)]
            iv[i >= nb] = np.nan
            insul[rp] = iv
            diag_ins[c] = {"n_records": int(len(starts)), "n_finite_records": int(ok.sum()),
                           "n_csv_rows_valid": int(np.isfinite(iv).sum())}
        extra["hic_insul50"] = insul
        extra["hic_insul50_valid"] = np.isfinite(insul)
        extra_meta_insul = {"bw": BW_INSUL, "accession": "4DNFIUK3UVZX", "per_chrom": diag_ins}
        log(f"insul50: finite rows {int(np.isfinite(insul).sum())}/{n_rows}")
    except Exception as e:  # noqa
        log(f"insul50 FAILED: {type(e).__name__}: {e}")
        extra_meta_insul = {"error": f"{type(e).__name__}: {e}"}
        all_chroms_bw_ok = False

    h.close()

    # ------------------------------------------------------------------ fill + write
    feat = pd.DataFrame({"chrom": df["chrom"].to_numpy(), "date": df["date"].to_numpy()})
    feat["hic_eig100"] = np.where(valid_eig100, hic_eig100, 0.0)
    feat["hic_eig100_valid"] = valid_eig100.astype(int)
    feat["hic_locoe50"] = np.where(valid_locoe, hic_locoe50, 0.0)
    feat["hic_locoe50_valid"] = valid_locoe.astype(int)
    if "hic_eig250" in extra:
        feat["hic_eig250"] = np.where(extra["hic_eig250_valid"], extra["hic_eig250"], 0.0)
        feat["hic_eig250_valid"] = extra["hic_eig250_valid"].astype(int)
    if "hic_insul50" in extra:
        feat["hic_insul50"] = np.where(extra["hic_insul50_valid"], extra["hic_insul50"], 0.0)
        feat["hic_insul50_valid"] = extra["hic_insul50_valid"].astype(int)
    feat.to_csv(OUT_FEAT, index=False)
    log(f"wrote {OUT_FEAT} ({len(feat)} rows)")

    # ---- augmented CSV: exact copy of repo CSV + new columns appended at the end ----
    # Built as raw text: every repo CSV line is copied byte-for-byte and the new columns are
    # appended, so all original fields (incl. target_*) are literally identical. (Round-tripping
    # through pandas can re-format the last digit of a float even when it parses to the same
    # float64 in 86 rows of H1_genomic.csv.)
    aug_vals = {"HiC": np.where(valid_eig100, hic_eig100, 0.0),
                "HiC_locoe50": np.where(valid_locoe, hic_locoe50, 0.0)}
    new_cols = ["HiC", "HiC_locoe50"]
    if "hic_eig250" in extra:
        aug_vals["HiC_eig250"] = np.where(extra["hic_eig250_valid"], extra["hic_eig250"], 0.0)
        new_cols.append("HiC_eig250")
    if "hic_insul50" in extra:
        aug_vals["HiC_insul50"] = np.where(extra["hic_insul50_valid"], extra["hic_insul50"], 0.0)
        new_cols.append("HiC_insul50")
    with open(CSV) as fin_, open(OUT_AUG, "w") as fout_:
        header = fin_.readline().rstrip("\n").rstrip("\r")
        fout_.write(header + "," + ",".join(new_cols) + "\n")
        n_written = 0
        for line in fin_:
            line = line.rstrip("\r\n")
            if not line:
                continue
            vals = ",".join(repr(float(aug_vals[c][n_written])) for c in new_cols)
            fout_.write(line + "," + vals + "\n")
            n_written += 1
    assert n_written == n_rows, (n_written, n_rows)
    log(f"wrote {OUT_AUG} ({n_written} rows, appended cols: {new_cols})")

    # ------------------------------------------------------------------ QC
    def col_stats(x, mask=None):
        x = np.asarray(x, float)
        if mask is not None:
            x = x[np.asarray(mask, bool)]
        x = x[np.isfinite(x)]
        if len(x) == 0:
            return {"n": 0}
        return {"n": int(len(x)), "mean": float(x.mean()), "std": float(x.std(ddof=0)),
                "min": float(x.min()), "max": float(x.max()),
                "p1": float(np.percentile(x, 1)), "p99": float(np.percentile(x, 99)),
                "median": float(np.median(x))}

    def corr_report(v, mask):
        """per-chrom + genome-wide Pearson/Spearman of valid values against 2-stage & gene_density."""
        out = {"genome_wide": {}, "per_chrom": {}}
        fin = np.isfinite(v) & mask
        out["genome_wide"]["pearson_2stage"] = pearson(v[fin], ts_all[fin])
        out["genome_wide"]["spearman_2stage"] = spearman(v[fin], ts_all[fin])
        out["genome_wide"]["pearson_gene_density"] = pearson(v[fin], gd_all[fin])
        out["genome_wide"]["spearman_gene_density"] = spearman(v[fin], gd_all[fin])
        out["genome_wide"]["n_rows"] = int(fin.sum())
        for c in CHROMS:
            rp = row_pos[c]
            m = np.isfinite(v[rp]) & mask[rp]
            out["per_chrom"][c] = {
                "n_rows": int(m.sum()),
                "pearson_2stage": pearson(v[rp][m], ts_all[rp][m]),
                "spearman_2stage": spearman(v[rp][m], ts_all[rp][m]),
                "pearson_gene_density": pearson(v[rp][m], gd_all[rp][m]),
                "spearman_gene_density": spearman(v[rp][m], gd_all[rp][m]),
            }
        return out

    qc = {
        "generated": time.strftime("%Y-%m-%d %H:%M:%S"),
        "cell_line": "H1",
        "inputs": {
            "mcool": MCOOL, "accession": "4DNFI82R42AD", "experiment_set": "4DNESX75DD7R",
            "genome_assembly": "GRCh38", "size_bytes": os.path.getsize(MCOOL),
            "md5_expected": "2ef8497e29532d31df16a787b13e9d0e",
            "bw_compartments": BW_COMP, "bw_insulation": BW_INSUL,
            "repo_csv": CSV,
        },
        "parameters": {"ignore_diags": IGNORE_DIAGS, "coverage_frac": COV_FRAC,
                       "locoe_max_d": LOCOE_MAX_D, "locoe_floor": LOCOE_FLOOR,
                       "sign_fallback_abs_r": SIGN_FALLBACK_ABS_R},
        "resolutions_info": res_info,
        "z_scores": zinfo,
        "hic_eig100": {
            "per_chrom": orient_rec,
            "valid_rows": int(valid_eig100.sum()),
            "masked_rows": int((~valid_eig100).sum()),
            "masked_rows_per_chrom": {c: int((~valid_eig100[row_pos[c]]).sum()) for c in CHROMS},
            "valid_100kb_bins_total": int(sum(eig100_diag[c].get("n_valid_bins", 0) for c in CHROMS)),
            "eig100_per_chrom_detail": eig100_diag,
            "stats_valid_rows": col_stats(hic_eig100, valid_eig100),
            "stats_all_rows_after_fill": col_stats(np.where(valid_eig100, hic_eig100, 0.0)),
        },
        "hic_locoe50": {
            "per_chrom": locoe_diag,
            "valid_rows": int(valid_locoe.sum()),
            "masked_rows": int((~valid_locoe).sum()),
            "masked_rows_per_chrom": {c: int((~valid_locoe[row_pos[c]]).sum()) for c in CHROMS},
            "stats_valid_rows": col_stats(hic_locoe50, valid_locoe),
            "stats_all_rows_after_fill": col_stats(np.where(valid_locoe, hic_locoe50, 0.0)),
        },
        "csv_bin_check_50kb": bin_check,
        "bin_check_all_present_50kb": bool(all(v["all_present_50kb"] for v in bin_check.values())),
        "bigwig": {"eig250": extra_meta_eig250, "insul50": extra_meta_insul},
        "correlations_with_inputs": {},
        "runtime_sec": None,
    }
    qc["correlations_with_inputs"]["hic_eig100"] = corr_report(np.where(valid_eig100, hic_eig100, 0.0), valid_eig100)
    qc["correlations_with_inputs"]["hic_locoe50"] = corr_report(np.where(valid_locoe, hic_locoe50, 0.0), valid_locoe)
    if "hic_eig250" in extra:
        qc["correlations_with_inputs"]["hic_eig250"] = corr_report(
            np.where(extra["hic_eig250_valid"], extra["hic_eig250"], 0.0), extra["hic_eig250_valid"])
    if "hic_insul50" in extra:
        qc["correlations_with_inputs"]["hic_insul50"] = corr_report(
            np.where(extra["hic_insul50_valid"], extra["hic_insul50"], 0.0), extra["hic_insul50_valid"])
    qc["runtime_sec"] = float(time.time() - t_start)

    with open(OUT_QC, "w") as fh:
        json.dump(qc, fh, indent=1, default=lambda o: float(o) if isinstance(o, (np.floating,)) else str(o))
    with open(OUT_EIG100, "w") as fh:
        json.dump({"eig100_diag": eig100_diag, "orient": orient_rec, "z": zinfo}, fh, indent=1,
                  default=lambda o: float(o) if isinstance(o, (np.floating,)) else str(o))
    log(f"wrote {OUT_QC}, {OUT_EIG100}; runtime {qc['runtime_sec']:.1f}s")


if __name__ == "__main__":
    main()
