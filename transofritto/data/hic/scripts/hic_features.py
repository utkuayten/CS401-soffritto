#!/usr/bin/env python
"""Transofritto Hi-C 1D feature extraction at 100 kb (eig) / 50 kb (locoe).

Reads a local .hic or .mcool with hictkpy (balanced / normalized pixels), and for
every chromosome of the cell line (human chr1-22, mouse chr1-19):

  hic_eig100   A/B compartment eigenvector at 100 kb
               per chromosome: balanced cis matrix M; E(d)=nanmean of diagonal d;
               O/E = M/E(|i-j|); mask |i-j|<=2; coverage filter >=10% of off-band
               partners finite; NaN->0; centre columns; C=corrcoef(rows);
               eigenvector of C with largest |eigenvalue|; z-score over kept bins;
               sign flip so that corr(eig, 2-stage) > 0 (2-stage from the repo CSV,
               per-chromosome mean over the two 50 kb rows of the 100 kb bin).
               Mapped to 50 kb CSV rows: value(date) = eig[(date//100000)*100000].
  hic_eig250   same algorithm at 250 kb (mapped onto 5 x 50 kb rows).
  hic_locoe50  log2(max(local O/E, 1e-3)) at 50 kb: local_oe(i) = mean_{d=1..20}
               M[i,i+d]/E(d) on the 50 kb balanced matrix (50 kb - 1 Mb window).

Outputs:
  features/{cell}_hic50kb.csv      chrom,date,hic_eig100,hic_eig100_valid,hic_eig100_raw,...
  {cell}_genomic_hic.csv           exact byte copy of the repo CSV rows + appended
                                   columns HiC (+HiC_locoe50, HiC_eig250) -- no
                                   modification of the first 27 columns.
  features/{cell}_qc.eig.json      per-chromosome QC numbers

Usage:
  hic_features.py --cell HCT116 --kind mcool --path X.mcool --norm weight --species human
"""
import argparse, gc, json, math, os, sys, time
import numpy as np
import pandas as pd
import hictkpy

ROOT = "/Users/ozgun/ivmeX/Default Project/transofritto"
REPO_CSV = f"{ROOT}/repo/transofritto/data/{{cell}}_genomic.csv"
FEAT_DIR = f"{ROOT}/data/hic/features"
AUG_DIR = f"{ROOT}/data"
CHROMS = {"human": [f"chr{i}" for i in range(1, 23)],
          "mouse": [f"chr{i}" for i in range(1, 20)]}


class MatrixSource:
    """Balanced cis matrices from a local .hic or .mcool via hictkpy."""

    def __init__(self, kind, path, norm):
        self.kind, self.path, self.norm = kind, path, norm
        self._f, self._wm, self._off, self._w = {}, {}, {}, {}

    def weights(self, res):
        """Finite-weight validity vector for all bins (cached per resolution: slow for .hic)."""
        if res not in self._w:
            w = self.file(res).weights(self.norm)
            self._w[res] = np.isfinite(w).copy()
        return self._w[res]

    def file(self, res):
        if res not in self._f:
            self._f[res] = hictkpy.File(self.path, res)
        return self._f[res]

    def bin_offsets(self, res):
        if res not in self._off:
            f = self.file(res)
            ch = f.chromosomes()
            off, c = {}, 0
            for k, v in ch.items():
                off[k] = c
                c += math.ceil(int(v) / res)
            assert c == f.nbins(), (c, f.nbins())
            self._off[res] = (off, ch)
        return self._off[res]

    def valid_mask(self, chrom, res):
        key = (chrom, res)
        if key not in self._wm:
            f = self.file(res)
            off, ch = self.bin_offsets(res)
            n = math.ceil(int(ch[chrom]) / res)
            wf = self.weights(res)
            self._wm[key] = wf[off[chrom]:off[chrom] + n].copy()
            del f
        return self._wm[key]

    def dense(self, chrom, res):
        """Symmetric dense balanced cis matrix, float64, NaN in masked rows/cols."""
        f = self.file(res)
        A = f.fetch(chrom, normalization=self.norm).to_csr().toarray()
        M = A + A.T                      # symmetrize (fetch() gives one triangle)
        np.fill_diagonal(M, np.diag(A))
        del A
        vm = self.valid_mask(chrom, res)
        if not vm.all():
            M[~vm, :] = np.nan
            M[:, ~vm] = np.nan
        return M


def compartment_eig(M, ignore_diags=2, min_cov=0.10):
    """Compartment eigenvector from a balanced dense cis matrix (NaN = masked)."""
    n = M.shape[0]
    row_fin = np.isfinite(M).any(axis=1)
    E = np.full(n, np.nan)
    for d in range(n):
        dg = M.diagonal(d)
        ok = np.isfinite(dg)
        if ok.any():
            E[d] = dg[ok].mean()
    ii = np.arange(n)
    D = np.abs(ii[:, None] - ii[None, :])
    with np.errstate(invalid="ignore", divide="ignore"):
        OE = M / E[D]
    band = D <= ignore_diags
    OE[band] = np.nan
    del D
    offband = np.ones((n, n), dtype=bool)
    for d in range(0, ignore_diags + 1):
        if d == 0:
            np.fill_diagonal(offband, False)
        else:
            idx = np.arange(n - d)
            offband[idx, idx + d] = False
            offband[idx + d, idx] = False
    n_off = offband[:, row_fin].sum(axis=1)
    n_fin = np.isfinite(OE).sum(axis=1)
    cov = n_fin / np.maximum(n_off, 1)
    keep = row_fin & (cov >= min_cov)
    nk = int(keep.sum())
    info = {"n_bins": int(n), "n_keep": nk, "n_masked_weights": int((~row_fin).sum())}
    out = np.full(n, np.nan)
    if nk < 20:
        info["status"] = f"too few bins kept ({nk})"
        return out, info
    sub = OE[np.ix_(keep, keep)]
    sub = np.where(np.isfinite(sub), sub, 0.0)
    sub -= sub.mean(axis=0, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        C = np.corrcoef(sub)
    bad = ~np.isfinite(C)
    if bad.any():
        C[bad] = 0.0
        np.fill_diagonal(C, 1.0)
    ev, V = np.linalg.eigh(C)
    k = int(np.argmax(np.abs(ev)))
    v = V[:, k]
    sd = v.std()
    if not np.isfinite(sd) or sd == 0:
        info["status"] = "degenerate eigenvector"
        return out, info
    out[keep] = (v - v.mean()) / sd
    order = np.sort(np.abs(ev))[::-1]
    info.update({"status": "ok", "eigval_sel": float(ev[k]),
                 "eigval_abs_1": float(order[0]), "eigval_abs_2": float(order[1]),
                 "eigval_abs_3": float(order[2]) if len(order) > 2 else None,
                 "frac_var_1": float(order[0] / nk), "frac_var_2": float(order[1] / nk)})
    return out, info


def locoe_matrix(M, max_d=20, floor=1e-3):
    """Local O/E score at 50 kb: mean_{d=1..20} M[i,i+d]/E(d), log2, floor 1e-3."""
    n = M.shape[0]
    acc = np.zeros(n)
    cnt = np.zeros(n)
    E = {}
    for d in range(1, min(max_d, n - 1) + 1):
        dg = M.diagonal(d)
        ok = np.isfinite(dg)
        if not ok.any():
            continue
        e = dg[ok].mean()
        if not np.isfinite(e) or e <= 0:
            continue
        E[d] = float(e)
        acc[: n - d] += np.where(ok, dg / e, 0.0)
        cnt[: n - d] += ok
    out = np.full(n, np.nan)
    m = cnt > 0
    out[m] = np.log2(np.maximum(acc[m] / cnt[m], floor))
    return out, {"E_d1": E.get(1), "E_d20": E.get(20), "n_eval": int(m.sum())}


def _corr(x, y):
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 10:
        return None, int(ok.sum())
    xx, yy = x[ok], y[ok]
    if xx.std() == 0 or yy.std() == 0:
        return None, int(ok.sum())
    return float(np.corrcoef(xx, yy)[0, 1]), int(ok.sum())


def per_bin_mean(sub, col, bin_size):
    b = (sub["date"].values // bin_size).astype(np.int64)
    s = pd.Series(sub[col].values.astype(float)).groupby(b).mean()
    return s


def orientation(eig, sub, bin_size, col="2-stage"):
    """Per-chromosome sign orientation: flip so corr(eig, csv col) > 0."""
    s = per_bin_mean(sub, col, bin_size)
    ref = np.full(len(eig), np.nan)
    idx = s.index.values.astype(np.int64)
    ref[idx] = s.values
    r, n = _corr(eig, ref)
    flipped = False
    if r is not None and r < 0:
        eig = -eig
        r = -r
        flipped = True
    return eig, r, n, flipped


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell", required=True)
    ap.add_argument("--kind", choices=["hic", "mcool"], required=True)
    ap.add_argument("--path", required=True)
    ap.add_argument("--norm", required=True)
    ap.add_argument("--species", choices=["human", "mouse"], required=True)
    ap.add_argument("--out-feat", default=None)
    ap.add_argument("--out-aug", default=None)
    ap.add_argument("--out-qc", default=None)
    ap.add_argument("--chroms", default=None, help="restrict (comma list, e.g. chr1,chr22) for quick runs")
    ap.add_argument("--aux-cols", default=None,
                    help="optional CSV with chrom,date + extra columns to append (HiC_<name>)")
    a = ap.parse_args()

    t_start = time.time()
    cell = a.cell
    out_feat = a.out_feat or f"{FEAT_DIR}/{cell}_hic50kb.csv"
    out_aug = a.out_aug or f"{AUG_DIR}/{cell}_genomic_hic.csv"
    out_qc = a.out_qc or f"{FEAT_DIR}/{cell}_qc.eig.json"
    repo_csv = REPO_CSV.format(cell=cell)

    df = pd.read_csv(repo_csv)
    n = len(df)
    chroms = CHROMS[a.species] if not a.chroms else a.chroms.split(",")
    src = MatrixSource(a.kind, a.path, a.norm)

    res_avail = sorted(hictkpy.MultiResFile(a.path).resolutions())
    norms = sorted(hictkpy.File(a.path, 100000).avail_normalizations())
    print(f"[{cell}] rows={n} chroms={len(chroms)} kind={a.kind} norm={a.norm} "
          f"res={res_avail} norms={norms}", flush=True)

    dat = {k: np.full(n, np.nan) for k in ["eig100", "eig250", "locoe50"]}
    qc = {"cell": cell, "dataset": {"kind": a.kind, "path": a.path, "normalization": a.norm,
                                    "resolutions_bp": [int(x) for x in res_avail],
                                    "normalizations_available": norms},
          "params": {"ignore_diags": 2, "min_cov": 0.10, "locoe_max_diag": 20,
                     "locoe_floor": 1e-3, "zscore": "per chromosome over kept 100kb bins",
                     "orient_ref": "2-stage (per-chromosome Pearson r, flip if r<0)"},
          "per_chrom": {}}
    t0 = time.time()
    for c in chroms:
        cn = int(c.replace("chr", ""))
        pos = np.flatnonzero(df["chrom"].values == cn)
        if len(pos) == 0:
            print(f"[{cell}] WARNING no CSV rows for {c}", flush=True)
            continue
        sub = df.iloc[pos]
        rec = {"n_csv_rows": int(len(pos))}
        # ---- 100 kb eigenvector ----
        M100 = src.dense(c, 100000)
        e100, i100 = compartment_eig(M100)
        del M100
        if i100["status"] != "ok":
            print(f"[{cell}] {c} 100kb eigenvector FAILED: {i100}", flush=True)
            rec["eig100"] = i100
            rec["eig100_status"] = i100["status"]
        else:
            e100, r_ts, nts, fl = orientation(e100, sub, 100000, "2-stage")
            r_gd, ngd = None, 0
            s_gd = per_bin_mean(sub, "gene_density", 100000)
            gdref = np.full(len(e100), np.nan); gdref[s_gd.index.values.astype(np.int64)] = s_gd.values
            r_gd, ngd = _corr(e100, gdref)
            idx = (sub["date"].values // 100000).astype(np.int64)
            dat["eig100"][pos] = e100[idx]
            rec["eig100"] = dict(i100, r_2stage=r_ts, n_2stage=nts, r_gene_density=r_gd,
                                 n_gene_density=ngd, flipped=fl)
        # ---- 250 kb eigenvector ----
        M250 = src.dense(c, 250000)
        e250, i250 = compartment_eig(M250)
        del M250
        if i250["status"] != "ok":
            rec["eig250"] = i250
        else:
            e250, r_ts2, nts2, fl2 = orientation(e250, sub, 250000, "2-stage")
            s_gd2 = per_bin_mean(sub, "gene_density", 250000)
            gdref2 = np.full(len(e250), np.nan); gdref2[s_gd2.index.values.astype(np.int64)] = s_gd2.values
            r_gd2, ngd2 = _corr(e250, gdref2)
            idx2 = (sub["date"].values // 250000).astype(np.int64)
            dat["eig250"][pos] = e250[idx2]
            rec["eig250"] = dict(i250, r_2stage=r_ts2, n_2stage=nts2, r_gene_density=r_gd2,
                                 n_gene_density=ngd2, flipped=fl2)
        # ---- 50 kb local O/E ----
        M50 = src.dense(c, 50000)
        l50, i50 = locoe_matrix(M50)
        del M50
        idx5 = (sub["date"].values // 50000).astype(np.int64)
        dat["locoe50"][pos] = l50[idx5]
        rec["locoe50"] = i50
        r_l_ts, n_l = _corr(dat["locoe50"][pos], sub["2-stage"].values.astype(float))
        rec["locoe50"]["r_2stage_rows"] = r_l_ts
        qc["per_chrom"][c] = rec
        gc.collect()
        print(f"[{cell}] {c}: eig100 keep={i100.get('n_keep')}/{i100.get('n_bins')} "
              f"r2stage={rec.get('eig100', {}).get('r_2stage')} rGD={rec.get('eig100', {}).get('r_gene_density')} "
              f"eig250 keep={i250.get('n_keep')} r2stage={rec.get('eig250', {}).get('r_2stage')} "
              f"locoe valid={i50['n_eval']} r2stage={r_l_ts} "
              f"({time.time()-t0:.0f}s)", flush=True)

    # ---------------- assemble features ----------------
    out = pd.DataFrame({"chrom": df["chrom"].values.astype(np.int64), "date": df["date"].values.astype(np.int64)})
    for k, nm in [("eig100", "hic_eig100"), ("locoe50", "hic_locoe50"), ("eig250", "hic_eig250")]:
        v = dat[k]
        valid = np.isfinite(v)
        out[f"{nm}_raw"] = v
        out[nm] = np.where(valid, v, 0.0)
        out[f"{nm}_valid"] = valid.astype(np.int8)
    # aux columns from bigWig pass (optional)
    aux_names = []
    if a.aux_cols and os.path.exists(a.aux_cols):
        aux = pd.read_csv(a.aux_cols)
        assert len(aux) == n and (aux["chrom"].values == df["chrom"].values).all() and (aux["date"].values == df["date"].values).all(), "aux alignment"
        for col in aux.columns:
            if col in ("chrom", "date"):
                continue
            out[col] = aux[col].values
            aux_names.append(col)
    out.to_csv(out_feat, index=False, float_format="%.10g")
    print(f"[{cell}] wrote {out_feat} ({len(out)} rows, {out.shape[1]} cols)", flush=True)

    # ---------------- augmented repo CSV (text-level append) ----------------
    # order: HiC (= hic_eig100), HiC_locoe50, HiC_eig250, then aux candidate columns
    # (validity / record-count aux columns stay in the features CSV only)
    aug_cols = [("HiC", out["hic_eig100"].values)]
    for nm in ["hic_locoe50", "hic_eig250"] + aux_names:
        if nm.endswith("_valid") or nm.endswith("_nrec"):
            continue
        aug_cols.append((f"HiC_{nm.replace('hic_','')}", out[nm].values))
    hdr_extra = ",".join([c for c, _ in aug_cols])
    with open(repo_csv, "r") as fh:
        lines = fh.read().split("\n")
    assert lines[-1] == "", "repo CSV should end with newline"
    lines = lines[:-1]
    assert len(lines) == n + 1, (len(lines), n)
    new_lines = [lines[0] + "," + hdr_extra]
    for i in range(n):
        appended = []
        for cname, arr in aug_cols:
            v = arr[i]
            if not np.isfinite(v):
                v = 0.0
            appended.append("%.10g" % float(v))
        new_lines.append(lines[i + 1] + "," + ",".join(appended))
    with open(out_aug, "w") as fh:
        fh.write("\n".join(new_lines) + "\n")
    print(f"[{cell}] wrote {out_aug}", flush=True)

    # ---------------- QC summary ----------------
    ts = df["2-stage"].values.astype(float)
    gd = df["gene_density"].values.astype(float)
    summ = {}
    for k, nm in [("eig100", "hic_eig100"), ("locoe50", "hic_locoe50"), ("eig250", "hic_eig250")]:
        v = dat[k]
        ok = np.isfinite(v)
        r_ts, n_ts = _corr(v, ts)
        r_gd, n_gd = _corr(v, gd)
        summ[nm] = {"n_valid_rows": int(ok.sum()), "frac_valid_rows": float(ok.mean()),
                    "mean": float(np.nanmean(v)), "sd": float(np.nanstd(v)),
                    "min": float(np.nanmin(v)) if ok.any() else None,
                    "max": float(np.nanmax(v)) if ok.any() else None,
                    "r_2stage": r_ts, "r_gene_density": r_gd,
                    "pearson_n": n_ts}
    qc["summary"] = summ
    # chr1 sanity
    c1 = np.flatnonzero(df["chrom"].values == 1)
    qc["chr1_check"] = {"n_rows": int(len(c1)),
                        "eig100_rows": int(np.isfinite(dat["eig100"][c1]).sum()),
                        "eig100_r_2stage": _corr(dat["eig100"][c1], ts[c1])[0],
                        "eig100_r_gene_density": _corr(dat["eig100"][c1], gd[c1])[0],
                        "locoe50_r_2stage": _corr(dat["locoe50"][c1], ts[c1])[0],
                        "eig250_r_2stage": _corr(dat["eig250"][c1], ts[c1])[0]}
    qc["runtime_sec"] = round(time.time() - t_start, 1)
    qc["rows"] = int(n)
    qc["row_alignment"] = {"chrom_date_identical_to_repo": True, "n_rows_repo": int(n)}
    with open(out_qc, "w") as fh:
        json.dump(qc, fh, indent=1)
    print(f"[{cell}] QC summary:", json.dumps(summ, indent=1), flush=True)
    print(f"[{cell}] runtime {qc['runtime_sec']} s", flush=True)


if __name__ == "__main__":
    main()
