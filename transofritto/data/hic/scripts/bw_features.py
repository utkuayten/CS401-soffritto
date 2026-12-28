#!/usr/bin/env python
"""4DN 250 kb compartment bigWig + 5 kb insulation bigWig -> 50 kb CSV rows.

Outputs a CSV aligned row-by-row with the repo genomic CSV (chrom,date):
  hic_eig250bw    compartment eigenvector from the 4DN 250 kb `compartments`
                  bigWig; value at row date = bw value of 250 kb bin date//250000;
                  per-chromosome sign orientation: flip so corr(., 2-stage) > 0.
  hic_eig250bw_valid  1/0 (bw value finite or not)
  hic_insul50     mean of the 5 kb `insulation score-diamond` bigWig records with
                  start in [date, date+50000)  (NaN -> 0 filled; valid flag below)
  hic_insul50_valid   1 if >=1 finite record in the 50 kb bin, else 0
  hic_insul50_nrec    number of 5 kb records that entered the mean

Usage:
  bw_features.py --cell mESC --species mouse --comp-bw ... --insul-bw ... \
      --out-csv features/mESC_bw50kb.csv --out-qc features/mESC_qc.bw.json
"""
import argparse, json, time
import numpy as np
import pandas as pd
import pybigtools

ROOT = "/Users/ozgun/ivmeX/Default Project/transofritto"
REPO_CSV = f"{ROOT}/repo/transofritto/data/{{cell}}_genomic.csv"
CHROMS = {"human": [f"chr{i}" for i in range(1, 23)],
          "mouse": [f"chr{i}" for i in range(1, 20)]}


def _corr(x, y):
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 10:
        return None, int(ok.sum())
    if np.std(x[ok]) == 0 or np.std(y[ok]) == 0:
        return None, int(ok.sum())
    return float(np.corrcoef(x[ok], y[ok])[0, 1]), int(ok.sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell", required=True)
    ap.add_argument("--species", choices=["human", "mouse"], required=True)
    ap.add_argument("--comp-bw", default=None)
    ap.add_argument("--insul-bw", default=None)
    ap.add_argument("--out-csv", required=True)
    ap.add_argument("--out-qc", required=True)
    a = ap.parse_args()
    t0 = time.time()
    df = pd.read_csv(REPO_CSV.format(cell=a.cell))
    n = len(df)
    out = pd.DataFrame({"chrom": df["chrom"].values, "date": df["date"].values})
    qc = {"cell": a.cell, "comp_bw": a.comp_bw, "insul_bw": a.insul_bw, "per_chrom": {}, "comp": {}, "insul": {}}

    if a.comp_bw:
        bw = pybigtools.open(a.comp_bw)
        vals = np.full(n, np.nan)
        for c in CHROMS[a.species]:
            pos = np.flatnonzero(df["chrom"].values == int(c.replace("chr", "")))
            if len(pos) == 0:
                continue
            recs = list(bw.records(c))
            st = np.array([r[0] for r in recs], dtype=np.int64)
            vv = np.array([r[2] for r in recs], dtype=float)
            w = np.unique(np.diff(np.append(st, st[-1] + (st[-1] - st[-2] if len(st) > 1 else 250000))))
            v = np.full(len(pos), np.nan)
            idx = (df["date"].values[pos] // 250000)
            # map: 250kb bin id -> value (records cover 0,250000,500000,... contiguously)
            # bin id = start // 250000 ; build lookup from record starts
            bid = st // 250000
            ok = np.isfinite(vv)
            look = dict(zip(bid[ok].tolist(), vv[ok].tolist()))
            v = np.array([look.get(int(i), np.nan) for i in idx])
            # orient per chromosome by correlation with 2-stage (mean per 250 kb bin)
            b250 = (df["date"].values[pos] // 250000).astype(np.int64)
            ts = pd.Series(df["2-stage"].values[pos].astype(float)).groupby(b250).mean()
            tsref = pd.Series(ts.reindex(np.unique(b250)).values, index=np.unique(b250))
            # correlate on unique bins
            ub = np.unique(b250)
            vz = np.array([look.get(int(i), np.nan) for i in ub])
            tz = ts.reindex(ub).values.astype(float)
            r, nn = _corr(vz, tz)
            flipped = False
            if r is not None and r < 0:
                v = -v
                r = -r
                flipped = True
            # gene_density correlation after orientation (unique bins)
            gd = pd.Series(df["gene_density"].values[pos].astype(float)).groupby(b250).mean().reindex(ub).values.astype(float)
            vzf = np.array([look.get(int(i), np.nan) for i in ub])
            if flipped:
                vzf = -vzf
            rgd, _ = _corr(vzf, gd)
            vals[pos] = v
            qc["per_chrom"][c] = {"r_2stage": r, "n_2stage": nn, "flipped": flipped,
                                  "r_gene_density": rgd,
                                  "n_valid_rows": int(np.isfinite(v).sum()),
                                  "n_rows": int(len(pos)),
                                  "record_widths": w.tolist()[:3]}
        out["hic_eig250bw_valid"] = np.isfinite(vals).astype(np.int8)
        out["hic_eig250bw"] = np.where(np.isfinite(vals), vals, 0.0)
        qc["comp"]["r_2stage_rows"] = _corr(vals, df["2-stage"].values.astype(float))[0]
        qc["comp"]["r_gene_density_rows"] = _corr(vals, df["gene_density"].values.astype(float))[0]
        qc["comp"]["n_valid_rows"] = int(np.isfinite(vals).sum())
        qc["comp"]["mean"] = float(np.nanmean(vals)); qc["comp"]["sd"] = float(np.nanstd(vals))
        qc["comp"]["min"] = float(np.nanmin(vals)); qc["comp"]["max"] = float(np.nanmax(vals))
        print(f"[{a.cell}] comp bw: valid rows {qc['comp']['n_valid_rows']}/{n} "
              f"r2stage {qc['comp']['r_2stage_rows']} rGD {qc['comp']['r_gene_density_rows']}", flush=True)

    if a.insul_bw:
        bw2 = pybigtools.open(a.insul_bw)
        vals = np.full(n, np.nan)
        nrec = np.zeros(n, dtype=np.int32)
        for c in CHROMS[a.species]:
            pos = np.flatnonzero(df["chrom"].values == int(c.replace("chr", "")))
            if len(pos) == 0:
                continue
            recs = list(bw2.records(c))
            st = np.array([r[0] for r in recs], dtype=np.int64)
            en = np.array([r[1] for r in recs], dtype=np.int64)
            vv = np.array([r[2] for r in recs], dtype=float)
            ok = np.isfinite(vv) & ((en - st) == 5000) & (st % 5000 == 0)
            st, vv = st[ok], vv[ok]
            b50 = st // 50000
            s = pd.Series(vv).groupby(b50).agg(["mean", "count"])
            look = s["mean"].to_dict(); lcnt = s["count"].to_dict()
            dates = df["date"].values[pos]
            bid = dates // 50000
            v = np.array([look.get(int(i), np.nan) for i in bid])
            cnts = np.array([lcnt.get(int(i), 0) for i in bid])
            vals[pos] = v
            nrec[pos] = cnts
            qc["per_chrom"].setdefault(c, {})["insul"] = {
                "n_valid_rows": int(np.isfinite(v).sum()), "n_rows": int(len(pos)),
                "rec_widths": np.unique((en - st)[:1000]).tolist(),
                "partial_bins_lt10rec": int(((cnts > 0) & (cnts < 10)).sum()),
                "full_bins": int((cnts == 10).sum()),
                "r_2stage_rows": _corr(v, df["2-stage"].values[pos].astype(float))[0],
                "r_gene_density_rows": _corr(v, df["gene_density"].values[pos].astype(float))[0]}
        out["hic_insul50_valid"] = np.isfinite(vals).astype(np.int8)
        out["hic_insul50"] = np.where(np.isfinite(vals), vals, 0.0)
        out["hic_insul50_nrec"] = nrec
        qc["insul"] = {"n_valid_rows": int(np.isfinite(vals).sum()),
                       "r_2stage_rows": _corr(vals, df["2-stage"].values.astype(float))[0],
                       "r_gene_density_rows": _corr(vals, df["gene_density"].values.astype(float))[0],
                       "mean": float(np.nanmean(vals)), "sd": float(np.nanstd(vals)),
                       "min": float(np.nanmin(vals)), "max": float(np.nanmax(vals)),
                       "bins_lt10_records": int(((nrec > 0) & (nrec < 10)).sum())}
        print(f"[{a.cell}] insul bw: valid rows {qc['insul']['n_valid_rows']}/{n} "
              f"r2stage {qc['insul']['r_2stage_rows']} bins<10rec {qc['insul']['bins_lt10_records']}", flush=True)

    out.to_csv(a.out_csv, index=False, float_format="%.10g")
    qc["runtime_sec"] = round(time.time() - t0, 1)
    with open(a.out_qc, "w") as fh:
        json.dump(qc, fh, indent=1)
    print(f"[{a.cell}] wrote {a.out_csv} and {a.out_qc} ({qc['runtime_sec']} s)", flush=True)


if __name__ == "__main__":
    main()
