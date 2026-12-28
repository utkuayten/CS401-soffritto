#!/usr/bin/env python
"""Round-1 verification: CSV <-> BED bin alignment and genome-build sanity check.

Reads (read-only):
  - transofritto/repo/transofritto/data/{cell}_genomic.csv       (only chrom, date)
  - /Users/ozgun/Downloads/Soffritto-main 2/data/bin_coordinates/{cell}_chr*.bed
Writes:
  - transofritto/data/hic/bin_verification.json
"""
import json, os
import numpy as np
import pandas as pd

ROOT = "/Users/ozgun/ivmeX/Default Project/transofritto"
CSV_DIR = f"{ROOT}/repo/transofritto/data"
BED_DIR = "/Users/ozgun/Downloads/Soffritto-main 2/data/bin_coordinates"
OUT = f"{ROOT}/data/hic/bin_verification.json"
CELLS = ["H1", "H9", "HCT116", "mESC", "mNPC"]
# reference chromosome sizes (from the primary 4DN mcool files, see primary_probe.json)
CHROM_SIZES = {
    "human": {"1": 248956422, "22": 50818468, "19": 58617616},
    "mouse": {"1": 195471971, "19": 61431566},
}


def load_bed(cell):
    rows = []
    for f in sorted(os.listdir(BED_DIR)):
        if f.startswith(cell + "_chr") and f.endswith(".bed"):
            chrom = f[len(cell) + 1:-4].replace("chr", "")
            d = pd.read_csv(os.path.join(BED_DIR, f), sep="\t", header=None, names=["c", "start", "end"])
            rows.append(pd.DataFrame({"chrom": chrom, "start": d["start"].astype(np.int64), "end": d["end"].astype(np.int64)}))
    return pd.concat(rows, ignore_index=True)


def main():
    out = {}
    for cell in CELLS:
        bed = load_bed(cell)
        csv = pd.read_csv(f"{CSV_DIR}/{cell}_genomic.csv", usecols=["chrom", "date"])
        csv["chrom"] = csv["chrom"].astype(str)
        per = {}
        ok_order = True
        for ch in sorted(csv["chrom"].unique(), key=lambda x: int(x)):
            a = bed.loc[bed.chrom == ch, "start"].to_numpy()
            e = bed.loc[bed.chrom == ch, "end"].to_numpy()
            b = csv.loc[csv["chrom"] == ch, "date"].to_numpy()
            eq = (len(a) == len(b)) and bool(np.array_equal(a, b))
            ok_order &= eq
            per[ch] = {"n_bed": int(len(a)), "n_csv": int(len(b)), "csv_date_equals_bed_start": bool(eq),
                       "first_bin": [int(a[0]), int(e[0])], "last_bin": [int(a[-1]), int(e[-1])]}
        spec = "human" if cell in ("H1", "H9", "HCT116") else "mouse"
        ref = CHROM_SIZES[spec]
        max_end = {ch: int(bed.loc[bed.chrom == ch, "end"].max()) for ch in ref if ch in per}
        out[cell] = {
            "species": spec,
            "n_bed_rows": int(len(bed)),
            "n_csv_rows": int(len(csv)),
            "all_bins_width_50kb": bool(((bed["end"] - bed["start"]) == 50000).all()),
            "all_bins_start_multiple_of_50kb": bool((bed["start"] % 50000 == 0).all()),
            "csv_date_equals_bed_start_all_chroms": bool(ok_order),
            "chroms": list(per.keys()),
            "last_bin_end_vs_ref_chrom_size": {ch: {"bed_max_end": max_end[ch], "ref_size": ref[ch],
                                                    "fits_under_ref": bool(max_end[ch] <= ref[ch])} for ch in max_end},
            "per_chrom": per,
        }
        print(cell, spec, "| bed", len(bed), "csv", len(csv), "| date==start:", ok_order,
              "| chroms:", len(per), "| last-end fits:", {k: v["fits_under_ref"] for k, v in out[cell]["last_bin_end_vs_ref_chrom_size"].items()})
    with open(OUT, "w") as fh:
        json.dump(out, fh, indent=1)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
