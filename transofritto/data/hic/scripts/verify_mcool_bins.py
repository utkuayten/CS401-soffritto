#!/usr/bin/env python
"""Round-1 probe of the 5 primary 4DN Hi-C experiment sets.

- pulls experiment-set metadata + file list from the 4DN API (read-only)
- HEADs the primary .mcool / .hic open-data URLs
- opens the primary .mcool remotely (fsspec HTTP + h5py) and checks that
  every 50 kb bin of the Soffritto bin_coordinates BED exists in the 50 kb
  cooler bins (checked on chr1 and chr22 / chr19)
- writes transofritto/data/hic/primary_probe.json
"""
import json, os, time
import numpy as np
import pandas as pd
import requests, fsspec, h5py, cooler

ROOT = "/Users/ozgun/ivmeX/Default Project/transofritto"
BED_DIR = "/Users/ozgun/Downloads/Soffritto-main 2/data/bin_coordinates"
OUT = f"{ROOT}/data/hic/primary_probe.json"
S = requests.Session(); S.headers.update({"Accept": "application/json"})
API = "https://data.4dnucleome.org"

PRIMARIES = {
    "H1":     {"set": "4DNESX75DD7R", "experiments": ["4DNEXUBKKN5P", "4DNEXNQBY5YS"]},
    "H9":     {"set": "4DNES1INHSG7", "experiments": ["4DNEXY6Y2VBZ", "4DNEXT3JPH6B"]},
    "HCT116": {"set": "4DNESOE1RAS4", "experiments": ["4DNEXVEE1XG3"]},
    "mESC":   {"set": "4DNESDXUWBD9", "experiments": ["4DNEXNL1VDH7", "4DNEX31J4Q7Y", "4DNEXQDT453K", "4DNEXRQ75YRG"]},
    "mNPC":   {"set": "4DNESJ9SIAV5", "experiments": ["4DNEXOPQXJ3G", "4DNEXNPE4ZEU", "4DNEXVBF7QRA", "4DNEXYY2LOHJ"]},
}
CHECK_CHROMS = {"human": ["chr1", "chr22"], "mouse": ["chr1", "chr19"]}


def fetch_json(url):
    r = S.get(url, timeout=120)
    r.raise_for_status()
    return r.json()


def probe_url(url):
    h = requests.head(url, timeout=60)
    return {"status": h.status_code, "content_length": int(h.headers.get("content-length", -1)),
            "accept_ranges": h.headers.get("accept-ranges"), "content_type": h.headers.get("content-type")}


def main():
    out = {}
    for cell, cfg in PRIMARIES.items():
        e = fetch_json(f"{API}/experiment-set-replicates/{cfg['set']}/?format=json")
        files = []
        for f in e.get("processed_files", []):
            files.append({"accession": f.get("accession"), "file_type": f.get("file_type"),
                          "file_format": f.get("display_title", "").rsplit(".", 1)[-1],
                          "display_title": f.get("display_title"), "file_size": f.get("file_size"),
                          "genome_assembly": f.get("genome_assembly"), "href": "https://data.4dnucleome.org" + f.get("href", ""),
                          "open_data_url": f.get("open_data_url"), "status": f.get("status")})
        for grp in e.get("other_processed_files") or []:
            for f in grp.get("files", []):
                files.append({"accession": f.get("accession"), "file_type": f.get("file_type"),
                              "file_format": f.get("display_title", "").rsplit(".", 1)[-1],
                              "display_title": f.get("display_title"), "file_size": f.get("file_size"),
                              "genome_assembly": f.get("genome_assembly"), "href": "https://data.4dnucleome.org" + f.get("href", ""),
                              "open_data_url": f.get("open_data_url"), "status": f.get("status"), "group": grp.get("title")})
        rec = {"experiment_set": cfg["set"], "display_title": e.get("display_title"),
               "description": e.get("description"), "number_of_experiments": e.get("number_of_experiments"),
               "publications": [p.get("title") for p in e.get("publications_of_set", [])],
               "experiments": cfg["experiments"], "files": files}
        mcool = next(f for f in files if f["display_title"].endswith(".mcool"))
        hic = next(f for f in files if f["display_title"].endswith(".hic") and f.get("file_size"))
        rec["primary_mcool"] = mcool
        rec["primary_hic"] = hic
        rec["head_mcool"] = probe_url(mcool["open_data_url"])
        rec["head_hic"] = probe_url(hic["open_data_url"])

        # ---- remote cooler inspection (no full download) ----
        t0 = time.time()
        fobj = fsspec.open(mcool["open_data_url"], "rb", block_size=2**20).open()
        with h5py.File(fobj, "r") as h:
            res = sorted(h["resolutions"].keys(), key=int)
            rec["resolutions_bp"] = [int(r) for r in res]
            c50 = cooler.Cooler(h["resolutions/50000"])
            rec["chroms_50kb"] = list(zip(c50.chromnames, [int(x) for x in c50.chromsizes.values]))
            rec["bins50_columns"] = list(c50.bins().columns)
            rec["bin_size_50kb_uniform"] = bool(c50.bins().fetch("chr1")["end"].sub(c50.bins().fetch("chr1")["start"]).eq(50000).all())
            chrom_set = CHECK_CHROMS["human" if cell in ("H1", "H9", "HCT116") else "mouse"]
            checks = {}
            for ch in chrom_set:
                bins = c50.bins().fetch(ch)
                starts = set(bins["start"].astype(np.int64))
                bedf = f"{BED_DIR}/{cell}_{ch}.bed"
                bed = pd.read_csv(bedf, sep="\t", header=None, names=["c", "start", "end"])
                present = bed["start"].isin(starts)
                checks[ch] = {"n_bed": int(len(bed)), "n_present_in_mcool": int(present.sum()),
                              "all_present": bool(present.all()),
                              "bed_first": [int(bed.start.iloc[0]), int(bed.end.iloc[0])],
                              "bed_last": [int(bed.start.iloc[-1]), int(bed.end.iloc[-1])],
                              "n_bins_in_mcool_chrom": int(len(bins)),
                              "n_bins_with_weight": int(np.isfinite(bins["weight"]).sum()) if "weight" in bins.columns else None}
            rec["bin_checks_50kb"] = checks
        rec["probe_seconds"] = round(time.time() - t0, 1)
        out[cell] = rec
        print(cell, cfg["set"], "| files:", len(files), "| mcool", mcool["accession"], mcool["file_size"],
              "| HEAD", rec["head_mcool"]["status"], rec["head_mcool"]["content_length"],
              "| resolutions", rec["resolutions_bp"][:4], "...", rec["resolutions_bp"][-1])
        for ch, c in rec["bin_checks_50kb"].items():
            print("    ", ch, c)
    with open(OUT, "w") as fh:
        json.dump(out, fh, indent=1)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
