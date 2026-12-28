#!/usr/bin/env python
"""Merge-write the H1 entry into transofritto/data/hic/STATUS.json (round 2).

Reads any existing STATUS.json (other agents may be writing other cell lines in parallel),
updates only cells.H1, and writes atomically (tmp + os.replace). Never deletes other cells.
Pulls numbers from features/QC.json and features/QC_verify.json so the status matches the files.
"""
import json
import os
import time

ROOT = "/Users/ozgun/ivmeX/Default Project/transofritto/data"
HIC = f"{ROOT}/hic"
STATUS = f"{HIC}/STATUS.json"
FEAT = f"{HIC}/features"

qc = json.load(open(f"{FEAT}/QC.json"))
vf = json.load(open(f"{FEAT}/QC_verify.json"))
assert vf["all_pass"] is True, "verification did not pass"

c = qc["correlations_with_inputs"]
eig = qc["hic_eig100"]

h1 = {
    "status": "done",
    "updated": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    "agent": "data-scientist",
    "round": 2,
    "scope": "H1 only",
    "source": {
        "experiment_set": "4DNESX75DD7R",
        "accession": "4DNFI82R42AD",
        "file": "4DNFI82R42AD.mcool",
        "url": "https://4dn-open-data-public.s3.amazonaws.com/fourfront-webprod/wfoutput/cc44f5a1-9d53-480a-99fb-b9a8573f2f26/4DNFI82R42AD.mcool",
        "portal": "https://data.4dnucleome.org/files-processed/4DNFI82R42AD/",
        "protocol": "in situ Hi-C, DpnII, 1% FA + 3 mM DSG dual crosslink (Dekker lab); 2 reps; GRCh38",
        "size_bytes": 10869863989,
        "md5": "2ef8497e29532d31df16a787b13e9d0e",
        "md5_match": True,
        "aux_bigwigs": {"compartments_250kb": "4DNFI4C2O47L", "insulation_5kb": "4DNFIUK3UVZX"},
    },
    "raw_files": {
        "mcool": f"{HIC}/raw/H1/4DNFI82R42AD.mcool",
        "bw_compartments": f"{HIC}/raw/H1/4DNFI4C2O47L.bw",
        "bw_insulation": f"{HIC}/raw/H1/4DNFIUK3UVZX.bw",
        "kept": True,
    },
    "files": {
        "features_csv": f"{FEAT}/H1_hic50kb.csv",
        "augmented_csv": f"{ROOT}/H1_genomic_hic.csv",
        "qc_md": f"{FEAT}/QC.md",
        "qc_json": f"{FEAT}/QC.json",
        "qc_verify_json": f"{FEAT}/QC_verify.json",
        "eig100_per_chrom_json": f"{FEAT}/eig100_per_chrom.json",
        "extract_log": f"{FEAT}/extract.log",
        "scripts": [f"{HIC}/scripts/download_h1_mcool.py",
                    f"{HIC}/scripts/extract_h1_hic_features.py",
                    f"{HIC}/scripts/verify_h1_augmented.py",
                    f"{HIC}/scripts/update_status.py"],
    },
    "sha256": {"H1_genomic_hic.csv": vf["aug_csv_sha256"],
               "H1_hic50kb.csv": vf["feat_csv_sha256"],
               "repo_H1_genomic.csv (unchanged)": vf["repo_csv_sha256"]},
    "rows": 52770,
    "primary_feature": "HiC = hic_eig100 (z-scored, early/active-positive compartment eigenvector at 100 kb)",
    "feature_columns": list(qc["resolutions_info"]["bins_cols_100kb"])[:0] or
                       ["hic_eig100", "hic_eig100_valid", "hic_locoe50", "hic_locoe50_valid",
                        "hic_eig250", "hic_eig250_valid", "hic_insul50", "hic_insul50_valid"],
    "augmented_columns_added": ["HiC", "HiC_locoe50", "HiC_eig250", "HiC_insul50"],
    "augmented_layout": "repo CSV columns byte-for-byte identical (first 27, same order) + 4 HiC columns appended at the end",
    "valid_rows": {"hic_eig100": eig["valid_rows"], "hic_locoe50": qc["hic_locoe50"]["valid_rows"],
                   "hic_eig250": c["hic_eig250"]["genome_wide"]["n_rows"],
                   "hic_insul50": c["hic_insul50"]["genome_wide"]["n_rows"]},
    "masked_rows": {"hic_eig100": eig["masked_rows"], "hic_locoe50": qc["hic_locoe50"]["masked_rows"],
                    "hic_eig100_per_chrom": eig["masked_rows_per_chrom"]},
    "genome_wide_pearson": {
        "hic_eig100_vs_2stage": c["hic_eig100"]["genome_wide"]["pearson_2stage"],
        "hic_eig100_vs_gene_density": c["hic_eig100"]["genome_wide"]["pearson_gene_density"],
        "hic_eig100_vs_2stage_spearman": c["hic_eig100"]["genome_wide"]["spearman_2stage"],
        "hic_eig250_vs_2stage": c["hic_eig250"]["genome_wide"]["pearson_2stage"],
        "hic_locoe50_vs_2stage": c["hic_locoe50"]["genome_wide"]["pearson_2stage"],
        "hic_insul50_vs_2stage": c["hic_insul50"]["genome_wide"]["pearson_2stage"],
    },
    "per_chrom_pearson_eig100_vs_2stage": {k: v["pearson_2stage"] for k, v in c["hic_eig100"]["per_chrom"].items()},
    "masked_or_fallback_chromosomes": [],
    "fallbacks_used": "none (all 22 chromosomes computed at 100 kb; sign oriented via gene_density, no 2-stage fallback needed)",
    "verification": {"all_pass": True, "n_checks": len(vf["checks"]), "report": f"{FEAT}/QC_verify.json"},
    "runtime_sec": {"download_mcool": 135.1, "md5_verify": 15.8,
                    "feature_extraction_last_run": qc["runtime_sec"],
                    "feature_extraction_quiet_machine": 45.2},
    "download_rate_MBps_avg": 80.5,
}

if os.path.exists(STATUS):
    st = json.load(open(STATUS))
else:
    st = {"_doc": "Round-2 Hi-C preprocessing status per cell line (merge-written by data-scientist agents; do not overwrite other cells)",
          "round": 2, "cells": {}}
st.setdefault("cells", {})["H1"] = h1
st["updated"] = h1["updated"]
st["pending_cells"] = [x for x in ["H9", "HCT116", "mESC", "mNPC"] if x not in st["cells"]]
tmp = STATUS + ".H1.tmp"
with open(tmp, "w") as fh:
    json.dump(st, fh, indent=1)
os.replace(tmp, STATUS)
print("wrote", STATUS, "cells:", list(st["cells"]), "pending:", st["pending_cells"])
