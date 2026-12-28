#!/usr/bin/env python
"""Assemble per-cell QC records for H9 / HCT116 / mESC / mNPC and merge-write
features/QC.json, features/QC.md (append) and ../STATUS.json.

Reads  features/{cell}_qc.eig.json, {cell}_qc.bw.json (if present), {cell}_verify.json
Writes features/{cell}_QC.json  (per-cell, standalone)
       features/QC.json         (multi-cell: {"_doc", "cells": {H1: [unchanged], H9: ..., ...}})
       features/QC.md           (appends a section per cell if not already present)
       ../STATUS.json           (merge-write entries for the 4 cells; keeps H1 entry)
"""
import datetime, json, os, re
ROOT = "/Users/ozgun/ivmeX/Default Project/transofritto"
FEAT = f"{ROOT}/data/hic/features"
STATUS = f"{ROOT}/data/hic/STATUS.json"
NOW = datetime.datetime.now().astimezone().replace(microsecond=0).isoformat()
CHROMS = {"H9": [f"chr{i}" for i in range(1, 23)], "HCT116": [f"chr{i}" for i in range(1, 23)],
          "mESC": [f"chr{i}" for i in range(1, 20)], "mNPC": [f"chr{i}" for i in range(1, 20)]}

META = {
    "H9": {
        "source": "GEO GSE210524 (GSM6431769 + GSM6431770, WT undifferentiated H9 hESC, in situ Hi-C DpnII, HiC-Pro 2.10.0 -> Juicebox .hic, hg38; author-merged reps 2+3)",
        "accession": "GSE210524",
        "file": "GSE210524_H9.rep2rep3_allValidPairs.shuf522269193.hic",
        "url": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE210nnn/GSE210524/suppl/GSE210524_H9.rep2rep3_allValidPairs.shuf522269193.hic",
        "size_bytes": 2131408440,
        "md5": "429bf71d6e32098eb519c9628fa6051f",
        "md5_note": "md5 computed locally after download (GEO publishes no md5); size matches HTTP Content-Length and round-1 DATASETS.json",
        "format": "hic", "norm_used": "KR", "norm_available": ["KR", "VC", "VC_SQRT"],
        "res_used_bp": [100000, 250000, 50000], "res_available_bp": [5000, 10000, 25000, 50000, 100000, 250000, 500000, 1000000, 2500000],
        "download_sec": 78, "download_MBps": 27.5, "download_conns": 6,
        "runtime_sec": 20.9,
        "raw_path": f"{ROOT}/data/hic/raw/H9/GSE210524_H9.rep2rep3_allValidPairs.shuf522269193.hic",
        "aux_bigwigs": None,
        "why_this_dataset": "WT undifferentiated H9 hESC, hg38 .hic; verified locally with hictkpy: resolutions 5 kb-2.5 Mb and KR/VC/VC_SQRT normalizations present -> usable, so the 4DN MYL2-H2B-GFP knock-in mcool (8.80 GB) fallback was NOT needed",
        "eig250_source": "matrix (250 kb eigenvector of the same .hic; no 4DN bigWig from this dataset exists)",
        "caveats": [
            "chr21 at 100 kb: the leading eigenvector does not track 2-stage (r=0.055) nor gene_density (r=0.175) and is anti-correlated with the 250 kb eigenvector (r=-0.27); the 250 kb eigenvector of the same file gives r(2-stage)=0.62 for chr21. Treat HiC on chr21 as unreliable; consider HiC_eig250 for chr21 or masking.",
            "chr9 at 100 kb is weaker than the rest (r=0.33, eig250 0.35); chr19 r=0.55 (r_gene_density 0.13) - sign flips were taken from 2-stage.",
            "normalization 'KR' (Juicebox Knight-Ruiz) instead of the 4DN 'weight' (ICE) used for H1/mESC/mNPC - balancing algorithm differs.",
            "The file contains chr1-22, X, Y, M (25 chroms); only chr1-22 are used (CSV has no X/Y).",
            "No insulation bigWig / no 4DN bigWig for this dataset -> hic_insul50 not computed for H9.",
        ],
        "scripts": ["hic_download.py", "hic_features.py", "finalize_cell.py", "qc_assemble.py"],
        "download_log": "/private/tmp/ivmex/h9_dl.log",
        "run_log": "/private/tmp/ivmex/h9_run.log",
    },
    "HCT116": {
        "source": "GEO GSE310051 (GSM9287304-GSM9287307, WT HCT116 untreated control 0 h, in situ Hi-C, megaMap merged reps, hg38 (GRCh38))",
        "accession": "GSE310051",
        "file": "GSE310051_STRS_HCT116_WT_control_0h_megaMap_inter_30.hic",
        "url": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE310nnn/GSE310051/suppl/GSE310051_STRS_HCT116_WT_control_0h_megaMap_inter_30.hic",
        "size_bytes": 6041027832,
        "md5": "6521e736e07d7e800741befe04651da3",
        "md5_note": "md5 computed locally after download (GEO publishes no md5); size matches HTTP Content-Length and round-1 DATASETS.json",
        "format": "hic", "norm_used": "KR", "norm_available": ["KR", "SCALE", "VC", "VC_SQRT"],
        "res_used_bp": [100000, 250000, 50000], "res_available_bp": [1000, 5000, 10000, 25000, 50000, 100000, 250000, 500000, 1000000, 2500000],
        "download_sec": 207, "download_MBps": 29.2, "download_conns": 6,
        "runtime_sec": 135.3,
        "raw_path": f"{ROOT}/data/hic/raw/HCT116/GSE310051_STRS_HCT116_WT_control_0h_megaMap_inter_30.hic",
        "aux_bigwigs": None,
        "why_this_dataset": "deeper WT HCT116 hg38 .hic preferred over the shallow 4DN primary; verified locally with hictkpy: resolutions 1 kb-2.5 Mb, KR/SCALE/VC/VC_SQRT normalizations present -> usable",
        "eig250_source": "matrix (250 kb eigenvector of the same .hic; the 4DN 250 kb compartments bigWig 4DNFIUDME6HK belongs to the shallow 4DN HCT116 set and was not mixed in)",
        "caveats": [
            "The .hic contains 455 chromosome entries (chr1-22, X, Y + alt/random scaffolds); only chr1-22 used; bin offsets computed from the file's chromosome order (sum of ceil(size/res) == nbins verified).",
            "hictkpy File.weights() is slow on this 455-chrom .hic (~35-70 s per resolution) -> cached once per resolution.",
            "chr15 at 50 kb: the KR weight vector is all-NaN (KR balancing failed for that chromosome at 50 kb) -> hic_locoe50 for chr15 rows computed with the SCALE normalization at 50 kb (1,530/1,531 rows valid; r(2-stage)=-0.216, consistent with other chromosomes) and flagged in QC. hic_eig100 / hic_eig250 for chr15 are normal (KR).",
            "chr4 is the weakest eig100 chromosome (r=0.63); chr16 the best (0.92).",
            "Validation of the implementation: the pipeline was run on the 4DN HCT116 mcool 4DNFIP8RKGDG (458 MB, md5 4b6ee037b7ffdf9b9618c1c2f610001d OK; kept as fallback in raw/HCT116/4DNFIP8RKGDG_4DN_HCT116.mcool) and reproduced the round-1 anchor exactly: chr1 100 kb kept 2181/2490, r(2-stage)=0.8523, r(gene_density)=0.4610; eig250 r=0.8766 (DISCOVERY.md: 2181/2490, 0.852, 0.461, 0.877).",
            "No same-dataset insulation bigWig -> hic_insul50 not computed for HCT116.",
            "normalization 'KR' instead of 4DN 'weight'.",
        ],
        "scripts": ["hic_download.py", "hic_features.py", "finalize_cell.py", "qc_assemble.py"],
        "download_log": "/private/tmp/ivmex/hct116_dl.log",
        "run_log": "/private/tmp/ivmex/hct116_geo_run.log",
    },
    "mESC": {
        "source": "4DN 4DNESDXUWBD9 (Cavalli lab, Oct4-GFP mESC Oct4GiP 129Ola, GFP+ and G0/G1 FACS-sorted pools, in situ Hi-C DpnII, GRCm38)",
        "accession": "4DNFIC21MG3U",
        "file": "4DNFIC21MG3U.mcool",
        "url": "https://4dn-open-data-public.s3.amazonaws.com/fourfront-webprod/wfoutput/2b448d99-d3fb-4bb9-a126-386ccb99a6fd/4DNFIC21MG3U.mcool",
        "size_bytes": 12551353248,
        "md5": "dda4ed67a1179f917721fb81b1adebe0",
        "md5_note": "matches 4DN metadata (DATASETS.json / file_metadata_cache.json) and round-1 manifest",
        "format": "mcool", "norm_used": "weight", "norm_available": ["KR", "VC", "VC_SQRT", "weight"],
        "res_used_bp": [100000, 250000, 50000], "res_available_bp": [1000, 2000, 5000, 10000, 25000, 50000, 100000, 250000, 500000, 1000000, 2500000, 5000000, 10000000],
        "download_sec": 246, "download_MBps": 51.0, "download_conns": 6,
        "runtime_sec": 28.1,
        "raw_path": f"{ROOT}/data/hic/raw/mESC/4DNFIC21MG3U.mcool",
        "aux_bigwigs": {"compartments_250kb": {"accession": "4DNFI92FVZRB", "size_bytes": 193138, "md5": "1fa43b247c86c7bfbde9089c4d5ae22f", "md5_match": True,
                                              "path": f"{ROOT}/data/hic/raw/mESC/4DNFI92FVZRB.compartments.bw"},
                        "insulation_5kb": {"accession": "4DNFIMVJ2YV3", "size_bytes": 7608003, "md5": "7d3cf6295bad8f86e08541b1f8a5992e", "md5_match": True,
                                           "path": f"{ROOT}/data/hic/raw/mESC/4DNFIMVJ2YV3.insulation.bw"}},
        "why_this_dataset": "4DN primary mcool (round-1 choice); 13 resolutions 1 kb-10 Mb, normalization 'weight' = 4DN ICE weights (multiplicative, identical to cooler balance=True 'weight' column; verified pixel-wise)",
        "eig250_source": "4DN 250 kb compartments bigWig 4DNFI92FVZRB (same convention as H1); matrix-derived 250 kb eigenvector from the mcool kept as extra column hic_eig250m",
        "caveats": [
            "FACS-gated pools (GFP+ cycling + G0/G1) per the 4DN experiment set; same lab/protocol as mNPC.",
            "hic_insul50 from the 5 kb insulation bigWig: 710 rows have <10 records in the 50 kb bin (edges/gaps); 1,047 rows have no record -> 0.0 + valid=0.",
            "4DN insulation bigWig records start at arbitrary 5 kb offsets (e.g. chr1 3,165,000) -> averaged by record start // 50000.",
            "HiC_eig250 (bigWig) = sign-oriented (no chromosome needed a flip: raw 4DN signs already positive, same as H1) and z-scored genome-wide across the finite 250 kb bins (raw mean/sd in bigwig_qc.comp.z_score; same convention as H1); r(2-stage)=0.880, r(gene_density)=0.428. HiC_eig250m (matrix, per-chrom z-score) r(2-stage)=0.878. The two agree at r=0.957.",
        ],
        "scripts": ["hic_download.py", "hic_features.py", "bw_features.py", "finalize_cell.py", "qc_assemble.py"],
        "download_log": "/private/tmp/ivmex/mesc_dl.log",
        "run_log": "/private/tmp/ivmex/mesc_run.log",
        "bw_run_log": "/private/tmp/ivmex/mesc_bw.log",
        "bw_qc_json": f"{FEAT}/mESC_qc.bw.json",
    },
    "mNPC": {
        "source": "4DN 4DNESJ9SIAV5 (Cavalli lab, 46C Sox1-GFP in-vitro differentiated mouse neural progenitors, GFP+ and G0/G1 FACS-sorted, in situ Hi-C DpnII, GRCm38)",
        "accession": "4DNFIKK3QG34",
        "file": "4DNFIKK3QG34.mcool",
        "url": "https://4dn-open-data-public.s3.amazonaws.com/fourfront-webprod/wfoutput/11b262de-9ac6-49e8-ae32-28771940ba04/4DNFIKK3QG34.mcool",
        "size_bytes": 21119312962,
        "md5": "e009b474c6e80015593d531eaddc4742",
        "md5_note": "matches 4DN metadata (DATASETS.json / file_metadata_cache.json) and round-1 manifest",
        "format": "mcool", "norm_used": "weight", "norm_available": ["KR", "VC", "VC_SQRT", "weight"],
        "res_used_bp": [100000, 250000, 50000], "res_available_bp": [1000, 2000, 5000, 10000, 25000, 50000, 100000, 250000, 500000, 1000000, 2500000, 5000000, 10000000],
        "download_sec": 385, "download_MBps": 54.8, "download_conns": 6,
        "runtime_sec": 28.1,
        "raw_path": f"{ROOT}/data/hic/raw/mNPC/4DNFIKK3QG34.mcool",
        "aux_bigwigs": {"compartments_250kb": {"accession": "4DNFIRPD9QXK", "size_bytes": 192785, "md5": "e109a5c11af9b09b644d57a5bddedda5", "md5_match": True,
                                              "path": f"{ROOT}/data/hic/raw/mNPC/4DNFIRPD9QXK.compartments.bw"},
                        "insulation_5kb": {"accession": "4DNFIH9WBT2J", "size_bytes": 7570464, "md5": "06689aacd25c4a5c6999f277139b08cb", "md5_match": True,
                                           "path": f"{ROOT}/data/hic/raw/mNPC/4DNFIH9WBT2J.insulation.bw"}},
        "why_this_dataset": "4DN primary mcool (round-1 preferred, 21.12 GB) downloaded in 385 s at 54.8 MB/s -> the GEO GSE303981 alternate .hic (1.58 GB) was NOT needed",
        "eig250_source": "4DN 250 kb compartments bigWig 4DNFIRPD9QXK (same convention as H1); matrix-derived 250 kb eigenvector kept as extra column hic_eig250m",
        "caveats": [
            "In-vitro differentiated NPCs, GFP+/G0G1 FACS-sorted; same lab/publication as mESC.",
            "HiC_eig250 from the 4DN compartments bigWig (sign-oriented, no flips needed; z-scored genome-wide across the finite 250 kb bins, same convention as H1) is weaker here (r(2-stage)=0.791, r(gene_density)=0.285) than the matrix-derived HiC_eig250m (r=0.834, r(gene_density)=0.299); r(eig250, eig250m)=0.912. Consider HiC_eig250m as the 250 kb candidate for mNPC.",
            "hic_insul50: 904 rows have <10 records in the 50 kb bin; 1,205 rows have no record -> 0.0 + valid=0.",
            "chr13 is the weakest eig100 chromosome (r=0.71); chr15 the best (0.92).",
        ],
        "scripts": ["hic_download.py", "hic_features.py", "bw_features.py", "finalize_cell.py", "qc_assemble.py"],
        "download_log": "/private/tmp/ivmex/mnpc_dl.log",
        "run_log": "/private/tmp/ivmex/mnpc_run.log",
        "bw_run_log": "/private/tmp/ivmex/mnpc_bw.log",
        "bw_qc_json": f"{FEAT}/mNPC_qc.bw.json",
    },
}


def main():
    qc_path = f"{FEAT}/QC.json"
    existing = json.load(open(qc_path))
    if "cells" in existing and isinstance(existing["cells"], dict):
        qc = existing
    else:  # first multi-cell merge: nest the H1-only dict unchanged
        qc = {"_doc": "Round-2 Hi-C feature QC. 'cells' holds one record per cell line; H1 record written by the H1 agent (kept unchanged when merged).",
              "generated": NOW, "cells": {"H1": existing}}
    qc["cells"] = {k: v for k, v in qc["cells"].items()}
    qc["updated"] = NOW
    qc["round2_cells_this_agent"] = ["H9", "HCT116", "mESC", "mNPC"]

    status = json.load(open(STATUS))
    status.setdefault("cells", {})

    for cell in ["H9", "HCT116", "mESC", "mNPC"]:
        meta = dict(META[cell])
        eig = json.load(open(f"{FEAT}/{cell}_qc.eig.json"))
        ver = json.load(open(f"{FEAT}/{cell}_verify.json"))
        bw = None
        if meta.get("bw_qc_json") and os.path.exists(meta["bw_qc_json"]):
            bw = json.load(open(meta["bw_qc_json"]))
        per = eig["per_chrom"]
        rec = {
            "cell": cell, "generated": NOW, "owner_agent": "data-scientist (agent 2: H9, HCT116, mESC, mNPC)",
            "inputs": {"dataset": meta["source"], "accession": meta["accession"], "file": meta["file"], "url": meta["url"],
                       "size_bytes": meta["size_bytes"], "md5": meta["md5"], "md5_note": meta["md5_note"], "format": meta["format"],
                       "raw_path": meta["raw_path"], "aux_bigwigs": meta["aux_bigwigs"],
                       "repo_csv": f"{ROOT}/repo/transofritto/data/{cell}_genomic.csv"},
            "why_this_dataset": meta["why_this_dataset"],
            "normalization": {"used": meta["norm_used"], "available": meta["norm_available"]},
            "resolutions_bp_used": meta["res_used_bp"], "resolutions_bp_available": meta["res_available_bp"],
            "parameters": eig["params"],
            "eig250_source": meta["eig250_source"],
            "per_chrom": {c: {"eig100": per[c].get("eig100"), "eig250": per[c].get("eig250"), "locoe50": per[c].get("locoe50"),
                              "n_csv_rows": per[c].get("n_csv_rows")} for c in CHROMS[cell]},
            "summary": eig["summary"],
            "summary_note": ("eig-json 'summary'/per_chrom 'eig250' entries are the MATRIX-derived 250 kb eigenvector of the mcool: "
                             "it is hic_eig250m in this cell's feature CSV; the column hic_eig250 (4DN 250 kb bigWig) correlations are in "
                             "verification.r_with_2stage / r_with_gene_density and in bigwig_qc." if cell in ("mESC", "mNPC") else
                             "eig-json 'summary'/per_chrom 'eig250' = hic_eig250 in the feature CSV (matrix-derived 250 kb eigenvector of the .hic)."),
            "chr1_check": eig["chr1_check"],
            "validity_flag_rows": {k: v for k, v in ver["validity_flags"].items()},
            "verification": ver,
            "bigwig_qc": bw,
            "runtime_sec": {"download": meta["download_sec"], "feature_extraction": eig["runtime_sec"],
                            "extraction_with_bw_qc": meta["runtime_sec"]},
            "download_rate_MBps": meta["download_MBps"],
            "caveats": meta["caveats"],
            "files": {"features_csv": f"{FEAT}/{cell}_hic50kb.csv",
                      "augmented_csv": f"{ROOT}/data/{cell}_genomic_hic.csv",
                      "eig_qc_json": f"{FEAT}/{cell}_qc.eig.json",
                      "bw_qc_json": meta.get("bw_qc_json"),
                      "verify_json": f"{FEAT}/{cell}_verify.json",
                      "per_cell_qc_json": f"{FEAT}/{cell}_QC.json",
                      "scripts": [f"{ROOT}/data/hic/scripts/{s}" for s in meta["scripts"]],
                      "logs": {k: meta[k] for k in ("download_log", "run_log", "bw_run_log") if meta.get(k)}},
        }
        json.dump(rec, open(f"{FEAT}/{cell}_QC.json", "w"), indent=1)
        qc["cells"][cell] = rec
        print("assembled", cell, "eig100 r2stage", round(rec["summary"]["hic_eig100"]["r_2stage"], 4),
              "valid", rec["summary"]["hic_eig100"]["n_valid_rows"])

        # ---------------- STATUS.json entry ----------------
        per_r = {c: (per[c]["eig100"]["r_2stage"] if per[c].get("eig100", {}).get("r_2stage") is not None else None) for c in CHROMS[cell]}
        src = {"dataset": meta["source"], "accession": meta["accession"], "file": meta["file"], "url": meta["url"],
               "size_bytes": meta["size_bytes"], "md5": meta["md5"], "md5_match": meta["md5_note"].startswith("matches"),
               "md5_note": meta["md5_note"], "normalization_used": meta["norm_used"],
               "resolutions_bp_used": meta["res_used_bp"]}
        if meta["aux_bigwigs"]:
            src["aux_bigwigs"] = {k: v["accession"] for k, v in meta["aux_bigwigs"].items()}
        st = {"status": "done", "updated": NOW, "agent": "data-scientist", "round": 2,
              "scope": f"{cell} only (agent 2 of round 2)", "source": src,
              "raw_files": {"main": meta["raw_path"], "kept": True},
              "files": {"features_csv": f"{FEAT}/{cell}_hic50kb.csv",
                        "augmented_csv": f"{ROOT}/data/{cell}_genomic_hic.csv",
                        "qc_md": f"{FEAT}/QC.md", "qc_json": f"{FEAT}/QC.json",
                        "per_cell_qc_json": f"{FEAT}/{cell}_QC.json",
                        "eig_qc_json": f"{FEAT}/{cell}_qc.eig.json",
                        "bw_qc_json": meta.get("bw_qc_json"),
                        "verify_json": f"{FEAT}/{cell}_verify.json"},
              "rows": ver["n_rows_repo"],
              "primary_feature": "HiC = hic_eig100 (z-scored per chromosome over kept 100 kb bins, oriented early/active-positive via 2-stage)",
              "feature_columns": [c for c in __import__("pandas").read_csv(f"{FEAT}/{cell}_hic50kb.csv", nrows=1).columns
                                  if c not in ("chrom", "date")],
              "augmented_columns_added": ver["extra_columns"],
              "augmented_layout": "repo CSV columns byte-for-byte identical (first 27) + HiC columns appended at the end, same row order",
              "valid_rows": {k.replace("_valid", ""): int(v) for k, v in ver["validity_flags"].items()},
              "masked_rows": {k.replace("_valid", ""): int(ver["n_rows_repo"] - v) for k, v in ver["validity_flags"].items()},
              "genome_wide_pearson": {"HiC_vs_2stage": ver["r_with_2stage"]["HiC"], "HiC_vs_gene_density": ver["r_with_gene_density"]["HiC"],
                                      **{f"{c}_vs_2stage": ver["r_with_2stage"][c] for c in ver["extra_columns"] if c != "HiC"},
                                      **{f"{c}_vs_gene_density": ver["r_with_gene_density"][c] for c in ver["extra_columns"] if c != "HiC"}},
              "per_chrom_pearson_HiC_vs_2stage": per_r,
              "masked_or_fallback_chromosomes": ([{"chrom": "chr15", "feature": "hic_locoe50", "fallback": "SCALE normalization at 50 kb (KR weights all-NaN on chr15 at 50 kb)", "valid_rows": 1530}]
                                                 if cell == "HCT116" else
                                                 ([{"chrom": "chr21", "feature": "hic_eig100", "issue": "r(2-stage)=0.055 - eigenvector unreliable at 100 kb; use HiC_eig250 for chr21 or mask"}] if cell == "H9" else [])),
              "verification": {"all_pass": bool(ver["row_count_matches_expected"] and ver["chrom_date_identical"] and ver["orig_columns_identical_numeric"] and ver["orig_columns_identical_text"] and all(v == 0 for v in ver["extra_nan_or_inf"].values())),
                               "report": f"{FEAT}/{cell}_verify.json"},
              "runtime_sec": {"download": meta["download_sec"], "feature_extraction": eig["runtime_sec"]},
              "download_rate_MBps_avg": meta["download_MBps"],
              "caveats": meta["caveats"]}
        status["cells"][cell] = st
        print("status", cell, "verification all_pass:", st["verification"]["all_pass"])

    status["updated"] = NOW
    status["pending_cells"] = [c for c in ["H1", "H9", "HCT116", "mESC", "mNPC"] if status["cells"].get(c, {}).get("status") != "done"]
    # atomic writes (merge-write friendly)
    for path, obj in [(qc_path, qc), (STATUS, status)]:
        tmp = path + f".tmp.{os.getpid()}"
        with open(tmp, "w") as fh:
            json.dump(obj, fh, indent=1)
        os.replace(tmp, path)
    print("wrote", qc_path, "and", STATUS, "| pending:", status["pending_cells"])


if __name__ == "__main__":
    main()
