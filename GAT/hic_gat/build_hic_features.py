#!/usr/bin/env python
"""Build 10-column Hi-C-augmented GAT feature files.

For each cell line, writes
    <project>/data/gat_hic/<cell>_features_hic.npz
with the same chromosome keys as the original
    <project>/repo/GAT/data/<cell>_features.npz
and shape (N_bins, 10):
    columns 0..8 : byte-for-byte equal to the original 9-column npz
    column 9     : `HiC` (= primary hic_eig100, z-scored genome-wide, masked bins 0.0)
                   taken from <project>/data/<cell>_genomic_hic.csv, aligned BY ORDER
                   after asserting the chrom/date sequences equal
                   <project>/repo/transofritto/data/<cell>_genomic.csv.

Also writes candidate 10th-column variants for H1 (`HiC_eig250`, `HiC_locoe50`,
`HiC_insul50`) and an alignment JSON per cell with every check that was run.

The original repo npz files are never modified.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

CELLS = ["H1", "H9", "HCT116", "mESC", "mNPC"]
BASE_COLS = [
    "H3K27ac", "H3K27me3", "H3K36me3", "H3K4me1", "H3K4me3", "H3K9me3",
    "GC_content", "gene_density", "2-stage",
]
# primary 10th channel -> source column in <cell>_genomic_hic.csv
PRIMARY_SRC = "HiC"
PRIMARY_HIC50KB = "hic_eig100"
# candidate variants built for H1 only (name -> source column in genomic_hic.csv)
H1_CANDIDATES = {
    # native 50 kb compartment eigenvector (added 2026-12-22, data-scientist Round 3)
    "eig50": "HiC_eig50",
    "eig250": "HiC_eig250",
    "locoe50": "HiC_locoe50",
    "insul50": "HiC_insul50",
}


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def md5_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def find_project_root() -> Path:
    env = os.environ.get("TRANSOFRITTO_PROJECT_DIR")
    if env:
        return Path(env)
    # repo/GAT/hic_gat/build_hic_features.py -> project = parents[3]
    return Path(__file__).resolve().parents[3]


def build_one(cell: str, project: Path, add_col: str, out_path: Path) -> dict:
    repo_npz = project / "repo" / "GAT" / "data" / f"{cell}_features.npz"
    labels_npz = project / "repo" / "GAT" / "data" / f"{cell}_labels.npz"
    base_csv = project / "repo" / "transofritto" / "data" / f"{cell}_genomic.csv"
    hic_csv = project / "data" / f"{cell}_genomic_hic.csv"
    hic50_path = project / "data" / "hic" / "features" / f"{cell}_hic50kb.csv"

    checks: dict = {"cell": cell, "add_col": add_col, "out_path": str(out_path)}
    F = np.load(repo_npz, allow_pickle=False)
    Y = np.load(labels_npz, allow_pickle=False)
    chrom_keys = list(F.files)

    g_base = pd.read_csv(base_csv, usecols=["chrom", "date"])
    g_hic = pd.read_csv(hic_csv, usecols=["chrom", "date", add_col])
    h50 = pd.read_csv(hic50_path, usecols=["chrom", "date", PRIMARY_HIC50KB])

    # ---- alignment checks (by order) -------------------------------------
    assert len(g_base) == len(g_hic), "genomic.csv vs genomic_hic.csv row count mismatch"
    assert g_base["chrom"].astype(str).equals(g_hic["chrom"].astype(str)), "chrom sequence mismatch (base vs hic csv)"
    assert g_base["date"].astype(str).equals(g_hic["date"].astype(str)), "date sequence mismatch (base vs hic csv)"
    assert len(h50) == len(g_hic), "hic50kb row count mismatch"
    assert h50["chrom"].astype(str).equals(g_hic["chrom"].astype(str)), "chrom sequence mismatch (hic50kb)"
    assert h50["date"].astype(str).equals(g_hic["date"].astype(str)), "date sequence mismatch (hic50kb)"
    checks["chrom_date_sequence_equal_base_vs_genomic_hic"] = True
    checks["chrom_date_sequence_equal_base_vs_hic50kb"] = True

    # npz per-chrom counts and key order vs csv groups
    csv_groups = g_hic.groupby("chrom", sort=False).size()
    csv_group_keys = [str(c) for c in csv_groups.index]
    npz_counts = {str(k): int(F[k].shape[0]) for k in chrom_keys}
    assert csv_group_keys == [str(k) for k in chrom_keys], (
        f"chrom key order mismatch: npz={chrom_keys} csv={csv_group_keys}"
    )
    for k in chrom_keys:
        assert int(F[k].shape[0]) == int(csv_groups.loc[int(k)]), f"row count mismatch chr{k}"
        assert int(F[k].shape[1]) == 9, f"expected 9 base columns, got {F[k].shape}"
        assert int(Y[k].shape[0]) == int(F[k].shape[0]), f"labels/features row mismatch chr{k}"
    checks["chrom_key_order_matches_csv"] = True
    checks["npz_rows_match_csv_per_chrom"] = True
    checks["labels_rows_match_features"] = True
    checks["n_chroms"] = len(chrom_keys)
    checks["total_rows"] = int(sum(npz_counts.values()))

    # npz 9 cols identical to base csv numeric columns (row-aligned)
    npz_cat = np.concatenate([F[k] for k in chrom_keys], axis=0)
    base_num = pd.read_csv(base_csv, usecols=BASE_COLS).to_numpy(dtype=np.float64)
    max_diff_npz_vs_base_csv = float(np.max(np.abs(npz_cat - base_num)))
    assert max_diff_npz_vs_base_csv < 1e-9, f"npz vs base csv max diff {max_diff_npz_vs_base_csv}"
    checks["max_abs_diff_npz_vs_base_genomic_csv_9cols"] = max_diff_npz_vs_base_csv

    # ---- 10th column checks ----------------------------------------------
    add_vals = g_hic[add_col].to_numpy(dtype=np.float64)
    assert np.isfinite(add_vals).all(), f"{add_col} has NaN/Inf"
    checks["add_col_finite"] = True
    checks["add_col_mean"] = float(add_vals.mean())
    checks["add_col_std"] = float(add_vals.std())
    checks["add_col_min"] = float(add_vals.min())
    checks["add_col_max"] = float(add_vals.max())

    if add_col == PRIMARY_SRC:
        # the primary HiC column must equal hic50kb.hic_eig100 row-for-row
        h_vals = h50[PRIMARY_HIC50KB].to_numpy(dtype=np.float64)
        max_diff = float(np.max(np.abs(add_vals - h_vals)))
        valid = pd.read_csv(hic50_path, usecols=[f"{PRIMARY_HIC50KB}_valid"])[f"{PRIMARY_HIC50KB}_valid"].to_numpy()
        invalid_mask = valid == 0
        checks["primary_vs_hic50kb_hic_eig100_max_abs_diff"] = max_diff
        checks["primary_vs_hic50kb_n_valid"] = int((valid != 0).sum())
        checks["primary_vs_hic50kb_n_invalid"] = int(invalid_mask.sum())
        if invalid_mask.any():
            checks["primary_invalid_bins_max_abs_value"] = float(np.max(np.abs(add_vals[invalid_mask])))
        assert max_diff < 1e-9, (
            f"{cell}: HiC column != hic50kb hic_eig100 (max abs diff {max_diff}); "
            "check the masking/z-scoring used to build the genomic_hic csv"
        )

    # ---- assemble per-chromosome 10-col arrays ---------------------------
    out = {}
    # position slices by csv order == npz key order (asserted above)
    pos = 0
    for k in chrom_keys:
        n = int(F[k].shape[0])
        x9 = np.asarray(F[k])
        col10 = add_vals[pos:pos + n].reshape(n, 1)
        x10 = np.concatenate([x9, col10], axis=1)
        assert x10.shape == (n, 10)
        out[str(k)] = x10.astype(np.float64, copy=False)
        # byte-for-byte equality of first 9 columns
        assert np.array_equal(x10[:, :9], x9), f"first 9 cols changed on chr{k}"
        assert float(np.max(np.abs(x10[:, :9] - x9))) == 0.0
        pos += n
    assert pos == len(add_vals), "row consumption mismatch"

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_path, **out)

    # ---- re-read and verify saved file -----------------------------------
    Z = np.load(out_path, allow_pickle=False)
    assert list(Z.files) == [str(k) for k in chrom_keys]
    max_abs_9col = 0.0
    max_abs_10col = 0.0
    row = 0
    for k in chrom_keys:
        a = Z[k]
        assert a.shape == (int(F[k].shape[0]), 10), f"saved shape wrong chr{k}: {a.shape}"
        max_abs_9col = max(max_abs_9col, float(np.max(np.abs(a[:, :9] - F[k]))))
        assert np.array_equal(a[:, :9], F[k])
        max_abs_10col = max(max_abs_10col, float(np.max(np.abs(a[:, 9] - add_vals[row:row + a.shape[0]]))))
        row += a.shape[0]
    assert max_abs_9col < 1e-9
    checks["saved_max_abs_diff_first9_vs_original_npz"] = max_abs_9col
    checks["saved_max_abs_diff_col10_vs_source"] = max_abs_10col
    checks["saved_first9_byte_equal"] = True
    checks["out_sha256"] = sha256_file(out_path)
    checks["out_md5"] = md5_file(out_path)
    checks["out_bytes"] = out_path.stat().st_size
    checks["source_sha256"] = {
        "repo_features_npz": sha256_file(repo_npz),
        "genomic_hic_csv": sha256_file(hic_csv),
    }
    checks["all_checks_passed"] = True
    return checks


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cells", nargs="+", default=CELLS)
    ap.add_argument("--project", type=str, default=None)
    ap.add_argument("--out_dir", type=str, default=None)
    ap.add_argument("--no_candidates", action="store_true")
    ap.add_argument("--candidates_only", action="store_true",
                    help="Only (re)build H1 candidate 10th-column files; do not rebuild the primary files. "
                         "Existing alignment_summary.json entries are preserved/updated.")
    ap.add_argument("--candidate_tags", nargs="+", default=None,
                    help="Subset of H1 candidate tags to build (e.g. eig50). Default: all.")
    args = ap.parse_args()

    project = Path(args.project) if args.project else find_project_root()
    out_dir = Path(args.out_dir) if args.out_dir else project / "data" / "gat_hic"
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"project={project} out_dir={out_dir}")

    summary_path = out_dir / "alignment_summary.json"
    summary = {"created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "project": str(project),
               "out_dir": str(out_dir), "files": {}}
    if args.candidates_only and summary_path.exists():
        summary = json.loads(summary_path.read_text())
        summary["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    cells = ["H1"] if args.candidates_only else args.cells
    for cell in cells if not args.candidates_only else []:
        out_path = out_dir / f"{cell}_features_hic.npz"
        checks = build_one(cell, project, PRIMARY_SRC, out_path)
        (out_dir / f"alignment_{cell}.json").write_text(json.dumps(checks, indent=2))
        summary["files"][str(out_path)] = {
            "cell": cell, "add_col": PRIMARY_SRC, "sha256": checks["out_sha256"],
            "total_rows": checks["total_rows"], "n_chroms": checks["n_chroms"],
            "max_abs_diff_first9": checks["saved_max_abs_diff_first9_vs_original_npz"],
            "add_col_mean": checks["add_col_mean"], "add_col_std": checks["add_col_std"],
        }
        print(f"[OK] {cell}: {out_path} rows={checks['total_rows']} "
              f"sha256={checks['out_sha256'][:12]} mean10={checks['add_col_mean']:.4f} std10={checks['add_col_std']:.4f}")

    def build_candidates(cell: str):
        tags = args.candidate_tags or list(H1_CANDIDATES)
        for tag in tags:
            src = H1_CANDIDATES[tag]
            cpath = out_dir / f"{cell}_features_hic_{tag}.npz"
            cchecks = build_one(cell, project, src, cpath)
            cchecks["candidate_tag"] = tag
            (out_dir / f"alignment_{cell}_{tag}.json").write_text(json.dumps(cchecks, indent=2))
            summary["files"][str(cpath)] = {
                "cell": cell, "add_col": src, "sha256": cchecks["out_sha256"],
                "total_rows": cchecks["total_rows"], "n_chroms": cchecks["n_chroms"],
                "max_abs_diff_first9": cchecks["saved_max_abs_diff_first9_vs_original_npz"],
                "add_col_mean": cchecks["add_col_mean"], "add_col_std": cchecks["add_col_std"],
                "candidate_tag": tag,
            }
            print(f"[OK] {cell} candidate {tag}={src}: {cpath} sha256={cchecks['out_sha256'][:12]} "
                  f"mean10={cchecks['add_col_mean']:.4f} std10={cchecks['add_col_std']:.4f} "
                  f"nan/Inf-free={cchecks['add_col_finite']}")

    if args.candidates_only:
        build_candidates("H1")
    for cell in args.cells if not args.candidates_only else []:
        out_path = out_dir / f"{cell}_features_hic.npz"
        checks = build_one(cell, project, PRIMARY_SRC, out_path)
        (out_dir / f"alignment_{cell}.json").write_text(json.dumps(checks, indent=2))
        summary["files"][str(out_path)] = {
            "cell": cell, "add_col": PRIMARY_SRC, "sha256": checks["out_sha256"],
            "total_rows": checks["total_rows"], "n_chroms": checks["n_chroms"],
            "max_abs_diff_first9": checks["saved_max_abs_diff_first9_vs_original_npz"],
            "add_col_mean": checks["add_col_mean"], "add_col_std": checks["add_col_std"],
        }
        print(f"[OK] {cell}: {out_path} rows={checks['total_rows']} "
              f"sha256={checks['out_sha256'][:12]} mean10={checks['add_col_mean']:.4f} std10={checks['add_col_std']:.4f}")
        if cell == "H1" and not args.no_candidates:
            build_candidates(cell)

    summary_path.write_text(json.dumps(summary, indent=2))
    print("wrote", summary_path)


if __name__ == "__main__":
    main()
