# Run notes — 20261222-000355-h1-hic-eig100-features (H1, round 2)

**Objective:** H1-only round 2: download the primary 4DN mcool, compute `hic_eig100`
(primary channel) + backups on the 50 kb Soffritto bins (all 22 chromosomes), write
`H1_hic50kb.csv` + `H1_genomic_hic.csv`, QC.

## What happened (timeline, 22 Dec 2026, +03:00)
- 00:03:55–00:06:10 download `4DNFI82R42AD.mcool` (10,869,863,989 B) with own aiohttp chunked
  downloader (8 conns, 32 MB chunks, `scripts/download_h1_mcool.py`): 135.1 s, 80.5 MB/s avg.
  md5 `2ef8497e29532d31df16a787b13e9d0e` MATCH (15.8 s). No aria2c on the box, no mirror needed.
- 00:05 bigWigs: `4DNFI4C2O47L.bw` (211,759 B) + `4DNFIUK3UVZX.bw` (8,467,284 B), md5 match.
- Extraction `scripts/extract_h1_hic_features.py` run 3× (bug fixes: insulation bigWig records are
  5 kb blocks that sometimes start off the 50 kb grid, e.g. 895,000 -> group by `start // 50000`,
  not the binned `values(bins=...)` summary; augmented CSV now built as raw-text line concatenation
  so the repo columns are byte-for-byte identical — a pandas round-trip re-formats the last digit
  of 86 repo floats even though they parse to the same float64).
  Quiet-machine runtime 45.2 s; under load (load avg 20+, swap) 125.7 s and 415.1 s.
  All runs produced identical numbers (QC.json dict equality checked).
- Verification `scripts/verify_h1_augmented.py`: 22/22 checks PASS (`features/QC_verify.json`).
- `scripts/update_status.py`: merge-wrote `data/hic/STATUS.json` cell H1 = done.

## Key results
- `hic_eig100` (primary; 100 kb balanced cis, O/E, ignore_diags=2, coverage ≥10 %, eig of the O/E
  correlation matrix with largest |λ|, sign per chrom via `gene_density`, genome-wide z across
  26,077 valid 100 kb bins): valid rows 51,661 / 52,770 (masked 1,109 → 0.0, flag 0).
  Genome-wide Pearson r vs `2-stage` = 0.709 (Spearman 0.717), vs `gene_density` = 0.347.
  Per-chromosome r(2-stage) 0.648 (chr7) … 0.888 (chr21); chr1 0.742, chr9 0.775.
  No chromosome failed; no fallback resolution/interpolation; sign via gene_density on all 22
  (|r| 0.157–0.488; 2-stage fallback never triggered).
- `hic_locoe50` 51,650 valid; r(2-stage) = −0.346 (negatively signed by definition; not flipped).
- `hic_eig250` (4DN compartments bigWig, 250 kb) 51,720 valid; r(2-stage) = +0.738,
  r with hic_eig100 = 0.904.
- `hic_insul50` (4DN insulation bigWig, 5 kb records → 50 kb) 51,382 valid; r(2-stage) = +0.154.
- `H1_genomic_hic.csv`: 52,770 rows; repo columns byte-for-byte identical + 4 new columns appended
  at the end (`HiC`, `HiC_locoe50`, `HiC_eig250`, `HiC_insul50`); 0 NaN/Inf; x
  `chrom`/`date` identical to repo CSV.
  NOTE for the hybrid loader: `HiC` is at the END of the header here (not after `2-stage` like the
  placeholder `data/tmp/H1_genomic_hic0.csv`); the loader selects columns by name so this is fine.

## Anomalies / caveats
- Within-chromosome std of `HiC` after genome-wide z varies 0.71 (chr2) … 1.92 (chr21) because
  each chromosome's eigenvector is unit-norm; documented in QC.md §3.
- Machine load from other agents made extraction runtime vary 45 s → 415 s; results deterministic.

## Next steps
- H9 / HCT116 / mESC / mNPC in the same way (other agents appear to be writing those now).
- Optional: decide whether `HiC_locoe50` should be negated ("early-positive") before using it as a
  candidate input; decide whether to keep or delete the 10.87 GB raw mcool (55 GiB free after round 2).
