# H1 Hi-C channel — round 2 QC (download + 50 kb features)

Generated 2026-12-22 (H1 only; H9, HCT116, mESC, mNPC not started in this round).
Machine-readable: [`QC.json`](QC.json) (feature QC), [`QC_verify.json`](QC_verify.json)
(independent verification of the output CSVs), [`eig100_per_chrom.json`](eig100_per_chrom.json)
(full per-chromosome eigen diagnostics). Scripts: [`../scripts/`](../scripts).

| Output | Path |
|---|---|
| augmented training CSV (drop-in for H1) | `transofritto/data/H1_genomic_hic.csv` |
| per-bin feature CSV | `transofritto/data/hic/features/H1_hic50kb.csv` |
| raw mcool (kept) | `transofritto/data/hic/raw/H1/4DNFI82R42AD.mcool` |
| raw bigWigs | `transofritto/data/hic/raw/H1/4DNFI4C2O47L.bw`, `4DNFIUK3UVZX.bw` |

---

## 1. Provenance

| Item | Value |
|---|---|
| Cell line | H1-hESC (WA01, Tier 1), wild-type, no treatment |
| 4DN experiment set | `4DNESX75DD7R` (experiments `4DNEXUBKKN5P`, `4DNEXNQBY5YS`; Dekker lab, UMMS) |
| Assay | in situ Hi-C, DpnII, **1 % formaldehyde + 3 mM DSG dual crosslink**, 2 biological replicates, GRCh38 |
| Primary file | `4DNFI82R42AD.mcool` (13 resolutions: 1,2,5,10,25,50,100,250,500 kb, 1,2.5,5,10 Mb) |
| Size | 10 869 863 989 bytes (10.87 GB) — **matches** metadata |
| md5 | `2ef8497e29532d31df16a787b13e9d0e` — **matches** 4DN metadata (`file_metadata_cache.json`) |
| S3 URL | `https://4dn-open-data-public.s3.amazonaws.com/fourfront-webprod/wfoutput/cc44f5a1-9d53-480a-99fb-b9a8573f2f26/4DNFI82R42AD.mcool` |
| Portal | `https://data.4dnucleome.org/files-processed/4DNFI82R42AD/` |
| Local path | `transofritto/data/hic/raw/H1/4DNFI82R42AD.mcool` (kept) |
| mcool metadata | `format=HDF5::MCOOL`, generated-by cooler-0.8.3 (2020-07-05); 100 kb: 30,894 bins over 24 chroms (chr1–22,X,Y), 300,303,926 nnz, sum 3,317,614,789; 50 kb: 550,217,598 nnz; 25 kb: 743,355,144 nnz |
| Balancing (`weight` column) | 4DN IEC/ICE-style weights; attrs: `ignore_diags=2, mad_max=5, min_nnz=10, min_count=0, cis_only=False, converged=True, scale=137578.807`; NaN = masked bin |

Auxiliary 4DN files (same experiment set, md5 verified against `DATASETS.json`):

| File | Accession | Size | md5 |
|---|---|---|---|
| 250 kb compartments bigWig | `4DNFI4C2O47L` | 211 759 B | `1c4e642e7d8d30c8fa8350190f7da0fb` ✔ |
| 5 kb insulation score-diamond bigWig | `4DNFIUK3UVZX` | 8 467 284 B | `dccdec35cf09b3b9e080dcc20a08ab2a` ✔ |

Input CSV (read-only, **not modified**): `transofritto/repo/transofritto/data/H1_genomic.csv`
(52,770 rows; sha256 `3c8eecaa9a1fdd9a…`, mtime 2026-12-21 23:39:21). Only the existing
features `gene_density` and `2-stage` were used, and only for **sign orientation / QC**;
no `target_*` column enters any computation (targets are copied through byte-for-byte).

## 2. Download

`scripts/download_h1_mcool.py` — own chunked aiohttp downloader (no aria2c on the box):
8 concurrent HTTP Range connections, 32 MB chunks, preallocated file + `os.pwrite`,
JSON sidecar state for resume.

| Metric | Value |
|---|---|
| Start → end | 00:03:55 → 00:06:10 (22 Dec 2026) |
| Wall time | **135.1 s** for 10,869,863,989 bytes = **80.5 MB/s** average (instantaneous 47–105 MB/s) |
| md5 verification | 15.8 s → `2ef8497e29532d31df16a787b13e9d0e` **MATCH**; size MATCH |
| Alternative tried | none needed (round-1 estimate was 17 MB/s aggregate with 4 conns; observed ~4.7× faster) |

The two bigWigs (0.2 MB, 8.5 MB) were fetched with `curl -L` (~1 s), md5 verified.
Logs: `raw/H1/4DNFI82R42AD.download.log`. Free disk after all downloads: ~76 GiB.

## 3. Features computed (all 22 chromosomes, 52,770 bins in repo-CSV order)

Resolution used: **100 kb** for the primary eigenvector, **50 kb** for the local O/E,
**250 kb** (4DN compartments bigWig) and **5 kb → 50 kb** (4DN insulation bigWig) for backups.
Cooler chromosome names `chr1…chr22` ↔ CSV `chrom` values `1…22`; CSV `date` is the 0-based
50 kb bin start (verified grid-aligned: bins start at `arange(n)*50000` / `*100000`).
All 52,770 CSV bins exist in the 50 kb cooler (`bin_check_all_present_50kb = true`).

### `hic_eig100` — primary A/B compartment eigenvector at 100 kb
Per chromosome on the 100 kb balanced cis matrix `M = cooler.matrix(balance=True).fetch(chrN)` (uses `weight`; NaN rows = masked bins):

1. `E(d)` = nanmean of `M` on diagonal offset `d` (computed directly from the balanced matrix; not cooler's cis/trans expected).
2. `O/E_ij = M_ij / E(|i-j|)`; offsets `|i-j| ≤ 2` set to NaN (`ignore_diags = 2`, identical to the 4DN balancing attrs).
3. Coverage filter: keep bins whose finite fraction of non-ignored row entries ≥ **10 %** (`cov = #finite / #( |i-j|>2 entries in row )`). No kept bin had zero variance, so no extra bin was dropped.
4. On the kept submatrix: NaN → 0; columns centred; `C = np.corrcoef(rows)` (Pearson correlation matrix, m×m, m = kept bins); eigenvalues via `scipy.linalg.eigh(C, subset_by_index=…)` on the 2 largest and 2 smallest eigenvalues → **eigenvector with the largest |λ|** (in every chromosome this is the top eigenvalue, λ > 0).
5. Sign orientation **per chromosome**: sign of the Pearson correlation of the eigenvector values on the CSV rows with the repo `gene_density` column; flip if negative. Fallback (if |r| < 0.05): sign from `2-stage`. **No fallback was used**: |r(gene_density)| ranged 0.157–0.488, and after orientation r(`2-stage`) is positive on all 22 chromosomes.
6. z-score **genome-wide across all valid 100 kb bins** (26,077 bins; mean −0.0018, sd 0.02899): `z = (eig·sign − mean)/sd`.
7. Map to 50 kb rows: `eig100[(date // 100000) * 100000]` (index `date//100000`, verified). Invalid/masked → **0.0** in the feature after z-scoring, with flag `hic_eig100_valid = 0`.
8. Because each chromosome's eigenvector is unit-norm over its kept bins, the genome-wide z-score leaves a within-chromosome std that scales as 1/√n_kept: 0.71–0.80 on chr1–4, 1.04 on chr9, 1.9 on chr21/22 (see `QC_verify.json → HiC_per_chrom_stats`). This is a property of the agreed definition, not a defect; the training loader standardises per column on train chromosomes anyway.

### `hic_locoe50` — local observed/expected (backup)
50 kb balanced cis matrix; `E50(d)` = nanmean of diagonal `d` for `d = 1…20`;
`local_oe(i) = mean_{d=1..min(20, n−1−i)} M[i, i+d] / E50(d)` (window truncated at chromosome end;
upper triangle only, matrix is symmetric); `hic_locoe50 = log2(max(local_oe, 1e-3))`.
Masked rows (NaN weight) → NaN → **0.0** in the CSV column (0.0 = local_oe 1 = genome-average
expectation); `hic_locoe50_valid` flag kept in the feature CSV. Raw log2 units (not z-scored).

### `hic_eig250` — 4DN precomputed 250 kb compartments bigWig (backup)
Records are exactly 250 kb blocks on the 250 kb grid (`4DNFI4C2O47L`); per chromosome: sign
orientation with `gene_density` (same rule; all 22 raw signs were already positive → sign +1,
no flip), z-score across the 10,452 finite 250 kb bins (mean 0.0819, sd 0.5346),
map `eig250[(date // 250000) * 250000]`; no record / non-finite → 0.0 with `hic_eig250_valid = 0`.

### `hic_insul50` — 4DN 5 kb insulation score-diamond bigWig (backup, exploratory)
Records are 5 kb blocks on a 5 kb grid (some start off the 50 kb grid, e.g. 895,000; so the
binned bigWig `bins=` summary was **not** used — records are grouped by `start // 50000`);
`hic_insul50` = nanmean of the 5 kb record values whose start falls in `[date, date+50000)`;
no record → 0.0 with `hic_insul50_valid = 0`. Raw 4DN units (log-scale insulation score; lower =
stronger boundary), no sign flip.

### Validation helpers
`pearson/spearman` in QC.json use pairwise-complete rows. `2-stage` and `gene_density` are the
repo CSV input columns (never targets).

## 4. Results

### 4.1 `hic_eig100` per chromosome (valid 50 kb rows = rows whose 100 kb bin survived; masked = filled 0.0)

| chr | 100 kb bins | kept | λ (largest \|λ\|) | var. explained λ/m | CSV rows | valid | masked | sign | r(2-stage) | ρ(2-stage) | r(gene_density) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 2490 | 2173 | 641.8 | 0.295 | 4509 | 4339 | 170 | −1 | +0.742 | +0.775 | +0.375 |
| 2 | 2422 | 2318 | 520.4 | 0.225 | 4631 | 4594 | 37 | −1 | +0.698 | +0.698 | +0.369 |
| 3 | 1983 | 1944 | 439.0 | 0.226 | 3794 | 3782 | 12 | +1 | +0.759 | +0.765 | +0.399 |
| 4 | 1903 | 1866 | 228.4 | 0.122 | 3716 | 3709 | 7 | −1 | +0.842 | +0.821 | +0.376 |
| 5 | 1816 | 1737 | 295.4 | 0.170 | 3451 | 3418 | 33 | −1 | +0.723 | +0.719 | +0.363 |
| 6 | 1709 | 1665 | 333.8 | 0.200 | 3342 | 3300 | 42 | −1 | +0.798 | +0.802 | +0.424 |
| 7 | 1594 | 1493 | 391.6 | 0.262 | 3074 | 2965 | 109 | −1 | +0.648 | +0.675 | +0.278 |
| 8 | 1452 | 1401 | 250.6 | 0.179 | 2803 | 2777 | 26 | −1 | +0.761 | +0.746 | +0.376 |
| 9 | 1384 | 1084 | 288.4 | 0.266 | 2204 | 2151 | 53 | +1 | +0.775 | +0.785 | +0.425 |
| 10 | 1338 | 1268 | 281.5 | 0.222 | 2615 | 2534 | 81 | −1 | +0.695 | +0.703 | +0.347 |
| 11 | 1351 | 1278 | 342.0 | 0.268 | 2607 | 2537 | 70 | −1 | +0.786 | +0.791 | +0.351 |
| 12 | 1333 | 1293 | 342.1 | 0.265 | 2588 | 2560 | 28 | −1 | +0.732 | +0.737 | +0.410 |
| 13 | 1144 | 947 | 221.8 | 0.234 | 1921 | 1890 | 31 | −1 | +0.781 | +0.800 | +0.427 |
| 14 | 1071 | 865 | 237.4 | 0.274 | 1715 | 1701 | 14 | +1 | +0.768 | +0.774 | +0.331 |
| 15 | 1020 | 768 | 183.7 | 0.239 | 1531 | 1515 | 16 | −1 | +0.810 | +0.829 | +0.283 |
| 16 | 904 | 719 | 205.1 | 0.285 | 1569 | 1433 | 136 | −1 | +0.849 | +0.849 | +0.488 |
| 17 | 833 | 753 | 201.6 | 0.268 | 1552 | 1492 | 60 | +1 | +0.788 | +0.794 | +0.432 |
| 18 | 804 | 735 | 218.4 | 0.297 | 1478 | 1456 | 22 | −1 | +0.782 | +0.798 | +0.401 |
| 19 | 587 | 535 | 185.4 | 0.347 | 1082 | 1053 | 29 | −1 | +0.794 | +0.805 | +0.161 |
| 20 | 645 | 584 | 183.5 | 0.314 | 1219 | 1166 | 53 | −1 | +0.754 | +0.767 | +0.389 |
| 21 | 468 | 324 | 85.0 | 0.262 | 687 | 641 | 46 | −1 | +0.888 | +0.877 | +0.446 |
| 22 | 509 | 327 | 56.2 | 0.172 | 682 | 648 | 34 | −1 | +0.707 | +0.682 | +0.157 |
| **all** | **30,894 / 22 chroms** | **26,077** | | | **52,770** | **51,661** | **1,109** | | **+0.709** | **+0.717** | **+0.347** |

Genome-wide values are over all 51,661 valid rows (Pearson r / Spearman ρ; gene_density Spearman 0.380).
No chromosome failed — no fallback resolution/interpolation was needed anywhere.

### 4.2 Masked bins (filled with 0.0, flag = 0)

`hic_eig100_valid = 0`: **1,109 rows (2.10 %)** across all 22 chromosomes — chromosomes with the
most masked bins: chr1 170, chr16 136, chr7 109, chr10 81, chr11 70. These are 100 kb bins
masked by the 4DN balancing (`weight = NaN`, centromeric/pericentromeric gaps etc.) or filtered
by the 10 % coverage rule. `hic_locoe50_valid = 0`: **1,120 rows (2.12 %)** (same gap bins plus
50 kb edge bins; see `QC.json → hic_locoe50.masked_rows_per_chrom`).
`hic_eig250_valid = 0`: 1,050 rows; `hic_insul50_valid = 0`: 1,388 rows (no 5 kb records).

Reads: `hic_eig100` (valid rows) mean −0.0039, sd 0.9999, min −3.216, max +3.514, p1 −1.962,
p99 +1.908, median −0.138. After 0-fill (all 52,770 rows): mean −0.0038, sd 0.9894, min −3.216,
max +3.514. Cell-level constants (used as `HiC` in the augmented CSV) identical.

### 4.3 Correlations of every candidate with the repo inputs

Genome-wide (valid rows only; Pearson r / Spearman ρ):

| candidate | valid rows | r(2-stage) | ρ(2-stage) | r(gene_density) | ρ(gene_density) |
|---|---|---|---|---|---|
| `hic_eig100` (primary) | 51,661 | **+0.709** | +0.717 | +0.347 | +0.380 |
| `hic_eig250` | 51,720 | +0.738 | +0.747 | +0.369 | +0.397 |
| `hic_locoe50` | 51,650 | −0.346 | −0.361 | −0.148 | −0.187 |
| `hic_insul50` | 51,382 | +0.154 | +0.182 | +0.033 | +0.054 |

Per-chromosome Pearson r (all in `QC.json → correlations_with_inputs`):

| chr | eig100 vs 2-stage | eig100 vs gene_dens | eig250 vs 2-stage | insul50 vs 2-stage | locoe50 vs 2-stage |
|---|---|---|---|---|---|
| 1 | +0.742 | +0.375 | +0.760 | +0.190 | −0.410 |
| 2 | +0.698 | +0.369 | +0.729 | +0.145 | −0.358 |
| 3 | +0.759 | +0.399 | +0.761 | +0.184 | −0.370 |
| 4 | +0.842 | +0.376 | +0.839 | +0.156 | −0.327 |
| 5 | +0.723 | +0.363 | +0.733 | +0.137 | −0.344 |
| 6 | +0.798 | +0.424 | +0.802 | +0.171 | −0.282 |
| 7 | +0.648 | +0.278 | +0.655 | +0.140 | −0.359 |
| 8 | +0.761 | +0.376 | +0.766 | +0.110 | −0.306 |
| 9 | +0.775 | +0.425 | +0.752 | +0.217 | −0.382 |
| 10 | +0.695 | +0.347 | +0.722 | +0.130 | −0.370 |
| 11 | +0.786 | +0.351 | +0.782 | +0.211 | −0.399 |
| 12 | +0.732 | +0.410 | +0.759 | +0.149 | −0.347 |
| 13 | +0.781 | +0.427 | +0.737 | +0.168 | −0.278 |
| 14 | +0.768 | +0.331 | +0.791 | +0.181 | −0.411 |
| 15 | +0.810 | +0.283 | +0.822 | +0.106 | −0.393 |
| 16 | +0.849 | +0.488 | +0.846 | +0.264 | −0.348 |
| 17 | +0.788 | +0.432 | +0.799 | +0.210 | −0.382 |
| 18 | +0.782 | +0.401 | +0.786 | +0.165 | −0.270 |
| 19 | +0.794 | +0.161 | +0.789 | +0.053 | −0.503 |
| 20 | +0.754 | +0.389 | +0.704 | +0.154 | −0.362 |
| 21 | +0.888 | +0.446 | +0.792 | +0.329 | −0.314 |
| 22 | +0.707 | +0.157 | +0.601 | −0.012 | −0.359 |

Interpretation: `hic_eig100` behaves exactly like the round-1 promise ("oriented eigenvector
must have r > +0.5 with 2-stage"; HCT116 chr1 reference 0.852 at 100 kb): 0.65–0.89 on every
chromosome of H1. `hic_eig250` from the 4DN bigWig independently reproduces it (0.74) and
correlates 0.904 with `hic_eig100`. `locoe50` is weakly **negatively** correlated with
2-stage (genome-wide −0.346; round-1 HCT116 chr1: −0.155) and is left in its literal definition
(higher = more locally self-interacting); if an "early-positive" candidate is desired, negate it.
`insul50` is weak (+0.15, exploratory only, matches round-1 H9 chr1 +0.118).

Pearson correlation between candidates on rows valid for `hic_eig100`:
eig100↔eig250 0.904, eig100↔insul50 0.259, eig100↔locoe50 −0.309, eig250↔insul50 0.284,
locoe50↔insul50 −0.216.

### 4.4 Sanity checks on chr1 and chr9 (`HiC` = `hic_eig100` in the augmented CSV)

| | chr1 | chr9 |
|---|---|---|
| rows | 4,509 | 2,204 |
| valid / masked | 4,339 / 170 | 2,151 / 53 |
| mean, sd (valid) | −0.012, 0.736 | −0.024, 1.045 |
| min, max (valid) | −1.008, +1.115 | −1.453, +1.661 |
| distinct valid values | 2,172 | 1,082 |
| \|value\| > 3.5 | 0 | 0 |
| lag-1 autocorrelation (valid rows, CSV order) | 0.994 | 0.991 |

Not constant, no outliers; smooth along the chromosome. Genome-wide extremes (−3.22 / +3.51)
come from other chromosomes. Zeros occur exactly on the masked rows (170 on chr1, 53 on chr9).
Values repeat in pairs inside each 100 kb bin (verified: constant within every 100 kb bin).

## 5. Output files and verification

### `transofritto/data/hic/features/H1_hic50kb.csv` (52,770 rows, repo CSV order)
`chrom,date,hic_eig100,hic_eig100_valid,hic_locoe50,hic_locoe50_valid,hic_eig250,hic_eig250_valid,hic_insul50,hic_insul50_valid`
(`chrom`/`date` identical to repo CSV; invalid → 0.0 with flag 0; no NaN/Inf).

### `transofritto/data/H1_genomic_hic.csv` (52,770 rows)
Exact copy of the repo CSV **plus the new columns appended at the end** (original 27 columns
byte-for-byte identical, same order): `HiC` (= `hic_eig100`, invalid rows 0.0),
`HiC_locoe50` (= `hic_locoe50`), `HiC_eig250`, `HiC_insul50`. Built as raw-text line
concatenation because a pandas round-trip re-formats the last digit of 86 repo floats (same
float64, different text) — the text-prefix check below passes only with the text approach.
Note: this differs from the smoke-test placeholder `data/tmp/H1_genomic_hic0.csv`, which had
`HiC` inserted after `2-stage`; the `hic_hybrid` loader selects columns by name
(`selected_cols` + `HiC`), so position is irrelevant.

`scripts/verify_h1_augmented.py` (`QC_verify.json`) — checks and results:

| check | result |
|---|---|
| 52,770 data rows (repo and augmented) | PASS |
| augmented first 27 columns == repo columns, same order; extra = the 4 HiC columns | PASS |
| `chrom`, `date` identical row-by-row (augmented and feature CSV vs repo) | PASS |
| all 27 original columns identical row-by-row (incl. `target_1..16`) | PASS |
| raw-text prefix of every augmented line == repo line (byte-for-byte) | PASS |
| `HiC`, `HiC_locoe50`, `HiC_eig250`, `HiC_insul50`: 0 NaN, 0 Inf | PASS |
| augmented HiC columns == feature CSV columns row-by-row (max abs diff 0.0) | PASS |
| `HiC == 0.0` exactly where `hic_eig100_valid == 0` (else non-zero, 0 exceptions) | PASS |
| `HiC` constant within each 100 kb bin | PASS |
| chr1 / chr9 sanity (see 4.4) | PASS |
| repo CSV unmodified (mtime 2026-12-21 23:39:21, sha256 in QC_verify.json) | PASS |

`QC_verify.json → correlations_aug_columns` recomputes correlations on **all 52,770 rows**
(including the 0.0-filled invalid rows) directly from the augmented CSV: `HiC` vs 2-stage
0.697, vs gene_density 0.340; `HiC_locoe50` −0.342 / −0.144; `HiC_eig250` 0.725 / 0.362;
`HiC_insul50` 0.151 / 0.033. The valid-rows-only values in §4.3 are slightly higher
(`hic_eig100`: 0.709 / 0.347).

Stats of the augmented new columns (all 52,770 rows; no NaN/Inf):

| column | mean | sd | min | max |
|---|---|---|---|---|
| `HiC` | −0.0038 | 0.9894 | −3.216 | +3.514 |
| `HiC_locoe50` | −0.0883 | 0.5275 | −4.646 | +2.809 |
| `HiC_eig250` | −0.0051 | 0.9887 | −2.950 | +2.915 |
| `HiC_insul50` | −0.0175 | 0.2854 | −1.551 | +1.275 |

First 5 rows of the new columns:

| chrom | date | HiC | HiC_locoe50 | HiC_eig250 | HiC_insul50 |
|---|---|---|---|---|---|
| 1 | 800000 | 0.855678 | −0.385689 | 1.70571 | 0.0 |
| 1 | 850000 | 0.855678 | −0.298948 | 1.70571 | 0.449048 |
| 1 | 900000 | 1.008258 | 0.136817 | 1.70571 | 0.420794 |
| 1 | 950000 | 1.008258 | 0.201380 | 1.70571 | 0.426906 |
| 1 | 1000000 | 0.961456 | 0.100298 | 1.72938 | 0.562807 |

(Row 0: chr1 800–850 kb has no 5 kb insulation record → 0.0 with `hic_insul50_valid=0` in the
feature CSV. Exact floats are in the CSVs; displayed rounded.)

## 6. Runtime

| step | wall time |
|---|---|
| download mcool (8 conns, 32 MB chunks) | 135.1 s (80.5 MB/s) |
| md5 + size verify | 15.8 s |
| bigWig downloads | ~1 s |
| feature extraction, quiet machine | 45.2 s |
| feature extraction, machine loaded by other agents (load avg 20+, swap) | 125.7 s and 415.1 s (the last, 00:15:28→00:22:23, produced the final files; **identical numbers** in all runs) |
| verification script | ~3 s |

Peak memory: dense 100 kb chr1 matrix 50 MB, dense 50 kb chr1 matrix ~200 MB; process RSS < 1 GB.
Total new disk: 10.89 GB raw + 9 MB bigWigs + feature CSVs.

## 7. Caveats

- **FA+DSG dual crosslink** (Dekker lab) rather than FA-only — may affect loop strength; A/B
  compartments agree strongly with `2-stage` RT (r = 0.71), so the channel is usable.
- **10.87 GB raw file kept** in `raw/H1/` (disk free after round: ~76 GiB of 96 GiB). It can be
  deleted once features are accepted (`raw/H1/.4DNFI82R42AD.download_state.json` is the resume state).
- Within-chromosome std of `HiC` varies 0.71 (chr2) … 1.92 (chr21/22) after genome-wide
  z-scoring (unit-norm per-chromosome eigenvectors); see §3. The training loader's train-only
  StandardScaler normalises the column, but a within-chrom scale difference remains.
- `hic_locoe50` and `hic_insul50` are weakly correlated with `2-stage` (|r| ≤ 0.35) — they are
  backups/exploratory; `hic_locoe50` is negatively signed by definition.
- 4DN bigWig tracks (`eig250`, `insul50`) are sparse: no records in centromeric/gap regions
  and at some chromosome starts (e.g. chr1 800–850 kb for insulation) → 0.0 with valid flag 0.
- The `hic_insul50` bigWig records are 5 kb blocks, occasionally starting off the 50 kb grid;
  binned via `record_start // 50000` (the test on record grid alignment is `start % 5000 == 0`).
  The binned `values(bins=…)` bigWig summary was not used because it did not match the
  nanmean of 5 kb records in a spot check.
- 4DN compartments bigWig values are not unit-norm eigenvectors (raw range −0.79…1.64); they
  were sign-oriented and z-scored here before use.
- No `target_*` column was used for anything (leakage-free orientation via `gene_density`,
  `2-stage` only as QC). `gene_density` and `2-stage` are existing inputs of the repo CSV.
- Chromosomes X/Y are absent from the CSV and out of scope (not computed).
- The `hic_eig100` eigenvector is derived from a `cis_only=False` balanced matrix (4DN global
  weights) — the matrix itself is cis (per-chromosome fetch), weights are the 4DN `weight` column.

## 8. Files

Created in round 2 (all under `transofritto/data/`):

- `hic/raw/H1/4DNFI82R42AD.mcool` (10.87 GB), `.4DNFI82R42AD.download_state.json`, `4DNFI82R42AD.download.log`, `nohup_download.log`
- `hic/raw/H1/4DNFI4C2O47L.bw`, `hic/raw/H1/4DNFIUK3UVZX.bw`
- `hic/scripts/download_h1_mcool.py`, `hic/scripts/extract_h1_hic_features.py`, `hic/scripts/verify_h1_augmented.py`
- `hic/features/H1_hic50kb.csv`, `hic/features/QC.json`, `hic/features/QC.md`, `hic/features/QC_verify.json`, `hic/features/eig100_per_chrom.json`, `hic/features/extract.log`
- `hic/features/H1_QC.md`, `H1_QC.json`, `H1_QC_verify.json`, `H1_eig100_per_chrom.json`, `H1_extract.log` — identical H1-prefixed copies (other agents write H9/HCT116/mESC/mNPC files, incl. `HCT116_*`, into the same `features/` folder in parallel; the copies make H1 recoverable if a generic name is overwritten)
- `H1_genomic_hic.csv`
- `hic/STATUS.json` (H1 status = done; merge-written so other cells' entries are preserved)
- `.ivmex/experiments/20261222-000355-h1-hic-eig100-features/{run.json,notes.md}` (experiment record)
