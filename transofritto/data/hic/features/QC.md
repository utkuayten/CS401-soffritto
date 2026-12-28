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





---

<!-- AGENT2-HIC-QC-START (H9, HCT116, mESC, mNPC) -->

# Round 2 — H9, HCT116, mESC, mNPC Hi-C channels (agent 2)

All four cell lines: same 50 kb contract as H1. Augmented CSVs `transofritto/data/{cell}_genomic_hic.csv` = repo CSV
(first 27 columns byte-identical) + `HiC` (= `hic_eig100`, zero-filled where invalid) + `HiC_locoe50` + `HiC_eig250`
[+ `HiC_eig250m`, `HiC_insul50` where available]. Feature CSVs `data/hic/features/{cell}_hic50kb.csv` also carry the
`*_valid` flags and `*_raw` columns (NaN where invalid, same values as the zero-filled column where valid).
Raw `.hic`/`.mcool` files are kept in `data/hic/raw/{cell}/` (≈ 40 GB in total; they can be deleted to reclaim disk).
Run logs: `data/hic/features/logs_agent2/` (copies of the `/private/tmp/ivmex/*.log` files referenced in `QC.json`). QC figure: `data/hic/features/qc_round2_agent2_eig100.png`.

| cell | primary dataset | normalize | res used | rows | HiC valid rows | r(HiC, 2-stage) | r(HiC, gene_density) | r(HiC_eig250, 2-stage) | r(HiC_locoe50, 2-stage) |
|---|---|---|---|---|---|---|---|---|---|
| H9 | GSE210524 (hic) | KR | (100000, 250000, 50000) bp | 52,773 | 52,736 | 0.713 | 0.331 | 0.724 | -0.224 |
| HCT116 | GSE310051 (hic) | KR | (100000, 250000, 50000) bp | 52,591 | 52,494 | 0.814 | 0.338 | 0.811 | -0.183 |
| mESC | 4DNFIC21MG3U (mcool) | weight | (100000, 250000, 50000) bp | 43,121 | 42,617 | 0.887 | 0.422 | 0.880 | -0.386 |
| mNPC | 4DNFIKK3QG34 (mcool) | weight | (100000, 250000, 50000) bp | 43,123 | 42,524 | 0.841 | 0.320 | 0.791 | -0.260 |

## H9 — GSE210524 (hic, hg38)

### Provenance

| Item | Value |
|---|---|
| Dataset | GEO GSE210524 (GSM6431769 + GSM6431770, WT undifferentiated H9 hESC, in situ Hi-C DpnII, HiC-Pro 2.10.0 -> Juicebox .hic, hg38; author-merged reps 2+3) |
| Accession | `GSE210524` |
| File | `GSE210524_H9.rep2rep3_allValidPairs.shuf522269193.hic` |
| Size | 2,131,408,440 bytes |
| md5 | `429bf71d6e32098eb519c9628fa6051f` — md5 computed locally after download (GEO publishes no md5); size matches HTTP Content-Length and round-1 DATASETS.json |
| URL | https://ftp.ncbi.nlm.nih.gov/geo/series/GSE210nnn/GSE210524/suppl/GSE210524_H9.rep2rep3_allValidPairs.shuf522269193.hic |
| Local raw path | `/Users/ozgun/ivmeX/Default Project/transofritto/data/hic/raw/H9/GSE210524_H9.rep2rep3_allValidPairs.shuf522269193.hic` (kept) |
| Normalization used | `KR` (available: KR, VC, VC_SQRT) |
| Resolutions used | [100000, 250000, 50000] bp (available: 5000, 10000, 25000, 50000, 100000, 250000, 500000, 1000000, 2500000) |
| Why this dataset | WT undifferentiated H9 hESC, hg38 .hic; verified locally with hictkpy: resolutions 5 kb-2.5 Mb and KR/VC/VC_SQRT normalizations present -> usable, so the 4DN MYL2-H2B-GFP knock-in mcool (8.80 GB) fallback was NOT needed |
| 250 kb feature source | matrix (250 kb eigenvector of the same .hic; no 4DN bigWig from this dataset exists) |

### Download & runtime

- Download: **78 s** at **27.5 MB/s** (6 parallel HTTP Range connections, `hic_download.py`); md5 verified after download.
- Feature extraction: **20.9 s** wall (hictkpy reads, `hic_features.py` [+ `bw_features.py` for the bigWig columns]).
- Algorithm: exactly the round-1 DISCOVERY.md §4 recipe — balanced cis matrix per chromosome; E(d)=nanmean of diagonal d; O/E = M/E(|i-j|); mask |i-j|<=2; coverage filter >= 10 % finite off-band partners; NaN->0; centre columns; C=corrcoef(rows); eigenvector of C with largest |eigenvalue|; z-score over kept 100 kb bins of that chromosome; sign flip per chromosome so that corr(eig, `2-stage` 100 kb mean) > 0; value(date)=eig[(date//100000)*100000]; invalid bins -> 0.0 with `hic_eig100_valid=0`.

### Per-chromosome `hic_eig100` (and 250 kb) QC

| chrom | CSV rows | eig100 kept/100kb bins | r(eig100, 2-stage) | r(eig100, gene_density) | flipped | eig250(matrix) r(2-stage) | locoe50 valid bins | locoe50 r(2-stage) |
|---|---|---|---|---|---|---|---|---|
| chr1 | 4,511 | 2274/2490 | 0.760 | 0.462 | yes | 0.752 | 4144 | -0.318 |
| chr2 | 4,631 | 2408/2422 | 0.778 | 0.428 | no | 0.788 | 4810 | -0.241 |
| chr3 | 3,794 | 1975/1983 | 0.792 | 0.480 | yes | 0.803 | 3565 | -0.362 |
| chr4 | 3,716 | 1895/1903 | 0.815 | 0.433 | no | 0.843 | 3772 | -0.202 |
| chr5 | 3,451 | 1782/1816 | 0.733 | 0.404 | yes | 0.750 | 3560 | -0.221 |
| chr6 | 3,342 | 1701/1709 | 0.820 | 0.444 | no | 0.827 | 3401 | -0.174 |
| chr7 | 3,074 | 1587/1594 | 0.642 | 0.333 | no | 0.645 | 3167 | -0.192 |
| chr8 | 2,803 | 1451/1452 | 0.791 | 0.445 | no | 0.809 | 2891 | -0.192 |
| chr9 | 2,204 | 1217/1384 | 0.329 | 0.115 | no | 0.355 | 2413 | -0.160 |
| chr10 | 2,615 | 1332/1338 | 0.746 | 0.408 | no | 0.746 | 2656 | -0.216 |
| chr11 | 2,607 | 1349/1351 | 0.775 | 0.388 | no | 0.788 | 2692 | -0.237 |
| chr12 | 2,588 | 1332/1333 | 0.757 | 0.502 | no | 0.765 | 2654 | -0.161 |
| chr13 | 1,921 | 963/1144 | 0.792 | 0.486 | yes | 0.809 | 1921 | -0.143 |
| chr14 | 1,715 | 886/1071 | 0.782 | 0.319 | no | 0.806 | 1769 | -0.277 |
| chr15 | 1,531 | 832/1020 | 0.791 | 0.315 | yes | 0.795 | 1527 | -0.238 |
| chr16 | 1,569 | 811/904 | 0.754 | 0.506 | no | 0.757 | 1601 | -0.288 |
| chr17 | 1,552 | 830/833 | 0.733 | 0.502 | no | 0.726 | 1648 | -0.281 |
| chr18 | 1,478 | 796/804 | 0.820 | 0.487 | yes | 0.830 | 1444 | -0.146 |
| chr19 | 1,082 | 560/587 | 0.547 | 0.133 | yes | 0.568 | 1114 | -0.314 |
| chr20 | 1,219 | 640/645 | 0.737 | 0.463 | yes | 0.739 | 1266 | -0.198 |
| chr21 | 687 | 379/468 | 0.055 | 0.175 | no | 0.624 | 742 | -0.211 |
| chr22 | 683 | 378/509 | 0.701 | 0.213 | yes | 0.720 | 749 | -0.317 |

### Genome-wide correlations (over rows where the feature is valid)

| column | valid rows | mean ± sd | r(2-stage) | r(gene_density) |
|---|---|---|---|---|
| HiC (=hic_eig100) | 52736 | 0.009 ± 1.003 | 0.713 | 0.331 |
| HiC_locoe50 | 51965 | -0.081 ± 0.472 | -0.223 | -0.107 |
| HiC_eig250 | 52763 | 0.013 ± 1.001 | 0.724 | 0.319 |

### Verification (row alignment, `finalize_cell.py`)

- rows repo CSV = aug CSV = **52,773** (expected 52,773) → match: **True**
- `chrom`,`date` identical row-by-row: **True**
- original 27 columns byte-identical to the repo CSV on every line (text prefix check): **True**; numeric equality: **True**
- appended columns ['HiC', 'HiC_locoe50', 'HiC_eig250']: NaN/Inf counts {'HiC': 0, 'HiC_locoe50': 0, 'HiC_eig250': 0}
- validity flag rows: {'hic_eig100_valid': 52736, 'hic_locoe50_valid': 51965, 'hic_eig250_valid': 52763}
- chr1 sanity: HiC r(2-stage)=0.758, r(gene_density)=0.393, mean=0.0003, sd=1.0033

### Caveats

- chr21 at 100 kb: the leading eigenvector does not track 2-stage (r=0.055) nor gene_density (r=0.175) and is anti-correlated with the 250 kb eigenvector (r=-0.27); the 250 kb eigenvector of the same file gives r(2-stage)=0.62 for chr21. Treat HiC on chr21 as unreliable; consider HiC_eig250 for chr21 or masking.
- chr9 at 100 kb is weaker than the rest (r=0.33, eig250 0.35); chr19 r=0.55 (r_gene_density 0.13) - sign flips were taken from 2-stage.
- normalization 'KR' (Juicebox Knight-Ruiz) instead of the 4DN 'weight' (ICE) used for H1/mESC/mNPC - balancing algorithm differs.
- The file contains chr1-22, X, Y, M (25 chroms); only chr1-22 are used (CSV has no X/Y).
- No insulation bigWig / no 4DN bigWig for this dataset -> hic_insul50 not computed for H9.

Files: `/Users/ozgun/ivmeX/Default Project/transofritto/data/hic/features/H9_hic50kb.csv`, `/Users/ozgun/ivmeX/Default Project/transofritto/data/H9_genomic_hic.csv`, `/Users/ozgun/ivmeX/Default Project/transofritto/data/hic/features/H9_QC.json`, `/Users/ozgun/ivmeX/Default Project/transofritto/data/hic/features/H9_qc.eig.json`, `/Users/ozgun/ivmeX/Default Project/transofritto/data/hic/features/H9_verify.json`.

## HCT116 — GSE310051 (hic, hg38)

### Provenance

| Item | Value |
|---|---|
| Dataset | GEO GSE310051 (GSM9287304-GSM9287307, WT HCT116 untreated control 0 h, in situ Hi-C, megaMap merged reps, hg38 (GRCh38)) |
| Accession | `GSE310051` |
| File | `GSE310051_STRS_HCT116_WT_control_0h_megaMap_inter_30.hic` |
| Size | 6,041,027,832 bytes |
| md5 | `6521e736e07d7e800741befe04651da3` — md5 computed locally after download (GEO publishes no md5); size matches HTTP Content-Length and round-1 DATASETS.json |
| URL | https://ftp.ncbi.nlm.nih.gov/geo/series/GSE310nnn/GSE310051/suppl/GSE310051_STRS_HCT116_WT_control_0h_megaMap_inter_30.hic |
| Local raw path | `/Users/ozgun/ivmeX/Default Project/transofritto/data/hic/raw/HCT116/GSE310051_STRS_HCT116_WT_control_0h_megaMap_inter_30.hic` (kept) |
| Normalization used | `KR` (available: KR, SCALE, VC, VC_SQRT) |
| Resolutions used | [100000, 250000, 50000] bp (available: 1000, 5000, 10000, 25000, 50000, 100000, 250000, 500000, 1000000, 2500000) |
| Why this dataset | deeper WT HCT116 hg38 .hic preferred over the shallow 4DN primary; verified locally with hictkpy: resolutions 1 kb-2.5 Mb, KR/SCALE/VC/VC_SQRT normalizations present -> usable |
| 250 kb feature source | matrix (250 kb eigenvector of the same .hic; the 4DN 250 kb compartments bigWig 4DNFIUDME6HK belongs to the shallow 4DN HCT116 set and was not mixed in) |

### Download & runtime

- Download: **207 s** at **29.2 MB/s** (6 parallel HTTP Range connections, `hic_download.py`); md5 verified after download.
- Feature extraction: **135.3 s** wall (hictkpy reads, `hic_features.py` [+ `bw_features.py` for the bigWig columns]).
- Algorithm: exactly the round-1 DISCOVERY.md §4 recipe — balanced cis matrix per chromosome; E(d)=nanmean of diagonal d; O/E = M/E(|i-j|); mask |i-j|<=2; coverage filter >= 10 % finite off-band partners; NaN->0; centre columns; C=corrcoef(rows); eigenvector of C with largest |eigenvalue|; z-score over kept 100 kb bins of that chromosome; sign flip per chromosome so that corr(eig, `2-stage` 100 kb mean) > 0; value(date)=eig[(date//100000)*100000]; invalid bins -> 0.0 with `hic_eig100_valid=0`.

### Per-chromosome `hic_eig100` (and 250 kb) QC

| chrom | CSV rows | eig100 kept/100kb bins | r(eig100, 2-stage) | r(eig100, gene_density) | flipped | eig250(matrix) r(2-stage) | locoe50 valid bins | locoe50 r(2-stage) |
|---|---|---|---|---|---|---|---|---|
| chr1 | 4,493 | 2282/2490 | 0.890 | 0.474 | yes | 0.896 | 4536 | -0.234 |
| chr2 | 4,631 | 2385/2422 | 0.874 | 0.371 | no | 0.892 | 4759 | -0.250 |
| chr3 | 3,793 | 1958/1983 | 0.872 | 0.466 | no | 0.874 | 3909 | -0.197 |
| chr4 | 3,714 | 1881/1903 | 0.630 | 0.295 | no | 0.653 | 3757 | -0.168 |
| chr5 | 3,448 | 1777/1816 | 0.804 | 0.317 | yes | 0.804 | 3543 | -0.175 |
| chr6 | 3,282 | 1689/1709 | 0.814 | 0.435 | yes | 0.820 | 3374 | -0.190 |
| chr7 | 3,071 | 1561/1594 | 0.882 | 0.364 | yes | 0.888 | 3113 | -0.275 |
| chr8 | 2,797 | 1428/1452 | 0.797 | 0.401 | no | 0.788 | 2847 | -0.172 |
| chr9 | 2,202 | 1167/1384 | 0.900 | 0.502 | yes | 0.900 | 2308 | -0.085 |
| chr10 | 2,615 | 1315/1338 | 0.875 | 0.427 | yes | 0.872 | 2624 | -0.255 |
| chr11 | 2,605 | 1325/1351 | 0.924 | 0.425 | yes | 0.929 | 2649 | -0.126 |
| chr12 | 2,582 | 1310/1333 | 0.917 | 0.526 | no | 0.920 | 2617 | -0.237 |
| chr13 | 1,917 | 974/1144 | 0.784 | 0.434 | yes | 0.772 | 1939 | 0.006 |
| chr14 | 1,671 | 886/1071 | 0.910 | 0.344 | yes | 0.908 | 1764 | -0.227 |
| chr15 | 1,531 | 818/1020 | 0.913 | 0.318 | no | 0.912 | 0 | – |
| chr16 | 1,557 | 788/904 | 0.924 | 0.524 | yes | 0.929 | 1559 | -0.167 |
| chr17 | 1,542 | 797/833 | 0.870 | 0.461 | yes | 0.867 | 1578 | -0.271 |
| chr18 | 1,477 | 755/804 | 0.851 | 0.484 | yes | 0.849 | 1504 | -0.057 |
| chr19 | 1,074 | 560/587 | 0.901 | 0.189 | yes | 0.904 | 1115 | -0.401 |
| chr20 | 1,219 | 627/645 | 0.910 | 0.478 | no | 0.907 | 1244 | -0.103 |
| chr21 | 687 | 368/468 | 0.883 | 0.488 | yes | 0.897 | 715 | 0.080 |
| chr22 | 683 | 369/509 | 0.876 | 0.391 | no | 0.906 | 727 | -0.096 |

### Genome-wide correlations (over rows where the feature is valid)

| column | valid rows | mean ± sd | r(2-stage) | r(gene_density) |
|---|---|---|---|---|
| HiC (=hic_eig100) | 52494 | 0.001 ± 1.004 | 0.813 | 0.337 |
| HiC_locoe50 | 52438 | -0.054 ± 0.430 | -0.184 | -0.077 |
| HiC_eig250 | 52566 | 0.003 ± 1.005 | 0.811 | 0.327 |

### Verification (row alignment, `finalize_cell.py`)

- rows repo CSV = aug CSV = **52,591** (expected 52,591) → match: **True**
- `chrom`,`date` identical row-by-row: **True**
- original 27 columns byte-identical to the repo CSV on every line (text prefix check): **True**; numeric equality: **True**
- appended columns ['HiC', 'HiC_locoe50', 'HiC_eig250']: NaN/Inf counts {'HiC': 0, 'HiC_locoe50': 0, 'HiC_eig250': 0}
- validity flag rows: {'hic_eig100_valid': 52494, 'hic_locoe50_valid': 52438, 'hic_eig250_valid': 52566}
- chr1 sanity: HiC r(2-stage)=0.888, r(gene_density)=0.403, mean=0.0045, sd=1.0035

### Caveats

- The .hic contains 455 chromosome entries (chr1-22, X, Y + alt/random scaffolds); only chr1-22 used; bin offsets computed from the file's chromosome order (sum of ceil(size/res) == nbins verified).
- hictkpy File.weights() is slow on this 455-chrom .hic (~35-70 s per resolution) -> cached once per resolution.
- chr15 at 50 kb: the KR weight vector is all-NaN (KR balancing failed for that chromosome at 50 kb) -> hic_locoe50 for chr15 rows computed with the SCALE normalization at 50 kb (1,530/1,531 rows valid; r(2-stage)=-0.216, consistent with other chromosomes) and flagged in QC. hic_eig100 / hic_eig250 for chr15 are normal (KR).
- chr4 is the weakest eig100 chromosome (r=0.63); chr16 the best (0.92).
- Validation of the implementation: the pipeline was run on the 4DN HCT116 mcool 4DNFIP8RKGDG (458 MB, md5 4b6ee037b7ffdf9b9618c1c2f610001d OK; kept as fallback in raw/HCT116/4DNFIP8RKGDG_4DN_HCT116.mcool) and reproduced the round-1 anchor exactly: chr1 100 kb kept 2181/2490, r(2-stage)=0.8523, r(gene_density)=0.4610; eig250 r=0.8766 (DISCOVERY.md: 2181/2490, 0.852, 0.461, 0.877).
- No same-dataset insulation bigWig -> hic_insul50 not computed for HCT116.
- normalization 'KR' instead of 4DN 'weight'.

Files: `/Users/ozgun/ivmeX/Default Project/transofritto/data/hic/features/HCT116_hic50kb.csv`, `/Users/ozgun/ivmeX/Default Project/transofritto/data/HCT116_genomic_hic.csv`, `/Users/ozgun/ivmeX/Default Project/transofritto/data/hic/features/HCT116_QC.json`, `/Users/ozgun/ivmeX/Default Project/transofritto/data/hic/features/HCT116_qc.eig.json`, `/Users/ozgun/ivmeX/Default Project/transofritto/data/hic/features/HCT116_verify.json`.

## mESC — 4DNFIC21MG3U (mcool, mm10)

### Provenance

| Item | Value |
|---|---|
| Dataset | 4DN 4DNESDXUWBD9 (Cavalli lab, Oct4-GFP mESC Oct4GiP 129Ola, GFP+ and G0/G1 FACS-sorted pools, in situ Hi-C DpnII, GRCm38) |
| Accession | `4DNFIC21MG3U` |
| File | `4DNFIC21MG3U.mcool` |
| Size | 12,551,353,248 bytes |
| md5 | `dda4ed67a1179f917721fb81b1adebe0` — matches 4DN metadata (DATASETS.json / file_metadata_cache.json) and round-1 manifest |
| URL | https://4dn-open-data-public.s3.amazonaws.com/fourfront-webprod/wfoutput/2b448d99-d3fb-4bb9-a126-386ccb99a6fd/4DNFIC21MG3U.mcool |
| Local raw path | `/Users/ozgun/ivmeX/Default Project/transofritto/data/hic/raw/mESC/4DNFIC21MG3U.mcool` (kept) |
| Normalization used | `weight` (available: KR, VC, VC_SQRT, weight) |
| Resolutions used | [100000, 250000, 50000] bp (available: 1000, 2000, 5000, 10000, 25000, 50000, 100000, 250000, 500000, 1000000, 2500000, 5000000, 10000000) |
| Why this dataset | 4DN primary mcool (round-1 choice); 13 resolutions 1 kb-10 Mb, normalization 'weight' = 4DN ICE weights (multiplicative, identical to cooler balance=True 'weight' column; verified pixel-wise) |
| 250 kb feature source | 4DN 250 kb compartments bigWig 4DNFI92FVZRB (same convention as H1); matrix-derived 250 kb eigenvector from the mcool kept as extra column hic_eig250m |

Auxiliary 4DN bigWigs (same experiment set, md5 verified):

| File | Accession | Size | md5 |
|---|---|---|---|
| compartments_250kb | `4DNFI92FVZRB` | 193,138 B | `1fa43b247c86c7bfbde9089c4d5ae22f` ✔ |
| insulation_5kb | `4DNFIMVJ2YV3` | 7,608,003 B | `7d3cf6295bad8f86e08541b1f8a5992e` ✔ |

### Download & runtime

- Download: **246 s** at **51.0 MB/s** (6 parallel HTTP Range connections, `hic_download.py`); md5 verified after download.
- Feature extraction: **28.1 s** wall (hictkpy reads, `hic_features.py` [+ `bw_features.py` for the bigWig columns]).
- Algorithm: exactly the round-1 DISCOVERY.md §4 recipe — balanced cis matrix per chromosome; E(d)=nanmean of diagonal d; O/E = M/E(|i-j|); mask |i-j|<=2; coverage filter >= 10 % finite off-band partners; NaN->0; centre columns; C=corrcoef(rows); eigenvector of C with largest |eigenvalue|; z-score over kept 100 kb bins of that chromosome; sign flip per chromosome so that corr(eig, `2-stage` 100 kb mean) > 0; value(date)=eig[(date//100000)*100000]; invalid bins -> 0.0 with `hic_eig100_valid=0`.

### Per-chromosome `hic_eig100` (and 250 kb) QC

| chrom | CSV rows | eig100 kept/100kb bins | r(eig100, 2-stage) | r(eig100, gene_density) | flipped | eig250(matrix) r(2-stage) | locoe50 valid bins | locoe50 r(2-stage) |
|---|---|---|---|---|---|---|---|---|
| chr1 | 3,753 | 1915/1955 | 0.903 | 0.538 | no | 0.908 | 3824 | -0.381 |
| chr2 | 2,961 | 1747/1822 | 0.925 | 0.446 | no | 0.923 | 3490 | -0.389 |
| chr3 | 2,645 | 1559/1601 | 0.889 | 0.573 | yes | 0.893 | 3109 | -0.376 |
| chr4 | 2,969 | 1464/1566 | 0.924 | 0.581 | no | 0.931 | 2918 | -0.346 |
| chr5 | 2,936 | 1441/1519 | 0.930 | 0.547 | no | 0.933 | 2873 | -0.404 |
| chr6 | 2,655 | 1455/1498 | 0.899 | 0.339 | no | 0.902 | 2899 | -0.363 |
| chr7 | 2,484 | 1279/1455 | 0.898 | 0.455 | yes | 0.911 | 2545 | -0.415 |
| chr8 | 2,471 | 1238/1295 | 0.910 | 0.568 | no | 0.920 | 2472 | -0.439 |
| chr9 | 2,070 | 1203/1246 | 0.920 | 0.473 | yes | 0.925 | 2405 | -0.464 |
| chr10 | 2,149 | 1264/1307 | 0.891 | 0.482 | no | 0.895 | 2524 | -0.387 |
| chr11 | 2,163 | 1183/1221 | 0.900 | 0.582 | no | 0.899 | 2364 | -0.516 |
| chr12 | 2,032 | 1101/1202 | 0.916 | 0.362 | no | 0.926 | 2205 | -0.337 |
| chr13 | 2,204 | 1134/1205 | 0.824 | 0.399 | yes | 0.821 | 2269 | -0.333 |
| chr14 | 2,035 | 1127/1250 | 0.914 | 0.468 | no | 0.918 | 2245 | -0.357 |
| chr15 | 1,664 | 1006/1041 | 0.925 | 0.618 | no | 0.933 | 2010 | -0.359 |
| chr16 | 1,692 | 947/983 | 0.920 | 0.535 | no | 0.937 | 1893 | -0.330 |
| chr17 | 1,759 | 899/950 | 0.914 | 0.534 | yes | 0.919 | 1793 | -0.453 |
| chr18 | 1,472 | 876/908 | 0.890 | 0.360 | yes | 0.899 | 1744 | -0.400 |
| chr19 | 1,007 | 577/615 | 0.872 | 0.424 | yes | 0.892 | 1152 | -0.371 |

### Genome-wide correlations (over rows where the feature is valid)

| column | valid rows | mean ± sd | r(2-stage) | r(gene_density) |
|---|---|---|---|---|
| HiC (=hic_eig100) | 42617 | 0.024 ± 0.999 | 0.884 | 0.414 |
| HiC_locoe50 | 42569 | -0.085 ± 0.504 | -0.385 | -0.205 |
| HiC_eig250 | 42646 | 0.022 ± 0.999 | 0.880 | 0.428 |
| HiC_eig250m | 42646 | 0.022 ± 0.998 | 0.878 | 0.398 |
| HiC_insul50 | 42074 | -0.011 ± 0.237 | 0.219 | 0.069 |

### Verification (row alignment, `finalize_cell.py`)

- rows repo CSV = aug CSV = **43,121** (expected 43,121) → match: **True**
- `chrom`,`date` identical row-by-row: **True**
- original 27 columns byte-identical to the repo CSV on every line (text prefix check): **True**; numeric equality: **True**
- appended columns ['HiC', 'HiC_locoe50', 'HiC_eig250', 'HiC_eig250m', 'HiC_insul50']: NaN/Inf counts {'HiC': 0, 'HiC_locoe50': 0, 'HiC_eig250': 0, 'HiC_eig250m': 0, 'HiC_insul50': 0}
- validity flag rows: {'hic_eig100_valid': 42617, 'hic_locoe50_valid': 42569, 'hic_eig250_valid': 42646, 'hic_eig250m_valid': 42646, 'hic_insul50_valid': 42074}
- chr1 sanity: HiC r(2-stage)=0.900, r(gene_density)=0.463, mean=0.0017, sd=1.0011

### Caveats

- FACS-gated pools (GFP+ cycling + G0/G1) per the 4DN experiment set; same lab/protocol as mNPC.
- hic_insul50 from the 5 kb insulation bigWig: 710 rows have <10 records in the 50 kb bin (edges/gaps); 1,047 rows have no record -> 0.0 + valid=0.
- 4DN insulation bigWig records start at arbitrary 5 kb offsets (e.g. chr1 3,165,000) -> averaged by record start // 50000.
- HiC_eig250 (bigWig) = sign-oriented (no chromosome needed a flip: raw 4DN signs already positive, same as H1) and z-scored genome-wide across the finite 250 kb bins (raw mean/sd in bigwig_qc.comp.z_score; same convention as H1); r(2-stage)=0.880, r(gene_density)=0.428. HiC_eig250m (matrix, per-chrom z-score) r(2-stage)=0.878. The two agree at r=0.957.

Files: `/Users/ozgun/ivmeX/Default Project/transofritto/data/hic/features/mESC_hic50kb.csv`, `/Users/ozgun/ivmeX/Default Project/transofritto/data/mESC_genomic_hic.csv`, `/Users/ozgun/ivmeX/Default Project/transofritto/data/hic/features/mESC_QC.json`, `/Users/ozgun/ivmeX/Default Project/transofritto/data/hic/features/mESC_qc.eig.json`, `/Users/ozgun/ivmeX/Default Project/transofritto/data/hic/features/mESC_verify.json`.

## mNPC — 4DNFIKK3QG34 (mcool, mm10)

### Provenance

| Item | Value |
|---|---|
| Dataset | 4DN 4DNESJ9SIAV5 (Cavalli lab, 46C Sox1-GFP in-vitro differentiated mouse neural progenitors, GFP+ and G0/G1 FACS-sorted, in situ Hi-C DpnII, GRCm38) |
| Accession | `4DNFIKK3QG34` |
| File | `4DNFIKK3QG34.mcool` |
| Size | 21,119,312,962 bytes |
| md5 | `e009b474c6e80015593d531eaddc4742` — matches 4DN metadata (DATASETS.json / file_metadata_cache.json) and round-1 manifest |
| URL | https://4dn-open-data-public.s3.amazonaws.com/fourfront-webprod/wfoutput/11b262de-9ac6-49e8-ae32-28771940ba04/4DNFIKK3QG34.mcool |
| Local raw path | `/Users/ozgun/ivmeX/Default Project/transofritto/data/hic/raw/mNPC/4DNFIKK3QG34.mcool` (kept) |
| Normalization used | `weight` (available: KR, VC, VC_SQRT, weight) |
| Resolutions used | [100000, 250000, 50000] bp (available: 1000, 2000, 5000, 10000, 25000, 50000, 100000, 250000, 500000, 1000000, 2500000, 5000000, 10000000) |
| Why this dataset | 4DN primary mcool (round-1 preferred, 21.12 GB) downloaded in 385 s at 54.8 MB/s -> the GEO GSE303981 alternate .hic (1.58 GB) was NOT needed |
| 250 kb feature source | 4DN 250 kb compartments bigWig 4DNFIRPD9QXK (same convention as H1); matrix-derived 250 kb eigenvector kept as extra column hic_eig250m |

Auxiliary 4DN bigWigs (same experiment set, md5 verified):

| File | Accession | Size | md5 |
|---|---|---|---|
| compartments_250kb | `4DNFIRPD9QXK` | 192,785 B | `e109a5c11af9b09b644d57a5bddedda5` ✔ |
| insulation_5kb | `4DNFIH9WBT2J` | 7,570,464 B | `06689aacd25c4a5c6999f277139b08cb` ✔ |

### Download & runtime

- Download: **385 s** at **54.8 MB/s** (6 parallel HTTP Range connections, `hic_download.py`); md5 verified after download.
- Feature extraction: **28.1 s** wall (hictkpy reads, `hic_features.py` [+ `bw_features.py` for the bigWig columns]).
- Algorithm: exactly the round-1 DISCOVERY.md §4 recipe — balanced cis matrix per chromosome; E(d)=nanmean of diagonal d; O/E = M/E(|i-j|); mask |i-j|<=2; coverage filter >= 10 % finite off-band partners; NaN->0; centre columns; C=corrcoef(rows); eigenvector of C with largest |eigenvalue|; z-score over kept 100 kb bins of that chromosome; sign flip per chromosome so that corr(eig, `2-stage` 100 kb mean) > 0; value(date)=eig[(date//100000)*100000]; invalid bins -> 0.0 with `hic_eig100_valid=0`.

### Per-chromosome `hic_eig100` (and 250 kb) QC

| chrom | CSV rows | eig100 kept/100kb bins | r(eig100, 2-stage) | r(eig100, gene_density) | flipped | eig250(matrix) r(2-stage) | locoe50 valid bins | locoe50 r(2-stage) |
|---|---|---|---|---|---|---|---|---|
| chr1 | 3,753 | 1913/1955 | 0.891 | 0.424 | no | 0.888 | 3815 | -0.212 |
| chr2 | 2,961 | 1743/1822 | 0.877 | 0.400 | yes | 0.874 | 3485 | -0.275 |
| chr3 | 2,645 | 1555/1601 | 0.847 | 0.464 | no | 0.846 | 3106 | -0.255 |
| chr4 | 2,970 | 1449/1566 | 0.888 | 0.496 | no | 0.892 | 2893 | -0.227 |
| chr5 | 2,936 | 1440/1519 | 0.908 | 0.508 | yes | 0.908 | 2873 | -0.274 |
| chr6 | 2,655 | 1454/1498 | 0.892 | 0.233 | yes | 0.899 | 2894 | -0.244 |
| chr7 | 2,484 | 1262/1455 | 0.756 | 0.035 | yes | 0.749 | 2518 | -0.250 |
| chr8 | 2,471 | 1237/1295 | 0.886 | 0.462 | no | 0.892 | 2465 | -0.311 |
| chr9 | 2,070 | 1202/1246 | 0.863 | 0.362 | yes | 0.864 | 2404 | -0.320 |
| chr10 | 2,149 | 1264/1307 | 0.864 | 0.417 | yes | 0.865 | 2523 | -0.275 |
| chr11 | 2,163 | 1181/1221 | 0.864 | 0.537 | no | 0.866 | 2363 | -0.376 |
| chr12 | 2,032 | 1095/1202 | 0.846 | 0.266 | yes | 0.853 | 2185 | -0.216 |
| chr13 | 2,204 | 1128/1205 | 0.713 | 0.107 | no | 0.716 | 2244 | -0.251 |
| chr14 | 2,036 | 1123/1250 | 0.877 | 0.379 | yes | 0.881 | 2240 | -0.231 |
| chr15 | 1,664 | 1005/1041 | 0.916 | 0.618 | no | 0.925 | 2006 | -0.280 |
| chr16 | 1,692 | 946/983 | 0.856 | 0.487 | no | 0.867 | 1892 | -0.246 |
| chr17 | 1,759 | 895/950 | 0.883 | 0.443 | no | 0.888 | 1789 | -0.362 |
| chr18 | 1,472 | 874/908 | 0.806 | 0.134 | no | 0.812 | 1741 | -0.228 |
| chr19 | 1,007 | 574/615 | 0.821 | 0.307 | yes | 0.819 | 1146 | -0.243 |

### Genome-wide correlations (over rows where the feature is valid)

| column | valid rows | mean ± sd | r(2-stage) | r(gene_density) |
|---|---|---|---|---|
| HiC (=hic_eig100) | 42524 | 0.031 ± 0.990 | 0.836 | 0.314 |
| HiC_locoe50 | 42463 | -0.087 ± 0.514 | -0.259 | -0.148 |
| HiC_eig250 | 42557 | 0.029 ± 0.989 | 0.791 | 0.285 |
| HiC_eig250m | 42557 | 0.029 ± 0.991 | 0.834 | 0.299 |
| HiC_insul50 | 41918 | -0.029 ± 0.254 | 0.091 | -0.015 |

### Verification (row alignment, `finalize_cell.py`)

- rows repo CSV = aug CSV = **43,123** (expected 43,123) → match: **True**
- `chrom`,`date` identical row-by-row: **True**
- original 27 columns byte-identical to the repo CSV on every line (text prefix check): **True**; numeric equality: **True**
- appended columns ['HiC', 'HiC_locoe50', 'HiC_eig250', 'HiC_eig250m', 'HiC_insul50']: NaN/Inf counts {'HiC': 0, 'HiC_locoe50': 0, 'HiC_eig250': 0, 'HiC_eig250m': 0, 'HiC_insul50': 0}
- validity flag rows: {'hic_eig100_valid': 42524, 'hic_locoe50_valid': 42463, 'hic_eig250_valid': 42557, 'hic_eig250m_valid': 42557, 'hic_insul50_valid': 41918}
- chr1 sanity: HiC r(2-stage)=0.888, r(gene_density)=0.365, mean=0.0050, sd=0.9981

### Caveats

- In-vitro differentiated NPCs, GFP+/G0G1 FACS-sorted; same lab/publication as mESC.
- HiC_eig250 from the 4DN compartments bigWig (sign-oriented, no flips needed; z-scored genome-wide across the finite 250 kb bins, same convention as H1) is weaker here (r(2-stage)=0.791, r(gene_density)=0.285) than the matrix-derived HiC_eig250m (r=0.834, r(gene_density)=0.299); r(eig250, eig250m)=0.912. Consider HiC_eig250m as the 250 kb candidate for mNPC.
- hic_insul50: 904 rows have <10 records in the 50 kb bin; 1,205 rows have no record -> 0.0 + valid=0.
- chr13 is the weakest eig100 chromosome (r=0.71); chr15 the best (0.92).

Files: `/Users/ozgun/ivmeX/Default Project/transofritto/data/hic/features/mNPC_hic50kb.csv`, `/Users/ozgun/ivmeX/Default Project/transofritto/data/mNPC_genomic_hic.csv`, `/Users/ozgun/ivmeX/Default Project/transofritto/data/hic/features/mNPC_QC.json`, `/Users/ozgun/ivmeX/Default Project/transofritto/data/hic/features/mNPC_qc.eig.json`, `/Users/ozgun/ivmeX/Default Project/transofritto/data/hic/features/mNPC_verify.json`.

<!-- AGENT2-HIC-QC-END -->

<!-- ROUND3-EIG50-START -->
## Round 3 — 50 kb eigenvector (`hic_eig50`)

Generated 2026-12-22T12:11:55+03:00. Full details: [`EIG50_SUMMARY.md`](EIG50_SUMMARY.md), per-cell machine-readable QC: `{cell}_qc.eig50.json`; figure `eig50_diagnostic_chr1.png`. Columns added: `hic_eig50_raw,hic_eig50,hic_eig50_valid` at end of `{cell}_hic50kb.csv`; `HiC_eig50` at end of `data/{cell}_genomic_hic.csv` (existing columns unchanged).

| cell | valid rows | valid % | mean ± sd | r(eig50, 2-stage) | r(eig50, eig100) | r(eig50, gene_density) | min per-chrom r(2-stage) | flagged (r<0.4) | runtime (s) |
|---|---:|---:|---|---:|---:|---:|---|---|---:|
| H1 | 51,685/52,770 | 97.94% | -0.0041 ± 0.9995 | 0.732 | 0.960 | 0.361 | chr7 0.647 | none | 110.8 |
| H9 | 51,979/52,773 | 98.50% | 0.0067 ± 0.9982 | 0.657 | 0.926 | 0.321 | chr21 0.018 | chr4=0.177, chr9=0.312, chr21=0.018 | 103.8 |
| HCT116 | 52,444/52,591 | 99.72% | 0.0010 ± 1.0054 | 0.801 | 0.985 | 0.341 | chr4 0.581 | none | 156.8 |
| mESC | 42,582/43,121 | 98.75% | 0.0243 ± 1.0066 | 0.891 | 0.990 | 0.437 | chr13 0.829 | none | 73.6 |
| mNPC | 42,479/43,123 | 98.51% | 0.0331 ± 0.9977 | 0.844 | 0.993 | 0.335 | chr13 0.721 | none | 74.9 |

- H9 chr4 is unreliable at 50 kb (r=0.177 with 2-stage, r=0.247 with eig100; near-degenerate top eigenvalues 56.1 vs 47.7; rank-2 eigenvector gives |r|=0.781 with 2-stage / 0.954 with eig100). H9 chr9 r=0.312 and chr21 r=0.018 are weak (chr21 known weak at 100 kb too, r=0.055; eig250 r=0.624 usable).
- HCT116 chr15: KR weights all-NaN at 50 kb → eig50 computed with SCALE fallback (r(2-stage)=0.868); flagged in `HCT116_qc.eig50.json`.
- Validation: all 5 cells rows feat=aug=repo; `chrom`,`date` identical; repo 27 columns and pre-existing feature/augmented columns byte-identical + numerically identical; `HiC_eig50` finite (0 NaN/Inf), zero only where valid=0; valid rows zero-valued = 0; per-cell valid mean ± sd reported above (per-chromosome z-score recipe, genome-wide mean ≈0, sd ≈1).
- `HiC` (=hic_eig100) unchanged. `HiC_eig50` is a drop-in 10th feature, with the H9 chr4/chr9/chr21 caveats above.
<!-- ROUND3-EIG50-END -->
