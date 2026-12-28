# Round 3 — 50 kb A/B compartment eigenvector (`hic_eig50`)

Generated 2026-12-22T12:11:55+03:00. Script: `data/hic/scripts/hic_features_eig50.py` (compute) + `data/hic/scripts/assemble_eig50.py` (validation + merge).

Recipe (identical to `hic_eig100` but on the **50 kb balanced cis matrix**, per chromosome): `compartment_eig(M50, ignore_diags=2, min_cov=0.10)` from `hic_features.py` (E(d)=nanmean of diagonal d, O/E=M/E(|i-j|), mask |i-j|<=2, keep bins with >=10% finite off-band partners, NaN->0, column-centre, correlation matrix over kept bins, eigenvector of largest |eigenvalue|, z-score over kept 50 kb bins of that chromosome); sign oriented per chromosome so Pearson r(eig, `2-stage`) > 0 (no `target_*` used); mapped to CSV rows by `date // 50000` (verified against hictkpy 50 kb bin starts). Bins not kept/masked: NaN in `hic_eig50_raw`, 0.0 in `hic_eig50`, `hic_eig50_valid=0`. Memory: one chromosome at a time, `OPENBLAS_NUM_THREADS=1`, `gc.collect()` per chromosome; peak RSS ~1.4–2.0 GB across cells.

Files: `data/hic/features/{cell}_hic50kb.csv` (+ `hic_eig50_raw,hic_eig50,hic_eig50_valid` at end), `data/{cell}_genomic_hic.csv` (+ `HiC_eig50` at end), `data/hic/features/{cell}_qc.eig50.json`, figure `data/hic/features/eig50_diagnostic_chr1.png`.

## Overall summary

| cell | rows | valid rows | valid % | mean ± sd (valid) | r(eig50, 2-stage) | r(eig50, eig100) | r(eig50, gene_density) | r(eig50, eig250) | min per-chrom r(2-stage) | max per-chrom r(2-stage) | flagged chroms (r<0.4) | runtime (s) |
|---|---:|---:|---:|---|---:|---:|---:|---:|---|---|---|---:|
| H1 | 52,770 | 51,685 | 97.94% | -0.0041 ± 0.9995 | 0.732 | 0.960 | 0.361 | 0.953 | chr7 0.647 | chr21 0.877 | none | 110.8 |
| H9 | 52,773 | 51,979 | 98.50% | 0.0067 ± 0.9982 | 0.657 | 0.926 | 0.321 | 0.889 | chr21 0.018 | chr18 0.830 | chr4=0.177, chr9=0.312, chr21=0.018 | 103.8 |
| HCT116 | 52,591 | 52,444 | 99.72% | 0.0010 ± 1.0054 | 0.801 | 0.985 | 0.341 | 0.954 | chr4 0.581 | chr11 0.919 | none | 156.8 |
| mESC | 43,121 | 42,582 | 98.75% | 0.0243 ± 1.0066 | 0.891 | 0.990 | 0.437 | 0.944 | chr13 0.829 | chr5 0.931 | none | 73.6 |
| mNPC | 43,123 | 42,479 | 98.51% | 0.0331 ± 0.9977 | 0.844 | 0.993 | 0.335 | 0.912 | chr13 0.721 | chr5 0.912 | none | 74.9 |

Genome-wide correlations are Pearson r over CSV rows where `hic_eig50_valid=1` (and the paired feature is valid/finite). Mean/sd are over valid rows; z-scoring is per chromosome over kept 50 kb bins (existing recipe), so per-chrom means are ~0 and per-chrom sd ~1 while genome-wide mean/sd stay near 0/1 (weighted across valid bins).

## Flagged / special chromosomes

- **H9 chr4 — flagged, UNRELIABLE at 50 kb**: r(eig50, 2-stage) = **0.177**, r(eig50, eig100) = **0.247**, r(eig50, gene_density) = 0.090. Diagnosis: the top two correlation-matrix eigenvalues are nearly degenerate (λ1=56.1, frac 0.0149; λ2=47.7, frac 0.0126) and the rank-1 eigenvector is not the A/B mode; the rank-2 eigenvector tracks 2-stage at |r|=0.781 and eig100 at 0.954 (opposite sign) → degenerate-mode ordering issue, not a mapping bug. eig100 (r=0.815) and eig250 are fine; consider masking H9 chr4 `HiC_eig50` or using `HiC_eig250`/`eig100` for chr4.
- **H9 chr9 — flagged (weak)**: r(eig50, 2-stage) = **0.312**, r(eig50, eig100) = 0.812, r(eig50, gene_density) = 0.145. Consistent with the known weak chr9 at 100 kb (r=0.329); same biology/sparsity, 50 kb tracks eig100.
- **H9 chr21 — flagged (unreliable, known)**: r(eig50, 2-stage) = **0.018**, r(eig50, eig100) = 0.812, r(eig50, gene_density) = 0.092, r(eig50, eig250) = -0.271. Same chromosome flagged in Round 2 for eig100 (r=0.055); both eig100 and eig50 are unreliable on H9 chr21, while eig250 is usable (r(2-stage)=0.624, n_keep=156).
- **HCT116 chr15 — fallback SCALE at 50 kb**: KR weights are all-NaN on chr15 at 50 kb (0 finite weights; same issue as Round 2 locoe50). `hic_eig50` for chr15 was computed with the `SCALE` normalization (valid rows 1,530/1,531; r(2-stage)=0.868, r(gene_density)=0.275). Flagged in QC (`normalization_used=SCALE`, `fallback_used=SCALE`); eig100/eig250 for chr15 remain KR and are normal. HCT116 weakest other chromosome: chr4 r=0.581.
- **H1 chr7** (r=0.647) and **mNPC chr13** (r=0.721) are the weakest non-flagged chromosomes, consistent with their Round-2 eig100 weakness (H1 chr7 0.756; mNPC chr13 0.71).

## Per-chromosome detail (all cells)

### H1

| chrom | kept/50kb bins | valid/csv rows | r(eig50, 2-stage) | r(eig50, gene_density) | r(eig50, eig100) | flipped | normalization |
|---|---:|---:|---:|---:|---:|---|---|
| chr1 | 4341/4980 | 4334/4509 | 0.749 | 0.396 | 0.995 | no | weight |
| chr2 | 4635/4844 | 4592/4631 | 0.700 | 0.377 | 0.995 | no | weight |
| chr3 | 3889/3966 | 3782/3794 | 0.761 | 0.412 | 0.994 | yes | weight |
| chr4 | 3733/3805 | 3708/3716 | 0.832 | 0.381 | 0.992 | yes | weight |
| chr5 | 3471/3631 | 3416/3451 | 0.724 | 0.373 | 0.992 | yes | weight |
| chr6 | 3329/3417 | 3301/3342 | 0.804 | 0.432 | 0.993 | no | weight |
| chr7 | 2993/3187 | 2972/3074 | 0.647 | 0.282 | 0.992 | no | weight |
| chr8 | 2804/2903 | 2779/2803 | 0.762 | 0.386 | 0.993 | yes | weight |
| chr9 | 2166/2768 | 2149/2204 | 0.773 | 0.443 | 0.994 | yes | weight |
| chr10 | 2537/2676 | 2535/2615 | 0.704 | 0.358 | 0.992 | yes | weight |
| chr11 | 2558/2702 | 2539/2607 | 0.786 | 0.376 | 0.991 | yes | weight |
| chr12 | 2587/2666 | 2562/2588 | 0.740 | 0.435 | 0.992 | no | weight |
| chr13 | 1898/2288 | 1894/1921 | 0.785 | 0.435 | 0.993 | no | weight |
| chr14 | 1729/2141 | 1701/1715 | 0.770 | 0.335 | 0.992 | no | weight |
| chr15 | 1534/2040 | 1515/1531 | 0.815 | 0.301 | 0.993 | yes | weight |
| chr16 | 1438/1807 | 1435/1569 | 0.856 | 0.500 | 0.993 | no | weight |
| chr17 | 1505/1666 | 1493/1552 | 0.807 | 0.455 | 0.990 | no | weight |
| chr18 | 1470/1608 | 1457/1478 | 0.791 | 0.410 | 0.993 | no | weight |
| chr19 | 1070/1173 | 1054/1082 | 0.803 | 0.177 | 0.988 | no | weight |
| chr20 | 1178/1289 | 1176/1219 | 0.760 | 0.404 | 0.994 | no | weight |
| chr21 | 649/935 | 643/687 | 0.877 | 0.450 | 0.994 | yes | weight |
| chr22 | 653/1017 | 648/682 | 0.747 | 0.229 | 0.965 | yes | weight |

### H9

| chrom | kept/50kb bins | valid/csv rows | r(eig50, 2-stage) | r(eig50, gene_density) | r(eig50, eig100) | flipped | normalization |
|---|---:|---:|---:|---:|---:|---|---|
| chr1 | 4149/4980 | 4144/4511 | 0.750 | 0.397 | 0.986 | no | KR |
| chr2 | 4811/4844 | 4631/4631 | 0.771 | 0.377 | 0.988 | yes | KR |
| chr3 | 3567/3966 | 3483/3794 | 0.778 | 0.401 | 0.989 | no | KR |
| chr4 | 3773/3805 | 3716/3716 | 0.177 | 0.090 | 0.247 | yes | KR |
| chr5 | 3562/3631 | 3451/3451 | 0.721 | 0.353 | 0.981 | yes | KR |
| chr6 | 3402/3417 | 3338/3342 | 0.812 | 0.392 | 0.988 | no | KR |
| chr7 | 3168/3187 | 3071/3074 | 0.639 | 0.295 | 0.987 | yes | KR |
| chr8 | 2892/2903 | 2801/2803 | 0.776 | 0.382 | 0.978 | no | KR |
| chr9 | 2415/2768 | 2201/2204 | 0.312 | 0.145 | 0.812 | yes | KR |
| chr10 | 2657/2676 | 2608/2615 | 0.746 | 0.354 | 0.989 | no | KR |
| chr11 | 2693/2702 | 2605/2607 | 0.763 | 0.351 | 0.988 | no | KR |
| chr12 | 2655/2666 | 2588/2588 | 0.749 | 0.452 | 0.989 | yes | KR |
| chr13 | 1922/2288 | 1916/1921 | 0.783 | 0.421 | 0.987 | no | KR |
| chr14 | 1770/2141 | 1714/1715 | 0.766 | 0.275 | 0.984 | yes | KR |
| chr15 | 1528/2040 | 1510/1531 | 0.791 | 0.285 | 0.977 | yes | KR |
| chr16 | 1603/1807 | 1559/1569 | 0.753 | 0.445 | 0.973 | yes | KR |
| chr17 | 1649/1666 | 1546/1552 | 0.736 | 0.433 | 0.983 | yes | KR |
| chr18 | 1446/1608 | 1436/1478 | 0.830 | 0.418 | 0.982 | no | KR |
| chr19 | 1116/1173 | 1082/1082 | 0.540 | 0.122 | 0.986 | no | KR |
| chr20 | 1267/1289 | 1216/1219 | 0.743 | 0.406 | 0.987 | no | KR |
| chr21 | 744/935 | 683/687 | 0.018 | 0.092 | 0.812 | no | KR |
| chr22 | 751/1017 | 680/683 | 0.653 | 0.191 | 0.919 | no | KR |

### HCT116

| chrom | kept/50kb bins | valid/csv rows | r(eig50, 2-stage) | r(eig50, gene_density) | r(eig50, eig100) | flipped | normalization |
|---|---:|---:|---:|---:|---:|---|---|
| chr1 | 4538/4980 | 4459/4493 | 0.874 | 0.408 | 0.982 | no | KR |
| chr2 | 4761/4844 | 4631/4631 | 0.843 | 0.317 | 0.986 | yes | KR |
| chr3 | 3911/3966 | 3793/3793 | 0.855 | 0.408 | 0.988 | no | KR |
| chr4 | 3759/3805 | 3714/3714 | 0.581 | 0.246 | 0.983 | yes | KR |
| chr5 | 3545/3631 | 3448/3448 | 0.799 | 0.289 | 0.989 | yes | KR |
| chr6 | 3376/3417 | 3277/3282 | 0.783 | 0.375 | 0.983 | no | KR |
| chr7 | 3115/3187 | 3058/3071 | 0.850 | 0.299 | 0.977 | no | KR |
| chr8 | 2849/2903 | 2791/2797 | 0.794 | 0.345 | 0.990 | no | KR |
| chr9 | 2310/2768 | 2194/2202 | 0.889 | 0.453 | 0.984 | no | KR |
| chr10 | 2626/2676 | 2606/2615 | 0.864 | 0.372 | 0.988 | no | KR |
| chr11 | 2650/2702 | 2603/2605 | 0.919 | 0.386 | 0.990 | yes | KR |
| chr12 | 2619/2666 | 2582/2582 | 0.906 | 0.472 | 0.988 | yes | KR |
| chr13 | 1940/2288 | 1915/1917 | 0.788 | 0.376 | 0.990 | yes | KR |
| chr14 | 1766/2141 | 1670/1671 | 0.912 | 0.306 | 0.990 | no | KR |
| chr15 | 1661/2040 | 1530/1531 | 0.868 | 0.275 | 0.932 | yes | SCALE (fallback) |
| chr16 | 1561/1807 | 1525/1557 | 0.912 | 0.466 | 0.987 | no | KR |
| chr17 | 1580/1666 | 1533/1542 | 0.882 | 0.402 | 0.992 | yes | KR |
| chr18 | 1506/1608 | 1477/1477 | 0.856 | 0.419 | 0.993 | yes | KR |
| chr19 | 1117/1173 | 1074/1074 | 0.914 | 0.178 | 0.994 | yes | KR |
| chr20 | 1245/1289 | 1215/1219 | 0.916 | 0.416 | 0.994 | yes | KR |
| chr21 | 717/935 | 674/687 | 0.859 | 0.420 | 0.985 | no | KR |
| chr22 | 729/1017 | 675/683 | 0.852 | 0.321 | 0.986 | yes | KR |

### mESC

| chrom | kept/50kb bins | valid/csv rows | r(eig50, 2-stage) | r(eig50, gene_density) | r(eig50, eig100) | flipped | normalization |
|---|---:|---:|---:|---:|---:|---|---|
| chr1 | 3825/3910 | 3742/3753 | 0.901 | 0.473 | 0.989 | no | weight |
| chr2 | 3492/3643 | 2956/2961 | 0.928 | 0.414 | 0.993 | yes | weight |
| chr3 | 3110/3201 | 2642/2645 | 0.893 | 0.536 | 0.985 | no | weight |
| chr4 | 2921/3131 | 2860/2969 | 0.922 | 0.533 | 0.993 | yes | weight |
| chr5 | 2876/3037 | 2848/2936 | 0.931 | 0.477 | 0.993 | yes | weight |
| chr6 | 2900/2995 | 2634/2655 | 0.905 | 0.314 | 0.991 | yes | weight |
| chr7 | 2551/2909 | 2380/2484 | 0.902 | 0.435 | 0.990 | yes | weight |
| chr8 | 2473/2589 | 2445/2471 | 0.912 | 0.524 | 0.991 | no | weight |
| chr9 | 2406/2492 | 2062/2070 | 0.922 | 0.432 | 0.990 | yes | weight |
| chr10 | 2525/2614 | 2145/2149 | 0.902 | 0.475 | 0.989 | yes | weight |
| chr11 | 2365/2442 | 2159/2163 | 0.901 | 0.524 | 0.994 | no | weight |
| chr12 | 2208/2403 | 1977/2032 | 0.917 | 0.301 | 0.990 | no | weight |
| chr13 | 2271/2409 | 2165/2204 | 0.829 | 0.371 | 0.989 | no | weight |
| chr14 | 2247/2499 | 2008/2035 | 0.918 | 0.415 | 0.991 | no | weight |
| chr15 | 2011/2081 | 1660/1664 | 0.926 | 0.584 | 0.991 | no | weight |
| chr16 | 1894/1965 | 1690/1692 | 0.919 | 0.494 | 0.990 | no | weight |
| chr17 | 1794/1900 | 1739/1759 | 0.917 | 0.499 | 0.993 | no | weight |
| chr18 | 1745/1815 | 1467/1472 | 0.896 | 0.345 | 0.985 | yes | weight |
| chr19 | 1153/1229 | 1003/1007 | 0.879 | 0.405 | 0.988 | yes | weight |

### mNPC

| chrom | kept/50kb bins | valid/csv rows | r(eig50, 2-stage) | r(eig50, gene_density) | r(eig50, eig100) | flipped | normalization |
|---|---:|---:|---:|---:|---:|---|---|
| chr1 | 3816/3910 | 3736/3753 | 0.895 | 0.381 | 0.993 | no | weight |
| chr2 | 3487/3643 | 2955/2961 | 0.884 | 0.371 | 0.994 | no | weight |
| chr3 | 3107/3201 | 2641/2645 | 0.853 | 0.437 | 0.988 | yes | weight |
| chr4 | 2896/3131 | 2843/2970 | 0.884 | 0.460 | 0.994 | no | weight |
| chr5 | 2876/3037 | 2848/2936 | 0.912 | 0.442 | 0.995 | yes | weight |
| chr6 | 2895/2995 | 2630/2655 | 0.893 | 0.218 | 0.993 | no | weight |
| chr7 | 2524/2909 | 2357/2484 | 0.762 | 0.057 | 0.994 | yes | weight |
| chr8 | 2466/2589 | 2441/2471 | 0.886 | 0.428 | 0.994 | no | weight |
| chr9 | 2405/2492 | 2062/2070 | 0.866 | 0.324 | 0.994 | yes | weight |
| chr10 | 2524/2614 | 2145/2149 | 0.871 | 0.418 | 0.991 | yes | weight |
| chr11 | 2364/2442 | 2158/2163 | 0.863 | 0.484 | 0.994 | no | weight |
| chr12 | 2188/2403 | 1959/2032 | 0.843 | 0.225 | 0.993 | yes | weight |
| chr13 | 2246/2409 | 2148/2204 | 0.721 | 0.108 | 0.991 | no | weight |
| chr14 | 2242/2499 | 2006/2036 | 0.879 | 0.341 | 0.994 | yes | weight |
| chr15 | 2007/2081 | 1660/1664 | 0.912 | 0.584 | 0.993 | yes | weight |
| chr16 | 1893/1965 | 1690/1692 | 0.856 | 0.448 | 0.991 | no | weight |
| chr17 | 1790/1900 | 1736/1759 | 0.881 | 0.413 | 0.993 | no | weight |
| chr18 | 1742/1815 | 1465/1472 | 0.814 | 0.155 | 0.990 | no | weight |
| chr19 | 1147/1229 | 999/1007 | 0.827 | 0.298 | 0.994 | no | weight |

## Validation checks (final CSVs vs repo CSVs)

| cell | rows feat=aug=repo | chrom/date identical | base 27 cols byte+numeric identical | pre-existing cols byte+numeric identical | HiC_eig50 finite (NaN/Inf) | zero only where valid=0 | valid rows zero-valued | mean ± sd valid |
|---|---:|---|---|---|---|---:|---:|---|
| H1 | 52770 = 52770 = 52770 | True | True/True | None/None | True (0) | True | 0 | -0.0041 ± 0.9995 |
| H9 | 52773 = 52773 = 52773 | True | True/True | True/True | True (0) | True | 0 | 0.0067 ± 0.9982 |
| HCT116 | 52591 = 52591 = 52591 | True | True/True | True/True | True (0) | True | 0 | 0.0010 ± 1.0054 |
| mESC | 43121 = 43121 = 43121 | True | True/True | True/True | True (0) | True | 0 | 0.0243 ± 1.0066 |
| mNPC | 43123 = 43123 = 43123 | True | True/True | True/True | True (0) | True | 0 | 0.0331 ± 0.9977 |

Column counts after Round 3: H1: feature 13 cols, aug 32 cols; H9: feature 14 cols, aug 31 cols; HCT116: feature 14 cols, aug 31 cols; mESC: feature 20 cols, aug 33 cols; mNPC: feature 20 cols, aug 33 cols.

## Caveats

- 50 kb matrices are much sparser than 100 kb; the coverage filter keeps 64%–99% of 50 kb bins per chromosome (worst chr22 ~64–74%, H9 chr13 78%, HCT116/H1 chr22 ~64–72%). Masked/low-coverage bins are NaN in raw and 0.0 with `valid=0` (valid rows are 97.9%–99.7% of CSV rows because the repo CSV itself is already filtered to bins with features).
- Per-chromosome z-scoring follows the existing `hic_eig100` recipe exactly; genome-wide valid mean is within ±0.034 of 0 and sd 0.998–1.007 for all cells.
- `HiC` remains `hic_eig100` unchanged for provenance; `HiC_eig50` is appended at the end of the augmented CSVs and `hic_eig50_raw,hic_eig50,hic_eig50_valid` at the end of the feature CSVs. Existing columns were verified byte-identical/numerically identical to pre-Round-3 files (backups in `/private/tmp/ivmex/r3_backups` and repo CSV).
- `hic_eig50` is a drop-in 10th feature (`HiC_eig50`) for all cells (finite everywhere, 0.0 where invalid, validity mask available in feature CSV), but H9 chr4 (degenerate leading eigenvector) and H9 chr21 (and weaker chr9) should be handled (masked or replaced) if used as-is; HCT116 chr15 relies on the SCALE fallback.

Diagnostic figure: `/Users/ozgun/ivmeX/Default Project/transofritto/data/hic/features/eig50_diagnostic_chr1.png` (chr1 per cell: z-scored 2-stage / eig100 / eig50 and eig50 vs 2-stage scatter).

