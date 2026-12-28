# HCT116 — round-2 Hi-C feature QC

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
