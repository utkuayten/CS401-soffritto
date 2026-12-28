# H9 — round-2 Hi-C feature QC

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
