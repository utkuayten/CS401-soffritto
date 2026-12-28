# mESC — round-2 Hi-C feature QC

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
