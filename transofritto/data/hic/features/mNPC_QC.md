# mNPC — round-2 Hi-C feature QC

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
