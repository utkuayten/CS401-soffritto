# Transofritto — Hi-C dataset discovery (round 1: discovery + feasibility)

Generated: 2026-12-22 · Machine-readable manifest: [`DATASETS.json`](DATASETS.json) ·
Evidence: [`bin_verification.json`](bin_verification.json), [`primary_probe.json`](primary_probe.json),
[`file_metadata_cache.json`](file_metadata_cache.json) · Scripts: [`scripts/`](scripts)

**No full files were downloaded in this round.** All checks used HTTP HEAD / Range requests and
remote HDF5 metadata reads (fsspec + h5py) of the 4DN S3 "open data" copies.

---

## 1. Genome build and bin convention (verified)

| Item | Finding | Evidence |
|---|---|---|
| Human build | **hg38 / GRCh38** | Soffritto paper Methods: GENCODE annotation "hg38 for human and mm10 for mouse"; GC content from "hg38 or mm10 reference genome". Coordinates fit hg38: chr1 last bin ends at 248,900,000 ≤ hg38 chr1 248,956,422 (hg19 would go to ~249.2 Mb); chr22 last bin end 50,750,000 ≤ 50,818,468 (hg19 chr22 = 51,304,566). |
| Mouse build | **mm10 / GRCm38** | chr1 last bin end 195,200,000 ≤ mm10 chr1 195,471,971; chr19 61,150,000 ≤ 61,431,566. |
| Bin convention | 50 kb, non-overlapping, start multiple of 50,000 | all BED intervals are 50,000 bp wide and start on a 50 kb grid (`bin_verification.json: all_bins_start_multiple_of_50kb = true`). |
| `date` column | **= 0-based BED `start`** (bin = `[date, date+50000)`) | for every chromosome of every cell line, the CSV `date` sequence equals the BED `start` sequence exactly (e.g. H1 chr1 first row `date=800000` ↔ BED `chr1 800000 850000`; mESC chr1 `date=2950000` ↔ `2950000-3000000`). |
| Row counts | H1 52,770 · H9 52,773 · HCT116 52,591 · mESC 43,121 · mNPC 43,123 | CSV rows == BED lines; same order. |
| Coverage | The BED bins are a **subset** of the full 50 kb tiling (bins with Repli-seq data). E.g. H1 chr1: 4,509 BED bins vs 4,980 bins in the 50 kb cooler. | primary_probe.json |
| Chromosomes | human 1–22, mouse 1–19 only (no X/Y/MT in the CSV) | CSV `chrom` values. |
| Bins exist in Hi-C files | **100 %** of BED bins present in the 50 kb cooler bins for chr1 and chr22 (human) / chr19 (mouse), all 5 primary mcool files | `primary_probe.json → bin_checks_50kb` |

The repo copy `repo/GAT/data/bin_coordinates/` is identical to the Downloads copy (checked H1_chr1).

---

## 2. Per-cell-line candidates (deduplicated; 1 primary + 2 alternates each)

All 4DN `.mcool` files carry the same 13 resolutions: 1, 2, 5, 10, 25, 50, 100, 250, 500 kb, 1, 2.5, 5, 10 Mb.
Balancing: bins columns `KR, VC, VC_SQRT, weight` (4DN Hi-C processing pipeline ICE-style weights; use
`cooler.matrix(balance=True)` = `weight`, NaN for masked/unmappable bins). Genome build of every 4DN file
below is **GRCh38** (human) / **GRCm38** (mouse) as declared in the file metadata and cross-checked from
chromosome sizes in the mcool.

4DN convention: `portal = https://data.4dnucleome.org/files-processed/<acc>/`,
`open-data = https://4dn-open-data-public.s3.amazonaws.com/...` (from API field `open_data_url`; the portal
`@@download` URL returns HTTP 403 for scripts — use the S3 URL). Full URLs + md5 are in `DATASETS.json`.

### H1
| Role | Biosource / set | Source & accession | Protocol | Format, resolution | Files (size) | Depth |
|---|---|---|---|---|---|---|
| **Primary** | H1-hESC (Tier 1), WA01 | 4DN `4DNESX75DD7R` (exps `4DNEXUBKKN5P`, `4DNEXNQBY5YS`); Dekker lab | in situ Hi-C, DpnII, FA+DSG, 2 reps, GRCh38 | mcool (1–10 Mb), hic | `4DNFI82R42AD.mcool` **10.87 GB**; hic `4DNFIIMZB6Y9` 15.49 GB; pairs 61 GB; boundaries `4DNFIEKE967M`; insulation bw `4DNFIUK3UVZX` 8.5 MB; compartments bw `4DNFI4C2O47L` 0.2 MB | 3.32 B contacts; 550 M nnz @50 kb, 300 M @100 kb |
| A1 | H1-hESC (Tier 1), Dekker | 4DN `4DNES2M5JIGV` | in situ Hi-C DpnII, 2 reps | mcool / hic | `4DNFI6HDY7WZ.mcool` 26.31 GB; hic `4DNFIQYQWPF5` 22.16 GB | 2.53 B contacts; 893 M nnz @50 kb |
| A2 | H1-hESC (Tier 1), Arima, untreated control, Zhong lab | 4DN `4DNESFSCP5L8` | in situ Hi-C Arima, 2 reps | mcool / hic | `4DNFICRGVN5L.mcool` 2.46 GB; hic `4DNFID162B9J` 3.72 GB | 421 M contacts; 113 M nnz @50 kb |

Excluded: `4DNES4AABNEZ` (RNase A), `4DNES65I3RQG` (flavopiridol), `4DNES2253IBO` (NH4OAc) — drug treated;
`4DNESYTUBW2E` (HindIII, 180 M contacts, shallow). ENCODE has no wild-type H1-hESC Hi-C.

### H9
| Role | Biosource / set | Source & accession | Protocol | Format | Files (size) | Depth |
|---|---|---|---|---|---|---|
| **Primary** | H9 hESC with **MYL2-H2B-GFP knock-in**, undifferentiated (day 0) | 4DN `4DNES1INHSG7` (exps `4DNEXY6Y2VBZ`, `4DNEXT3JPH6B`); Bing Ren lab | in situ Hi-C, MboI, 2 reps, GRCh38 | mcool (1–10 Mb), hic | `4DNFIT5YVTLO.mcool` **8.80 GB**; hic `4DNFII6AN691` 12.51 GB; pairs 44 GB; boundaries `4DNFI35CENN1`; insulation bw `4DNFINWCVR6P`; compartments bw `4DNFI514SFWI` | 2.25 B contacts; 421 M nnz @50 kb |
| A1 | **WT** undifferentiated H9 hESC | GEO `GSE210524` (GSM6431769/GSM6431770) | in situ Hi-C DpnII, HiC-Pro → Juicebox, **hg38** | hic (reps 2+3 merged) | `GSE210524_H9.rep2rep3_allValidPairs.shuf522269193.hic` **2.13 GB** (HTTP Content-Length) | — |
| A2 | **WT** H9 hESC | GEO `GSE105028` (GSM2816607/8) | Hi-C HindIII, Juicer, **hg38**, intra-only, 1 kb base | hic | `GSE105028_H9_Hi-C.1kb.intra.hic` **1.7 GB** | — |

**4DN has NO wild-type undifferentiated H9 hESC Hi-C** (searched all 1,988 4DN `ExperimentHiC` records; the
only other H9 experiments on 4DN are mesoderm/cardiac derivatives — not the hESC state). The primary is an
isogenic H9 (WA09) reporter line in the undifferentiated state; the WT GEO `.hic` maps are the alternates.
Explicit substitute if neither is acceptable: H1-hESC primary (same species, same hESC state, same 4DN pipeline).
GSE130541 ("H9 ESC Hi-C") has only a derived compartment table → not usable as a matrix.

### HCT116
| Role | Biosource / set | Source & accession | Protocol | Format | Files (size) | Depth |
|---|---|---|---|---|---|---|
| **Primary** | HCT116 (Tier 2) | 4DN `4DNESOE1RAS4` (exp `4DNEXVEE1XG3`); Ruan lab | in situ Hi-C, AluI, untreated ("AID system 0 h"), 1 rep, GRCh38 | mcool, hic | `4DNFIP8RKGDG.mcool` **0.46 GB**; hic `4DNFIXB4O92R` 0.78 GB; pairs 1.8 GB; compartments bw `4DNFIUDME6HK`; author hic `4DNFIZOFV7Y1` 0.62 GB | 139 M contacts; 13.3 M nnz @50 kb, 10.5 M @100 kb |
| A1 | HCT116 (Tier 2), 6 h IAA treated | 4DN `4DNESNYUNZVF` (exp `4DNEXCOOFV14`) | in situ Hi-C AluI, IAA 500 µM 6 h | mcool, hic | `4DNFIQF4HNZ2.mcool` 0.59 GB; hic `4DNFI35AE3O3` 0.97 GB | 147 M contacts |
| A2 | **WT HCT116, untreated control** | GEO `GSE310051` (GSM9287304–307) | in situ Hi-C, **hg38**, megaMap .hic | hic | `GSE310051_STRS_HCT116_WT_control_0h_megaMap_inter_30.hic` **5.6 GB** | deep |

Excluded: ENCODE HCT116 Hi-C experiments (ENCSR469BXR / ENCSR723JEX / ENCSR447BVZ / ENCSR173DMV) are
RAD21-mAC + auxin time-course lines, fastq only; ENCODE "intact Hi-C from HCT116" (e.g. GSE238028,
GRCh38 .hic 21–45 GB) are WT/deep but very large; GSE158007 HCT116 WT .hic is **hg19** (build mismatch);
GSE312288/GSE133023/GSE160563 HCT116 are engineered AID lines.
Caveat: the 4DN biosource record lists no modification, but the experiment description references an
auxin-inducible degron (0 h = untreated); only 1 replicate; shallow.

### mESC
| Role | Biosource / set | Source & accession | Protocol | Format | Files (size) | Depth |
|---|---|---|---|---|---|---|
| **Primary** | mESC Oct4-GFP (Oct4GiP, 129Ola) | 4DN `4DNESDXUWBD9` (4 exps `4DNEXNL1VDH7`, `4DNEX31J4Q7Y`, `4DNEXQDT453K`, `4DNEXRQ75YRG`); Cavalli lab | in situ Hi-C, DpnII, GFP+ and G0/G1 FACS sorted pools, GRCm38 | mcool, hic | `4DNFIC21MG3U.mcool` **12.55 GB**; hic `4DNFI4OUMWZ8` 17.18 GB; pairs 79 GB; boundaries `4DNFI1S7FI1U`; insulation bw `4DNFIMVJ2YV3`; compartments bw `4DNFI92FVZRB` | 4.26 B contacts; 486 M nnz @50 kb |
| A1 | mESC Oct4-GFP, unsorted | 4DN `4DNESUCLJAZ8` (exp `4DNEXBBP5WX1`) | in situ Hi-C DpnII, unsorted bulk mESC | mcool, hic | `4DNFIDA2WGV8.mcool` 0.92 GB; hic `4DNFIU8AF5ZY` 1.40 GB | 124 M contacts; 34 M nnz @50 kb |
| A2 | R1 mESC, Wei Xie lab | 4DN `4DNESMXBLGKA` (exps `4DNEX82F5GJ7`, `4DNEXK35JIU6`) | in situ Hi-C MboI, 2 exps | mcool, hic | `4DNFITHTURR9.mcool` 1.06 GB; hic `4DNFI5IAH9H1` 1.62 GB | 145 M contacts; 42 M nnz @50 kb |

Also on 4DN (not listed above): `4DNESU4Y9CBF` (G0/G1 only, mcool `4DNFI74YHN5W` 0.56 GB),
`4DNESXI5NKKT` (GFP+ only, mcool `4DNFITHK5DJL` 0.63 GB). Same lab/protocol/publication (Bonev et al. 2017) as mNPC.

### mNPC
| Role | Biosource / set | Source & accession | Protocol | Format | Files (size) | Depth |
|---|---|---|---|---|---|---|
| **Primary** | 46C Sox1-GFP-derived **in-vitro differentiated mouse neural progenitors** (GFP+/G0G1 sorted) | 4DN `4DNESJ9SIAV5` (4 exps `4DNEXOPQXJ3G`, `4DNEXNPE4ZEU`, `4DNEXVBF7QRA`, `4DNEXYY2LOHJ`); Cavalli lab | in situ Hi-C, DpnII, GRCm38 | mcool, hic | `4DNFIKK3QG34.mcool` **21.12 GB**; hic `4DNFIHW8NTQX` 28.99 GB; pairs 104.5 GB; boundaries `4DNFIMMHY96D`; insulation bw `4DNFIH9WBT2J`; compartments bw `4DNFIRPD9QXK` | 5.37 B contacts; 826 M nnz @50 kb |
| A1 | mouse NPC control (E14-derived NPC, ADNP-degron line, control) | GEO `GSE303981` (GSM9140141/2) | Arima Hi-C+, Juicer, **mm10** | hic | `GSE303981_NPC_Control_HiC.hic` **1.5 GB** | — |
| A2 | Bonev 2017 raw (same study as 4DN mESC/mNPC) | GEO `GSE96107` | raw only | tar of fastq | `GSE96107_RAW.tar` **398 GB** | not usable directly |

`GSE96107` (Bonev et al. 2017) is the publication behind the 4DN mESC/mNPC maps but GEO holds only raw reads
(+ ChIP bigWigs, the mNPC ChIP source used by Soffritto) — no processed matrices. 4DN has no other mouse
NPC Hi-C experiment. Same-lab/protocol as mESC primary.

---

## 3. Chosen primary per cell line

| Cell | Experiment set | 4DN mcool (primary download) | Size | Depth (50 kb nnz) | Caveat |
|---|---|---|---|---|---|
| H1 | `4DNESX75DD7R` | `4DNFI82R42AD.mcool` | 10.87 GB | 550 M | FA+DSG dual crosslink |
| H9 | `4DNES1INHSG7` | `4DNFIT5YVTLO.mcool` | 8.80 GB | 421 M | MYL2-H2B-GFP knock-in H9 line (no WT H9 hESC on 4DN) |
| HCT116 | `4DNESOE1RAS4` | `4DNFIP8RKGDG.mcool` | 0.46 GB | 13.3 M | shallow, 1 rep, AID 0 h |
| mESC | `4DNESDXUWBD9` | `4DNFIC21MG3U.mcool` | 12.55 GB | 486 M | FACS-gated pools (GFP+/G0G1) |
| mNPC | `4DNESJ9SIAV5` | `4DNFIKK3QG34.mcool` | 21.12 GB | 826 M | in-vitro NPC, GFP+/G0G1 sorted |

All five are 4DN in-situ Hi-C, GRCh38/GRCm38, same 4DN processing pipeline, same 13-resolution mcool layout,
same balance columns (`weight`, KR, VC, VC_SQRT), same 50 kb tiling that contains every Soffritto bin.
Total primary mcool volume: **53.8 GB**. md5s are stored in `DATASETS.json` for integrity verification.

---

## 4. Recommended Hi-C channel for the 50 kb bins

### Primary: `hic_eig100` — A/B compartment eigenvector at 100 kb (repeat each value onto its two 50 kb bins)

Per chromosome, per cell line (no chromosome-wide label use; no `target_*` used):

1. 100 kb balanced cis matrix `M` from the primary mcool: `cooler.Cooler(h5['resolutions/100000'])`,
   `matrix(balance=True).fetch(chrom)` (uses the `weight` column). Bins with NaN weight (masked) are dropped.
2. Expected `E(d)` = nanmean of `M` on each diagonal offset `d`; `O/E_ij = M_ij / E(|i-j|)`.
3. Mask O/E entries with `|i-j| ≤ 2` (ignore_diags = 2).
4. Keep bins with ≥ 10 % finite O/E row entries; NaN → 0; centre columns; `C = corrcoef(rows of O/E)`.
5. `eigh(C)` → eigenvector with the largest |eigenvalue| (sign arbitrary); z-score per cell line.
6. **Sign orientation per chromosome**: flip so that `corr(eig, gene_density_100kb) > 0`
   (`gene_density_100kb` = mean of the existing 50 kb `gene_density` feature over the two 50 kb bins in the
   100 kb bin). No 16-fraction labels are touched. QC: the oriented eigenvector must then have
   `corr > +0.5` with the `2-stage` feature; observed **+0.85** (HCT116 chr1, 100 kb).
7. Map to the CSV rows: `value(date) = eig[(date // 100000) * 100000]` (works for mouse chr1 start 2,950,000
   → 100 kb bin 2,900,000). Add `hic_eig100_valid` (1/0); masked bins → NaN (recommend per-chromosome median
   fill or NaN + mask).

**Observed QC (verified live, balanced matrices, chr1, absolute r):**

| Cell / resolution | r(eig, 2-stage) | r(eig, gene_density) | notes |
|---|---|---|---|
| HCT116 chr1, **100 kb** | **0.852** | 0.461 | 2,181/2,490 bins pass coverage filter |
| HCT116 chr1, 250 kb | 0.877 | 0.547 | |
| HCT116 chr1, 500 kb | 0.885 | 0.603 | |
| HCT116 chr1, 1 Mb | 0.882 | 0.603 | |
| H9 chr1, 250 kb (4DN precomputed compartments bw) | 0.722 | 0.575 | independent check of sign convention |

Why: strongest single 1D Hi-C correlate of RT; robust even for the shallowest primary (HCT116, 139 M
contacts) because the correlation matrix aggregates over all cis pixels. Resolution needed: 100 kb (in all
five mcools); 50 kb is also available for the deep maps. Edge cases: centromere/gap bins have NaN weight →
excluded → NaN eigenvector for the affected 100 kb bins; 50 kb → 100 kb mapping is exact (50 kb grid ⊆
100 kb grid); CSV has no chrX/Y so X-inactivation compartment effects are out of scope.

### Backup 1: `hic_locoe50` — local observed/expected score (b)

`local_oe(i) = mean_{d=1..20} M[i, i+d] / E(d)` on the **50 kb** balanced matrix (offsets 50 kb – 1 Mb,
self excluded); `hic_locoe50 = log2(max(local_oe, 1e-3))`. Exactly at 50 kb, averages 20 diagonals →
very robust to sparsity; window truncated at chromosome ends; masked rows → NaN.
Observed: r(local O/E, 2-stage) = **−0.155** (HCT116 chr1, n = 4,329); r(local O/E, gene_density) = −0.059;
r(local O/E, oriented eigenvector) = −0.04. i.e. much weaker than the eigenvector and **negatively**
signed w.r.t. early RT (flip if "early-positive" is wanted).

### Backup 2: `hic_insul50` — insulation score / boundary strength (c)

4DN set-level `insulation score-diamond` bigWig is at **5 kb** (verified); average the ten 5 kb records
inside each 50 kb bin: `hic_insul50 = nanmean(records in [start, start+50000))`; boundary strength = −insulation
(or use the 4DN `boundaries` BED). Files: H1 `4DNFIUK3UVZX`, H9 `4DNFINWCVR6P`, mESC `4DNFIMVJ2YV3`, mNPC
`4DNFIH9WBT2J` (7.5–8.5 MB each); **HCT116 has no 4DN insulation bw** (neither the primary set nor the 6 h
set — only a `compartments` bw, `4DNFI8BTHP7Z`, exists) → compute insulation from the mcool
(e.g. `cooltools.insulation`) for HCT116, or drop channel (c) for that cell.
Observed: r(insulation 50 kb, 2-stage) = **+0.118**, r(insulation, gene_density) = +0.041 (H9 chr1). Weak —
keep as exploratory third channel only.

### Zero-compute fallback: `hic_eig250` — 4DN precomputed compartments bigWig (250 kb, ~0.2 MB/cell)

`4DNFI4C2O47L` (H1), `4DNFI514SFWI` (H9), `4DNFIUDME6HK` (HCT116), `4DNFI92FVZRB` (mESC), `4DNFIRPD9QXK` (mNPC).
Verified 250 kb resolution; H9 chr1 r(2-stage) = 0.722; HCT116 chr1 r(2-stage) = 0.877 at 250 kb from the
matrix. Each value repeats onto 5 consecutive 50 kb bins. Useful sanity check / fallback if an mcool download
fails; verify its sign against gene_density per cell line before use.

**Leakage note:** none of the channels uses `target_1..target_16`. Sign orientation uses `gene_density`
(an existing input feature); `2-stage` is used only as a QC diagnostic (and optionally as alternative
orientation — it is also an input feature, not a label). Suggested columns: `hic_eig100`,
`hic_eig100_valid`, `hic_locoe50`, `hic_insul50`, `hic_eig250`, stored in
`data/hic/features/{cell}_hic50kb.csv` keyed by `(chrom, date)`.

---

## 5. Tool verification (env: `/opt/anaconda3/envs/sago`, Python 3.11.12, macOS arm64)

| Package | Result |
|---|---|
| preinstalled | numpy 1.26.4, pandas 2.2.3, scipy 1.13.1, scikit-learn 1.6.1, h5py 3.14.0, torch 2.6.0, requests 2.32.3 |
| **installed OK** | **cooler 0.12.1, bioframe 0.8.0, hictkpy 1.4.0, pybigtools 0.3.0, fsspec 2025.3.2, aiohttp 3.14.5, cooltools 0.7.1**, pypdf |
| **hicstraw** | ❌ `pip install hicstraw` → "No matching distribution found" (no macOS arm64/py3.11 wheel). Not used. |
| **pyBigWig** | ⚠️ pip install succeeds but `import pyBigWig` fails (missing `libcurl.4.dylib` in the env). Replaced by **pybigtools** (bigWig reader, verified). |

Verified capabilities:
- **Remote mcool reads work**: `fsspec.open(url,'rb',block_size=2**20).open()` → `h5py.File(f,'r')` →
  `cooler.Cooler(h['resolutions/50000'])` → chromsizes / bins / `matrix(balance=True).fetch('chr1:800000-850000')`.
  Metadata read 3–11 s per file; 50 kb chr1 bins ~1.4 s; 100 kb chr1 matrix 2.5 s. (`cooler.Cooler(url)` directly
  does not accept an HTTPFile — wrap with h5py.)
- **4DN portal `@@download` URL → HTTP 403** for scripts; the S3 `open_data_url` works: HTTP 200,
  `Accept-Ranges: bytes`, `Content-Length` matches `file_size`.
- **hictkpy cannot open remote `.hic`** (it appends `::/resolutions/<res>` and validates as Cooler). Use it on
  local `.hic`/`.mcool` after download (GEO alternates must be downloaded fully: 1.5–5.6 GB).
- **GEO FTP over HTTPS** supports HEAD + Range (206), verified on GSE210524 H9 `.hic`.
- **4DN bigWig semantics** (verified by reading records): `compartments` = 250 kb; `insulation score-diamond` = 5 kb;
  `boundaries` = BED (per-bin calls).

---

## 6. Bandwidth and download estimates

Measured 2026-12-21/22 (S3 open-data + GEO FTP HTTPS):

| Measurement | Result |
|---|---|
| S3 single Range 16 MB | 16.78 MB in 2.24 s = **7.49 MB/s** |
| S3 single Range 2 MB | 2.10 MB in 1.42 s = 1.48 MB/s (TLS-dominated) |
| S3 4 parallel Range 8 MB | 3.9–4.3 MB/s each → **~17 MB/s aggregate** |
| GEO FTP HTTPS Range 2 MB | 1.86 MB/s (small; not benchmarked larger) |

Primary mcools: 53.80 GB total → **≈ 2.0 h single stream (7.5 MB/s)** or **≈ 0.9 h with 4 parallel connections**.
Per cell (single stream / 4-parallel): H1 24.2 / 10.7 min · H9 19.6 / 8.6 min · HCT116 1.0 / 0.4 min ·
mESC 27.9 / 12.3 min · mNPC 46.9 / 20.7 min. Auxiliary bw/bed files < 35 MB total.
Disk free at start: 96 GiB → 53.8 GB fits, but check before starting; feature CSVs are tiny (~50k rows ×
5 columns per cell) so the mcool files can be deleted after feature extraction.
`.hic` and `.pairs.gz` files are **not** needed on the mcool path (kept only as integrity backups).

---

## 7. Risks / open points

1. **H9 identity** — primary is isogenic H9 with a MYL2-H2B-GFP knock-in (no WT undifferentiated H9 hESC Hi-C
   exists on 4DN). WT GEO `.hic` (GSE210524 hg38, GSE105028 hg38 intra-only) are alternates; explicit fallback = H1.
2. **HCT116 depth & line** — primary is shallow (139 M contacts, 1 rep) and the experiment description mentions
   an auxin-inducible degron (0 h); deeper WT alternatives: GEO GSE310051 (5.6 GB .hic, hg38) or ENCODE intact
   Hi-C (21–45 GB .hic per replicate).
3. **Size** — mESC (12.55 GB) and mNPC (21.12 GB) dominate the 53.8 GB; mNPC mcool alone 21.1 GB.
4. **Two pipeline versions for mouse sets** — 4DN mouse sets also carry a duplicate set of files under group
   "HiC Processing Pipeline - v0.3.0" (slightly smaller). Use `processed_files` copies (listed in the manifest)
   consistently; do not mix.
5. **No partial download of a resolution group** — HDF5 groups are not contiguous; either full mcool download
   or remote streaming (verified working, slower).
6. **hictkpy has no remote `.hic`** — GEO alternates require full download first.
7. **Eigenvector sign is arbitrary** — always orient per chromosome via gene_density and QC against 2-stage RT.
8. **Shallow-map robustness** — HCT116 eigenvector at 100 kb is fine on chr1 (r = 0.85) but is the noisiest
   primary; a 250 kb eigenvector is a reasonable fallback for that cell if per-chromosome eigenvector quality
   varies.
9. **Filtered bin list** — the Soffritto bins are a subset of the 50 kb tiling; verified 100 % present in the
   cooler bins for chr1 + chr22/chr19 of all five primaries (spot check, not all chromosomes via remote reads;
   the full check is trivial once the mcool is local).
