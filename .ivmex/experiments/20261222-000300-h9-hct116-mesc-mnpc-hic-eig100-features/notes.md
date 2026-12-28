# Run notes — 20261222-000300-h9-hct116-mesc-mnpc-hic-eig100-features (round 2, agent 2)

**Objective:** H9, HCT116, mESC, mNPC Hi-C download + preprocessing: choose/verify the dataset per
cell, download to `data/hic/raw/<cell>/`, compute `hic_eig100` (primary) + `hic_locoe50`,
`hic_eig250` (± `hic_insul50`) on the 50 kb Soffritto bins, write
`data/hic/features/{cell}_hic50kb.csv` and `data/{cell}_genomic_hic.csv` (repo CSV + `HiC*` columns),
verify row alignment, QC. H1 files untouched (other agent).

## Timeline (22 Dec 2026, +03:00)
- 00:03–00:05 H9: GEO GSE210524 WT H9 .hic (2.13 GB) → 78 s @27.5 MB/s (6 conns, `hic_download.py`)
  md5 `429bf71d6e32098eb519c9628fa6051f`; hictkpy: res 5 kb–2.5 Mb, norms KR/VC/VC_SQRT → usable
  → 4DN knock-in mcool fallback NOT needed. Extraction 20.9 s.
- 00:05–00:10 HCT116: GEO GSE310051 WT HCT116 megaMap .hic (6.04 GB) → 207 s @29.2 MB/s
  md5 `6521e736e07d7e800741befe04651da3`; res 1 kb–2.5 Mb, norms KR/SCALE/VC/VC_SQRT, 455 chroms
  → usable. Also pulled 4DN 4DNFIP8RKGDG.mcool (0.46 GB, md5 OK) only to validate the pipeline:
  reproduced the round-1 anchor exactly (chr1 100 kb keep 2181/2490, r(2-stage) 0.8523,
  r(gene_density) 0.4610; eig250 0.8766). Extraction 135.3 s (~100 s = hictkpy weight loading).
- 00:12–00:18 mESC: 4DN 4DNFIC21MG3U.mcool (12.55 GB) → 246 s @51 MB/s, md5 OK. + 2 bigWigs (0.2 MB,
  7.6 MB, md5 OK). Extraction 28.1 s (+ bw pass 0.5 s).
- 00:13–00:26 mNPC: 4DN 4DNFIKK3QG34.mcool (21.12 GB) → 385 s @54.8 MB/s, md5 OK. + 2 bigWigs
  (0.2 MB, 7.6 MB, md5 OK). Extraction 28.1 s (+ bw pass 0.3 s). GEO GSE303981 alternate not needed.
- 00:29–00:32 finalize (`finalize_cell.py`: regenerate augmented CSVs, verify) + QC assembly
  (`qc_assemble.py`, `qc_md_cells.py`) + figure (`qc_figure.py`).

## Anomalies / fixes
- **OpenBLAS threading**: the first HCT116 run hung in `dsyevd_` for >7 min at 370 % CPU while the
  H1 agent's extraction was running concurrently. Re-ran with `OPENBLAS_NUM_THREADS=1` → 135 s total.
- **hictkpy `weights()` slow on the 455-chromosome HCT116 .hic** (35–70 s per resolution) → cached once
  per resolution in `MatrixSource.weights()`.
- **hictkpy `fetch()` returns only one triangle** for cooler/mcool and .hic → `dense()` symmetrises
  (`A + A.T`, diagonal restored) and NaNs masked bins using the finite-weight mask.
- **HCT116 chr15 @50 kb: KR weight vector all-NaN** (KR balancing failed for that chromosome at 50 kb)
  → `hic_locoe50` for chr15 computed with SCALE at 50 kb (1,530/1,531 rows valid, r(2-stage) −0.216);
  patched in with `finalize_cell.py --patch-locoe50-chrom 15`. eig100/eig250 for chr15 are KR and fine.
- **H9 chr21 @100 kb**: leading eigenvector r(2-stage)=0.055, r(gene_density)=0.175, r(eig250)=−0.27
  → unreliable at 100 kb; eig250 chr21 r=0.62. Documented caveat (do not silently fix).
- `hic_eig250` convention unified with H1: for the 4DN-primary cells (mESC, mNPC) `hic_eig250` = 4DN
  250 kb compartments bigWig, sign-oriented (no flips needed) and z-scored genome-wide across the
  finite 250 kb bins; the matrix-derived 250 kb eigenvector is kept as `hic_eig250m`. For H9/HCT116
  (GEO primaries, no same-dataset bigWig) `hic_eig250` is the matrix-derived 250 kb eigenvector.
- Augmented CSVs built by raw-text line concatenation (repo columns byte-identical); verified with a
  text-prefix check, not only numeric equality.
- /tmp scratch logs referenced in documents (`/private/tmp/ivmex/*.log`).

## Key results (valid rows / genome-wide Pearson r vs repo `2-stage`)
| cell | dataset | HiC valid rows | r(HiC, 2-stage) | r(HiC, gene_density) | r(HiC_eig250, 2-stage) | r(HiC_locoe50, 2-stage) |
|---|---|---|---|---|---|---|
| H9 | GEO GSE210524 .hic (KR) | 52,736 / 52,773 | 0.713 | 0.331 | 0.724 | −0.224 |
| HCT116 | GEO GSE310051 .hic (KR) | 52,494 / 52,591 | 0.813 | 0.338 | 0.811 | −0.183 |
| mESC | 4DN 4DNFIC21MG3U.mcool (weight) | 42,617 / 43,121 | 0.887 | 0.422 | 0.880 (bigWig) / 0.878 (matrix, eig250m) | −0.386 |
| mNPC | 4DN 4DNFIKK3QG34.mcool (weight) | 42,524 / 43,123 | 0.841 | 0.320 | 0.791 (bigWig) / 0.834 (matrix, eig250m) | −0.260 |

Extra: mESC HiC_insul50 r(2-stage)=0.219; mNPC HiC_insul50 r(2-stage)=0.091.
Per-chromosome r(HiC, 2-stage): H9 0.055 (chr21) … 0.820 (chr6) (chr9 0.33, chr19 0.55);
HCT116 0.630 (chr4) … 0.924 (chr16); mESC 0.824 (chr13) … 0.930 (chr5); mNPC 0.713 (chr13) … 0.916 (chr15).

## Verification
`finalize_cell.py` for all 4 cells: row count == repo CSV (H9 52,773; HCT116 52,591; mESC 43,121;
mNPC 43,123), `chrom`/`date` identical row-by-row, original 27 columns byte-identical to
`repo/transofritto/data/{cell}_genomic.csv`, appended columns 0 NaN/Inf. Results in
`features/{cell}_verify.json`.

## Files
- `data/{H9,HCT116,mESC,mNPC}_genomic_hic.csv` (augmented, row order = repo CSV)
- `data/hic/features/{cell}_hic50kb.csv`, `{cell}_qc.eig.json`, `{cell}_qc.bw.json` (mESC/mNPC), `{cell}_verify.json`, `{cell}_QC.json`, `{cell}_QC.md`
- `data/hic/features/QC.md` (agent-2 section appended; H1 section untouched), `QC.json` (now multi-cell: `cells.{H1,H9,HCT116,mESC,mNPC}`; H1 record unchanged), `qc_round2_agent2_eig100.png`
- `data/hic/STATUS.json` (H9, HCT116, mESC, mNPC = done; H1 entry unchanged; pending_cells = [])
- `data/hic/scripts/{hic_download.py, hic_features.py, bw_features.py, finalize_cell.py, qc_assemble.py, qc_md_cells.py, qc_figure.py}`
- raw: `data/hic/raw/H9/*.hic`, `raw/HCT116/*.hic` + `*.mcool` (validation/fallback), `raw/mESC/`, `raw/mNPC/` (mcool + 2 bigWigs each) — ~40 GB kept
