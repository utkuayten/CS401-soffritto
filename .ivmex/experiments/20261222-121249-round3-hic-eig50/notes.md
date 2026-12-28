# Round 3 — 50 kb eigenvector (hic_eig50) notes

## What ran
- 5 cells sequentially, one chromosome at a time, OPENBLAS_NUM_THREADS=1, gc.collect() per chrom; peak RSS ~2.0 GB.
- Smoke test: H1 chr22 dry run (0.2 s, r2stage=0.747).
- Runtime: H1 110.8 s, H9 103.8 s, HCT116 156.8 s, mESC 73.6 s, mNPC 74.9 s.
- One H1 rerun was needed after a too-strict post-write float assert (`np.array_equal` vs text `%.10g` rounding); the H1 files were restored byte-identically (sha256 matched Round 2) before the clean rerun.

## Anomalies / findings
- H9 chr4 at 50 kb: leading eigenvector uncorrelated with compartment (r=0.177 with 2-stage, 0.247 with eig100); top eigenvalues near-degenerate (56.1 vs 47.7); rank-2 eigenvector gives |r|=0.781 with 2-stage / 0.954 with eig100. Report as unreliable, do not hide. Not changed algorithmically (followed existing recipe).
- H9 chr9 r=0.312 (consistent with weak eig100 0.329); H9 chr21 r=0.018 (eig100 0.055; eig250 0.624 usable).
- HCT116 chr15: KR weights all-NaN at 50 kb -> SCALE fallback (r=0.868, valid rows 1530/1531); flagged in QC.
- 50 kb bin alignment verified explicitly against hictkpy bin table (uniform arange(n)*50000 grid) for all chroms/cells; CSV dates start after 0 in many chroms/gaps (repo-filtered bins), mapped by date//50000.

## Validation
- rows feat = aug = repo for all cells; chrom/date identical; repo 27 columns and pre-existing feature/augmented columns byte-identical and numeric-identical; HiC_eig50 finite (0 NaN/Inf), zero only where valid=0; valid rows zero-valued = 0; genome-wide valid mean/sd within ±0.034 / 0.998-1.007.

## Recommended next step
- Decide whether to mask or replace H9 chr4 (and optionally chr9/chr21) HiC_eig50 for downstream use; otherwise treat HiC_eig50 as drop-in 10th feature.
