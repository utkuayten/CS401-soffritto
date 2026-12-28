# Superseded: Autoformer seed-42 runs with the failed default config

These are the 4 Autoformer seed-42 runs (`mh_autoformer_*_s42`) from the first seed-42 suite
(2026-12-23 09:56–11:01) under the Autoformer defaults inherited from the PatchTST parser
(`run_longExp.py`): d_model 64, d_ff 1024, moving_avg 25, factor 5, dropout 0.2474,
lr 4.894e-4, weight_decay 5.555e-3, batch 128, constant LR, 150 epochs / patience 25.

Under those values training diverged (train/val KL → 1e2–1e4 by epochs 35–51) and the
deterministic eval-mode output was pathological (same weights: val KL 0.147 with dropout on
vs 0.959 in eval mode). Best-val checkpoints: val chr6 KL 0.377–0.959, test chr9 0.410–1.183.
They are superseded by the validation-only tuned Autoformer config (see README §10,
`runs/multiarch_hic/_tune_autoformer/TRIALS.md`). Kept for the record; `summarize.py` ignores
directories starting with `_`.

Contains (moved here, not deleted): the 4 old run dirs (`runs/multiarch_hic/`), a snapshot of
the pre-tuned summary files, and the 4 old `.ivmex/experiments/` records live in
`.ivmex/experiments/_superseded_autoformer_default/`.
