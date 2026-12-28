# Optuna study `hic_hybrid` — study summary

Generated: 2026-12-22 02:18:10 (from sqlite `runs/optuna_hic_hybrid.db`, trials.csv, per-trial metrics.json)

## Headline

* Study: `hic_hybrid`, direction=MINIMIZE, sampler=TPESampler(seed=42, n_startup_trials=8), pruner=MedianPruner(n_startup_trials=5, n_warmup_steps=1)
* Trials: **30** — COMPLETE: 11, PRUNED: 19
* Objective: best **val KL on chrom 6** (lower is better). Test chrom 9 is only evaluated at the end of each completed trial (not used for selection).
* Best trial: **#15** — val KL **0.06057**
* Search budget: 30 trials × max 6 epochs (early stop patience 3), batch 128, seq_len 32/64, seed 42, MPS (Apple M3, 16 GB), Informer enc_in=10 (9 Soffritto features + HiC=hic_eig100) + frozen H1 Soffritto BiLSTM teacher (hidden 64, layers 4), lstm-teacher decoder, KLDivLoss(batchmean).
* Wall time: study log elapsed 5873 s = 1 h 37 min 53 s (sum of per-trial durations 5871 s = 97.8 min); started 2026-12-22 00:27:54, finished 02:05:47 (nohup log `runs/optuna_hic_hybrid.nohup.log`).
* Data: `data/H1_genomic_hic.csv` sha256 `b9c97a7763a1a0b801553cf36ceaedc9655642c5e85e3b69447f5415f1a44312` (52,770 rows; 27 repo cols + HiC, HiC_locoe50, HiC_eig250, HiC_insul50; only `HiC` used). Train 1–22 except 6,9 (46,584 windows @ seq32 / 45,944 @ seq64), val 6 (3,310 / 3,278), test 9 (2,172 / 2,140).
* No FAILED trials, 0 Tracebacks in the log. All 19 non-complete trials were stopped by the MedianPruner (all at epoch 2).

## Best trial params (trial 15)

| param | value |
|---|---|
| seq_len | 32 |
| d_model | 256 |
| n_heads | 2 |
| e_layers | 1 |
| d_layers | 1 |
| d_ff | 2048 |
| dropout | 0.02728 |
| factor | 5 |
| lr | 5.353e-05 |
| weight_decay | 0.00044 |
| activation | relu |
| attn | full |
| label_len | 16 |
| pred_len | 1 |

* val KL 0.06057 (best epoch 5 of 6); val Spearman 0.9199
* test KL (chr9) 0.06469, Spearman 0.9004, MAE 0.01284, Wasserstein 0.5669, KS 0.2966
* duration 194.1 s (80.8 ms/step), trainable params 2920976, peak RSS 2904.3 MB, MPS driver 3376.6 MB
* val KL per epoch: [0.08026, 0.06755, 0.0629, 0.06515, 0.06057, 0.06117]
* artifacts: `runs/optuna_hic_hybrid/trials/trial_0015/` (best_model.pth, last_model.pth, config.json, metrics.json, train.log), `runs/optuna_hic_hybrid/best_config.json`, `runs/optuna_hic_hybrid/trials.csv`, `runs/optuna_hic_hybrid/optuna.log`

## Top-5 completed trials

| rank | trial | val KL | val Spearman | test KL (chr9) | test Spearman | best ep | epochs | duration s | ms/step | trainable params | seq_len | d_model | heads | e/d layers | d_ff | dropout | factor | lr | weight_decay | act | attn |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 15 | **0.06057** | 0.9199 | 0.06469 | 0.9004 | 5 | 6 | 194 | 80.8 | 2920976 | 32 | 256 | 2 | 1/1 | 2048 | 0.0273 | 5 | 5.35e-05 | 0.00044 | relu | full |
| 2 | 8 | **0.06183** | 0.9231 | 0.06598 | 0.9026 | 6 | 6 | 273 | 116.2 | 4236048 | 32 | 256 | 8 | 2/1 | 2048 | 0.0130 | 5 | 0.000116 | 0.00932 | relu | full |
| 3 | 6 | **0.06196** | 0.9206 | 0.06432 | 0.9016 | 5 | 6 | 336 | 144.3 | 6078480 | 32 | 256 | 2 | 1/3 | 2048 | 0.0709 | 3 | 0.000101 | 0.000513 | relu | full |
| 4 | 23 | **0.06207** | 0.9200 | 0.06527 | 0.8991 | 6 | 6 | 264 | 112.3 | 4499728 | 32 | 256 | 2 | 1/2 | 2048 | 0.0840 | 3 | 7.81e-05 | 0.000229 | relu | full |
| 5 | 12 | **0.06250** | 0.9225 | 0.06461 | 0.9022 | 5 | 6 | 418 | 181.2 | 7393552 | 32 | 256 | 8 | 2/3 | 2048 | 0.0109 | 3 | 6.64e-05 | 0.00221 | relu | full |

## All completed trials (sorted by val KL)

| rank | trial | val KL | test KL | test Sp | best ep | epochs | duration s | seq_len | d_model | heads | e/d | d_ff | dropout | factor | lr | wd | act | attn | trainable params |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 15 | 0.06057 | 0.06469 | 0.9004 | 5 | 6 | 194 | 32 | 256 | 2 | 1/1 | 2048 | 0.027 | 5 | 5.35e-05 | 4.4e-04 | relu | full | 2920976 |
| 2 | 8 | 0.06183 | 0.06598 | 0.9026 | 6 | 6 | 273 | 32 | 256 | 8 | 2/1 | 2048 | 0.013 | 5 | 1.16e-04 | 9.3e-03 | relu | full | 4236048 |
| 3 | 6 | 0.06196 | 0.06432 | 0.9016 | 5 | 6 | 336 | 32 | 256 | 2 | 1/3 | 2048 | 0.071 | 3 | 1.01e-04 | 5.1e-04 | relu | full | 6078480 |
| 4 | 23 | 0.06207 | 0.06527 | 0.8991 | 6 | 6 | 264 | 32 | 256 | 2 | 1/2 | 2048 | 0.084 | 3 | 7.81e-05 | 2.3e-04 | relu | full | 4499728 |
| 5 | 12 | 0.06250 | 0.06461 | 0.9022 | 5 | 6 | 418 | 32 | 256 | 8 | 2/3 | 2048 | 0.011 | 3 | 6.64e-05 | 2.2e-03 | relu | full | 7393552 |
| 6 | 9 | 0.06360 | 0.06648 | 0.8983 | 3 | 6 | 208 | 32 | 256 | 8 | 2/1 | 1024 | 0.011 | 5 | 1.86e-04 | 9.9e-03 | relu | full | 2660112 |
| 7 | 3 | 0.06386 | 0.06494 | 0.8999 | 3 | 6 | 298 | 64 | 256 | 4 | 1/2 | 512 | 0.146 | 3 | 2.04e-04 | 9.4e-05 | gelu | full | 2135824 |
| 8 | 4 | 0.06648 | 0.06887 | 0.8985 | 4 | 6 | 580 | 64 | 256 | 2 | 1/3 | 2048 | 0.163 | 5 | 8.25e-05 | 1.7e-03 | gelu | full | 6078480 |
| 9 | 2 | 0.06782 | 0.06975 | 0.8964 | 6 | 6 | 677 | 32 | 128 | 4 | 3/3 | 2048 | 0.037 | 3 | 4.75e-04 | 1.2e-03 | gelu | prob | 3770640 |
| 10 | 1 | 0.06900 | 0.07162 | 0.8896 | 6 | 6 | 510 | 32 | 256 | 4 | 3/1 | 512 | 0.104 | 5 | 2.75e-05 | 4.5e-04 | relu | prob | 2399248 |
| 11 | 0 | 0.07386 | 0.07539 | 0.8869 | 6 | 6 | 187 | 64 | 128 | 2 | 1/2 | 512 | 0.068 | 3 | 3.12e-05 | 2.8e-04 | relu | full | 741008 |

## Pruned trials (MedianPruner, all pruned at epoch 2)

| trial | val KL @prune | epochs run | duration s | best val KL so far | seq_len | d_model | heads | e/d | d_ff | dropout | factor | lr | wd | act | attn |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 5 | 0.08201 | 2 | 130 | 2 | 64 | 128 | 2 | 3/3 | 1024 | 0.058 | 3 | 3.05e-05 | 1.4e-06 | gelu | full |
| 7 | 0.08971 | 2 | 167 | 2 | 64 | 256 | 4 | 1/2 | 512 | 0.180 | 3 | 3.77e-05 | 2.5e-05 | relu | prob |
| 10 | 0.13909 | 2 | 116 | 2 | 32 | 128 | 8 | 2/1 | 2048 | 0.117 | 5 | 1.11e-05 | 9.7e-03 | relu | prob |
| 11 | 0.07133 | 2 | 89 | 2 | 32 | 256 | 8 | 2/1 | 2048 | 0.084 | 5 | 1.18e-04 | 2.7e-05 | relu | full |
| 13 | 0.07370 | 2 | 110 | 1 | 32 | 256 | 2 | 1/3 | 2048 | 0.045 | 5 | 2.83e-04 | 2.1e-06 | relu | full |
| 14 | 0.07040 | 2 | 90 | 2 | 32 | 256 | 8 | 2/1 | 2048 | 0.101 | 3 | 1.08e-04 | 4.5e-03 | relu | full |
| 16 | 0.06984 | 2 | 67 | 2 | 32 | 256 | 2 | 2/1 | 1024 | 0.032 | 5 | 5.94e-05 | 1.0e-04 | relu | full |
| 17 | 0.08410 | 2 | 65 | 2 | 32 | 256 | 8 | 1/1 | 2048 | 0.023 | 5 | 1.66e-05 | 1.3e-05 | relu | full |
| 18 | 0.08022 | 2 | 116 | 2 | 32 | 128 | 8 | 2/1 | 2048 | 0.050 | 5 | 4.91e-05 | 1.2e-04 | gelu | prob |
| 19 | 0.06949 | 2 | 84 | 2 | 32 | 256 | 2 | 3/1 | 1024 | 0.139 | 5 | 1.39e-04 | 8.6e-04 | relu | full |
| 20 | 0.07077 | 2 | 90 | 2 | 32 | 256 | 8 | 2/1 | 2048 | 0.082 | 5 | 3.67e-04 | 5.4e-06 | relu | full |
| 21 | 0.07119 | 2 | 110 | 2 | 32 | 256 | 2 | 1/3 | 2048 | 0.066 | 3 | 9.54e-05 | 4.2e-04 | relu | full |
| 22 | 0.07271 | 2 | 110 | 2 | 32 | 256 | 2 | 1/3 | 2048 | 0.027 | 5 | 1.63e-04 | 2.9e-03 | relu | full |
| 24 | 0.07009 | 2 | 64 | 2 | 32 | 256 | 2 | 1/1 | 2048 | 0.042 | 5 | 4.60e-05 | 7.8e-04 | relu | full |
| 25 | 0.07534 | 2 | 110 | 1 | 32 | 256 | 2 | 1/3 | 2048 | 0.022 | 5 | 2.04e-04 | 4.3e-03 | relu | full |
| 26 | 0.10850 | 2 | 108 | 2 | 64 | 128 | 2 | 1/1 | 2048 | 0.068 | 3 | 2.33e-05 | 3.0e-05 | gelu | prob |
| 27 | 0.07356 | 2 | 50 | 2 | 32 | 256 | 2 | 1/1 | 1024 | 0.124 | 5 | 5.50e-05 | 6.1e-05 | relu | full |
| 28 | 0.07504 | 2 | 87 | 1 | 32 | 256 | 4 | 3/2 | 512 | 0.011 | 3 | 2.81e-04 | 2.2e-04 | relu | full |
| 29 | 0.07163 | 2 | 165 | 2 | 64 | 128 | 8 | 2/3 | 2048 | 0.062 | 3 | 1.37e-04 | 5.8e-04 | relu | full |

## Observations

* Completed trials by attn: {'full': 9, 'prob': 2}; by activation: {'relu': 8, 'gelu': 3}; by seq_len: {32: 8, 64: 3}; by d_model: {128: 2, 256: 9}.
* Pruned trials (19) by attn: {'full': 15, 'prob': 4}; by activation: {'relu': 16, 'gelu': 3}; epochs run at prune: [2].
* Best observed val KL: 0.06057 (trial 15); median of the 11 completed trials: 0.06360; worst completed: 0.07386 (trial 0).
* Best trial (#15) speed: 80.8 ms/step, 194 s for 6 epochs.
* Pruning was aggressive (median pruner, warmup 1 epoch, only trials 0-4 were startup trials): most discarded configs were stopped at epoch 2, so the ranking is a 6-epoch-budget ranking on val chr6 — re-ranking at 15 epochs can change the order among the top-5 (see `runs/NIGHT_SUMMARY.md` for the trial-15 retrain).
* `trials.csv` / `best_config.json` were written at the end of the study and are complete; sqlite is authoritative.
* The study process (started before the `c6b6478` bookkeeping patch) showed the just-finished trial as `RUNNING` in `trials.csv` during the run; final files are correct.

## Reproduce / resume

```bash
cd "/Users/ozgun/ivmeX/Default Project/transofritto"
nohup caffeinate -dimsu /opt/anaconda3/envs/sago/bin/python repo/transofritto/hic_hybrid/optuna_search.py \
  --study_name hic_hybrid \
  --storage "sqlite:////Users/ozgun/ivmeX/Default Project/transofritto/runs/optuna_hic_hybrid.db" \
  --out_dir "/Users/ozgun/ivmeX/Default Project/transofritto/runs/optuna_hic_hybrid" \
  --cell H1 --data_csv "/Users/ozgun/ivmeX/Default Project/transofritto/data/H1_genomic_hic.csv" \
  --n_trials 30 --epochs 6 --patience 3 --batch_size 128 \
  --pruner median --pruner_startup_trials 5 --pruner_warmup_epochs 1 \
  --num_workers 0 --device mps --seed 42 \
  > "/Users/ozgun/ivmeX/Default Project/transofritto/runs/optuna_hic_hybrid.nohup.log" 2>&1 &
```

Re-running a finished 30-trial study with the same `--n_trials 30` adds 0 trials (Optuna counts existing trials against the budget); raise `--n_trials` to continue.

