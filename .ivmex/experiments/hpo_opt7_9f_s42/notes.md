# Run hpo_opt7_9f_s42

- **created_at:** 2026-12-28T03:34:22+03:00
- **owner:** ml-trainer
- **status:** completed
- **objective:** Option 7 calibrated grid HPO over Soffritto loss variants (9f), val chr6 only

## What was run

- model: `{"name": "soffritto_ext HPO"}`
- dataset: `{"name": "H1_genomic_hic.csv", "split": "train chr1-22 \\ {6,9}; val chr6 only (test chr9 never built)", "n_features": 9}`
- hyperparameters: `{"search_space_file": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/_opt78_hpo/opt7_9f/trials.json"}`
- seed: 42
- code: commit cb1200f2c0325357db0fef54070049aa4b960586 branch hic-integration dirty=True
- command: `python repo/transofritto/archzoo_hic/tune_opt7.py --nf 9 --concurrency 6`
- duration: 5268.1121780872345 s
- hardware: `{"device": "mps", "gpu_count": 1}`

## Eval protocol

HPO / tuning on val chr6 ONLY: every trial runs with --val_only (test chr9 split never built or touched); selection metric = best val chr6 full-chromosome KL; seed 42; short early-stopped budget.

## Metrics

```json
{
  "n_features": 9,
  "elapsed_sec": 5268.1121780872345,
  "n_trials": 27,
  "n_completed": 27,
  "n_failed": 0,
  "epochs_cap": 60,
  "patience": 12,
  "best_per_variant_val_kl": {
    "none": 0.038209229707717896,
    "label_uniform": 0.03919017314910889,
    "label_ordinal": 0.03855946287512779,
    "cdf_bce": 0.03808902949094772,
    "wasserstein": 0.03754156082868576,
    "entropy": 0.03753716126084328,
    "sinkhorn": 0.03777338191866875,
    "tv": 0.03792950510978699
  },
  "best_trial": {
    "run_id": "t22_entropy_l0.002",
    "variant": "entropy",
    "eps": 0.0,
    "lam": 0.002,
    "val_kl": 0.03753716126084328,
    "best_epoch": 17,
    "epochs_run": 29
  },
  "conclusion": "Option 7 9f calibrated-grid HPO (val chr6 only): 27/27 trials; best t22_entropy_l0.002 val 0.03754. See runs/archzoo/OPT7_LOSSES_REPORT.md",
  "command": "python repo/transofritto/archzoo_hic/tune_opt7.py --nf 9 --concurrency 6"
}
```

## Artifacts

```json
{
  "trials_md": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/_opt78_hpo/opt7_9f/TRIALS.md",
  "trials_json": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/_opt78_hpo/opt7_9f/trials.json",
  "trials_summary": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/_opt78_hpo/opt7_9f/trials_summary.json",
  "trial_dirs": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/_opt78_hpo/opt7_9f"
}
```

## Notes / caveats

Val-only trials (no test split); every trial dir has config.json/metrics.json/train.log.

## Conclusion

Option 7 9f calibrated-grid HPO (val chr6 only): 27/27 trials; best t22_entropy_l0.002 val 0.03754. See runs/archzoo/OPT7_LOSSES_REPORT.md

