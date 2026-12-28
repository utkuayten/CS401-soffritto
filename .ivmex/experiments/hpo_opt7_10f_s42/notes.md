# Run hpo_opt7_10f_s42

- **created_at:** 2026-12-28T03:34:22+03:00
- **owner:** ml-trainer
- **status:** completed
- **objective:** Option 7 calibrated grid HPO over Soffritto loss variants (10f), val chr6 only

## What was run

- model: `{"name": "soffritto_ext HPO"}`
- dataset: `{"name": "H1_genomic_hic.csv", "split": "train chr1-22 \\ {6,9}; val chr6 only (test chr9 never built)", "n_features": 10}`
- hyperparameters: `{"search_space_file": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/_opt78_hpo/opt7_10f/trials.json"}`
- seed: 42
- code: commit cb1200f2c0325357db0fef54070049aa4b960586 branch hic-integration dirty=True
- command: `python repo/transofritto/archzoo_hic/tune_opt7.py --nf 10 --concurrency 6`
- duration: 4906.235049962997 s
- hardware: `{"device": "mps", "gpu_count": 1}`

## Eval protocol

HPO / tuning on val chr6 ONLY: every trial runs with --val_only (test chr9 split never built or touched); selection metric = best val chr6 full-chromosome KL; seed 42; short early-stopped budget.

## Metrics

```json
{
  "n_features": 10,
  "elapsed_sec": 4906.235049962997,
  "n_trials": 16,
  "n_completed": 16,
  "n_failed": 0,
  "epochs_cap": 60,
  "patience": 12,
  "best_per_variant_val_kl": {
    "wasserstein": 0.038985129445791245,
    "none": 0.03935740143060684,
    "entropy": 0.03863667696714401,
    "cdf_bce": 0.038624197244644165,
    "label_ordinal": 0.03807893395423889,
    "label_uniform": 0.03994392976164818,
    "tv": 0.039392441511154175,
    "sinkhorn": 0.039923045784235
  },
  "best_trial": {
    "run_id": "t11_label_ordinal_e0.03",
    "variant": "label_ordinal",
    "eps": 0.03,
    "lam": 0.0,
    "val_kl": 0.03807893395423889,
    "best_epoch": 17,
    "epochs_run": 29
  },
  "conclusion": "Option 7 10f calibrated-grid HPO (val chr6 only): 16/16 trials; best t11_label_ordinal_e0.03 val 0.03808. See runs/archzoo/OPT7_LOSSES_REPORT.md",
  "command": "python repo/transofritto/archzoo_hic/tune_opt7.py --nf 10 --concurrency 6"
}
```

## Artifacts

```json
{
  "trials_md": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/_opt78_hpo/opt7_10f/TRIALS.md",
  "trials_json": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/_opt78_hpo/opt7_10f/trials.json",
  "trials_summary": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/_opt78_hpo/opt7_10f/trials_summary.json",
  "trial_dirs": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/_opt78_hpo/opt7_10f"
}
```

## Notes / caveats

Val-only trials (no test split); every trial dir has config.json/metrics.json/train.log.

## Conclusion

Option 7 10f calibrated-grid HPO (val chr6 only): 16/16 trials; best t11_label_ordinal_e0.03 val 0.03808. See runs/archzoo/OPT7_LOSSES_REPORT.md

