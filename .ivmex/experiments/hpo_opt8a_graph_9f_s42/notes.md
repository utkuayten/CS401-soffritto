# Run hpo_opt8a_graph_9f_s42

- **created_at:** 2026-12-28T03:34:22+03:00
- **owner:** ml-trainer
- **status:** completed
- **objective:** Option 8A Optuna HPO: Hi-C graph topology on Soffritto (9f), val chr6 only

## What was run

- model: `{"name": "soffritto_ext HPO"}`
- dataset: `{"name": "H1_genomic_hic.csv", "split": "train chr1-22 \\ {6,9}; val chr6 only (test chr9 never built)", "n_features": 9}`
- hyperparameters: `{"search_space_file": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/_opt78_hpo/opt8a_graph_9f/trials.json"}`
- seed: 42
- code: commit cb1200f2c0325357db0fef54070049aa4b960586 branch hic-integration dirty=True
- command: `python repo/transofritto/archzoo_hic/tune_opt8_graph.py --study opt8a_graph_9f --nf 9 --workers 6 --trials_per_worker 1`
- duration: None s
- hardware: `{"device": "mps", "gpu_count": 1}`

## Eval protocol

HPO / tuning on val chr6 ONLY: every trial runs with --val_only (test chr9 split never built or touched); selection metric = best val chr6 full-chromosome KL; seed 42; short early-stopped budget.

## Metrics

```json
{
  "n_features": 9,
  "n_trials": 14,
  "n_complete": 14,
  "n_pruned": 0,
  "wall_sec_total": 18131.666930675507,
  "best": {
    "number": 7,
    "val_kl": 0.03877600282430649,
    "params": {
      "graph_mode": "input",
      "K": 8,
      "kernel": "cosine3",
      "log10_tau": -0.09289090710855341,
      "gate": 0.13662933196819402,
      "graph_layers": 2,
      "learn_gate": false
    },
    "run_id": "t07_gi_cosine3_K8_t0.807_g0.137_L1"
  },
  "top5": [
    {
      "number": 7,
      "val_kl": 0.03877600282430649,
      "params": {
        "graph_mode": "input",
        "K": 8,
        "kernel": "cosine3",
        "log10_tau": -0.09289090710855341,
        "gate": 0.13662933196819402,
        "graph_layers": 2,
        "learn_gate": false
      },
      "run_id": "t07_gi_cosine3_K8_t0.807_g0.137_L1"
    },
    {
      "number": 9,
      "val_kl": 0.03947031870484352,
      "params": {
        "graph_mode": "input",
        "K": 8,
        "kernel": "cosine3",
        "log10_tau": 0.05923088949417443,
        "gate": 0.12965457779913217,
        "graph_layers": 2,
        "learn_gate": false
      },
      "run_id": "t09_gi_cosine3_K8_t1.15_g0.13_L1"
    },
    {
      "number": 10,
      "val_kl": 0.03987813740968704,
      "params": {
        "graph_mode": "input",
        "K": 8,
        "kernel": "cosine3",
        "log10_tau": -0.05121758121759625,
        "gate": 0.11586662625104584,
        "graph_layers": 2,
        "learn_gate": true
      },
      "run_id": "t10_gi_cosine3_K8_t0.889_g0.116_L1"
    },
    {
      "number": 8,
      "val_kl": 0.03994254395365715,
      "params": {
        "graph_mode": "input",
        "K": 8,
        "kernel": "cosine3",
        "log10_tau": 0.07678022778642263,
        "gate": 0.13992263455612133,
        "graph_layers": 2,
        "learn_gate": false
      },
      "run_id": "t08_gi_cosine3_K8_t1.19_g0.14_L1"
    },
    {
      "number": 13,
      "val_kl": 0.04034239798784256,
      "params": {
        "graph_mode": "input",
        "K": 8,
        "kernel": "cosine3",
        "log10_tau": 0.06632176278607393,
        "gate": 0.21740445713644505,
        "graph_layers": 2,
        "learn_gate": false
      },
      "run_id": "t13_gi_cosine3_K8_t1.17_g0.217_L1"
    }
  ],
  "conclusion": "Option 8A Optuna TPE HPO (val chr6 only, 14 trials): best t07_gi_cosine3_K8_t0.807_g0.137_L1 val 0.03878 (seed-42 baseline 0.03821). See runs/archzoo/OPT8_HIC_TOPOLOGY_REPORT.md",
  "command": "python repo/transofritto/archzoo_hic/tune_opt8_graph.py --study opt8a_graph_9f --nf 9 --workers 6 --trials_per_worker 1"
}
```

## Artifacts

```json
{
  "trials_md": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/_opt78_hpo/opt8a_graph_9f/TRIALS.md",
  "trials_json": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/_opt78_hpo/opt8a_graph_9f/trials.json",
  "best_config": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/_opt78_hpo/opt8a_graph_9f/best_config.json",
  "study_db": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/_opt78_hpo/opt8a_graph_9f/study.db",
  "trial_dirs": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/_opt78_hpo/opt8a_graph_9f"
}
```

## Notes / caveats

Parallel Optuna TPE workers on one SQLite study; every trial is a --val_only subprocess of train_soffritto_ext.py.

## Conclusion

Option 8A Optuna TPE HPO (val chr6 only, 14 trials): best t07_gi_cosine3_K8_t0.807_g0.137_L1 val 0.03878 (seed-42 baseline 0.03821). See runs/archzoo/OPT8_HIC_TOPOLOGY_REPORT.md

