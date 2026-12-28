# Run hpo_opt8b_edge_9f_s42

- **created_at:** 2026-12-28T03:34:22+03:00
- **owner:** ml-trainer
- **status:** completed
- **objective:** Option 8B GATxSoffritto Hi-C attention edge-bias grid (9f), val chr6 only

## What was run

- model: `{"name": "soffritto_ext HPO"}`
- dataset: `{"name": "H1_genomic_hic.csv", "split": "train chr1-22 \\ {6,9}; val chr6 only (test chr9 never built)", "n_features": 9}`
- hyperparameters: `{"search_space_file": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/gat_hic/_opt8b_hpo/trials.json"}`
- seed: 42
- code: commit cb1200f2c0325357db0fef54070049aa4b960586 branch hic-integration dirty=True
- command: `python repo/GAT/hic_gat/run_gat_edge.py hpo --nf 9 --concurrency 6 --epochs 100 --patience 20`
- duration: None s
- hardware: `{"device": "mps", "gpu_count": 1}`

## Eval protocol

HPO / tuning on val chr6 ONLY: every trial runs with --val_only (test chr9 split never built or touched); selection metric = best val chr6 full-chromosome KL; seed 42; short early-stopped budget.

## Metrics

```json
{
  "n_features": 9,
  "n_trials": 11,
  "n_complete": 11,
  "reference_none_val_kl": 0.05421844412559018,
  "best": {
    "run_id": "hpo8b_9f_edge_l0.5_s2_seed42",
    "config": {
      "kernel": "laplace",
      "tau": 0.5,
      "scale": 2.0
    },
    "val_kl": 0.05148592681193319
  },
  "top3": [
    {
      "run_id": "hpo8b_9f_edge_l0.5_s2_seed42",
      "val_kl": 0.05148592681193319,
      "delta_vs_none": -0.002732517313656993,
      "config": {
        "kernel": "laplace",
        "tau": 0.5,
        "scale": 2.0
      }
    },
    {
      "run_id": "hpo8b_9f_edge_l0.5_s4_seed42",
      "val_kl": 0.05177867822474064,
      "delta_vs_none": -0.0024397659008495443,
      "config": {
        "kernel": "laplace",
        "tau": 0.5,
        "scale": 4.0
      }
    },
    {
      "run_id": "hpo8b_9f_edge_g0.5_s2_seed42",
      "val_kl": 0.051872218772463466,
      "delta_vs_none": -0.0023462253531267158,
      "config": {
        "kernel": "gauss",
        "tau": 0.5,
        "scale": 2.0
      }
    }
  ],
  "conclusion": "Option 8B GAT Hi-C edge-bias grid (val chr6 only, 11 trials, 100 ep): best hpo8b_9f_edge_l0.5_s2_seed42 val 0.05149 vs none 0.05422. See runs/archzoo/OPT8_HIC_TOPOLOGY_REPORT.md",
  "command": "python repo/GAT/hic_gat/run_gat_edge.py hpo --nf 9 --concurrency 6 --epochs 100 --patience 20"
}
```

## Artifacts

```json
{
  "trials_md": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/gat_hic/_opt8b_hpo/TRIALS.md",
  "trials_json": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/gat_hic/_opt8b_hpo/trials.json",
  "trials_summary": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/gat_hic/_opt8b_hpo/trials_summary.json",
  "trial_dirs": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/gat_hic/_opt8b_hpo"
}
```

## Notes / caveats

Val-only (--val_only: test chr9 never loaded); 11 configs, seed 42, 100 epochs / patience 20.

## Conclusion

Option 8B GAT Hi-C edge-bias grid (val chr6 only, 11 trials, 100 ep): best hpo8b_9f_edge_l0.5_s2_seed42 val 0.05149 vs none 0.05422. See runs/archzoo/OPT8_HIC_TOPOLOGY_REPORT.md

