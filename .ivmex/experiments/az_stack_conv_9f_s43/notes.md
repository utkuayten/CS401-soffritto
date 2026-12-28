# Run az_stack_conv_9f_s43

- **created_at:** 2026-12-27T15:30:23+03:00
- **owner:** ml-trainer
- **status:** completed
- **objective:** Teacher-stacked residual corrector (HPO best 9f config, seed 43) over the frozen H1 Soffritto teacher; val chr6 selection, test chr9 once.

## What was run

- model: `{"name": "StackResidual[stack](conv, enc_in=9)", "params_total": 50192, "params_trainable": 50192, "arch_hparams": {"model_type": "conv", "context": 6, "hidden": 64, "layers": 3, "dropout": 0.0, "model_input": "stack", "in_ch": 25}, "teacher": {"ckpt_path": "/Users/ozgun/ivmeX/Default Project/transofritto/data/teachers/H1_intra_cell_line_model.pth", "hparams_json": "/Users/ozgun/ivmeX/Default Project/transofritto/data/teachers/H1_intra_cell_line_model_hyperparameters.json", "hidden_dim": 64, "num_layers": 4, "input_dim": 9, "num_classes": 16, "n_params": 338448, "hp_json_values": {"hidden_size": 64, "num_layers": 4}, "inferred_from_state_dict": {"hidden": 64, "layers": 4, "input_dim": 9, "num_classes": 16}, "cell": "H1", "frozen": true}}`
- dataset: `{"name": "H1_genomic_hic.csv", "version_or_hash": "5caffa8f691bb129b04ca7b7a821901e25c4fcf3ffdd1ac4fb3a332f8fdcf4ab", "split": "train=[1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] val=[6] test=[9]", "rows": 52770, "n_features": 9, "hic_col": null}`
- hyperparameters: `{"run_id": "az_stack_conv_9f_s43", "cell": "H1", "data_csv": "/Users/ozgun/ivmeX/Default Project/transofritto/data/H1_genomic_hic.csv", "n_features": 9, "hic_col": null, "selected_cols": ["H3K27ac", "H3K27me3", "H3K36me3", "H3K4me1", "H3K4me3", "H3K9me3", "GC_content", "gene_density", "2-stage"], "train_chroms": [1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22], "val_chroms": [6], "test_chroms": [9], "val_only": false, "model_type": "conv", "context": 8, "hidden": 64, "layers": 3, "dropout": 0.0, "lr": 0.0024490962933945786, "weight_decay": 0.0002726318056463926, "lam": 0.02836913478687428, "grad_clip": 1.0, "seg_len": 256, "seg_batch": 16, "eval_len": 1024, "epochs": 200, "patience": 30, "min_delta": 1e-05, "model_input": "stack", "teacher_ckpt": null, "teacher_hidden": null, "teacher_layers": null, "teacher_scaling": "standard", "seed": 43, "device": "mps", "log_every": 0, "log_epochs": true, "run_dir": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_stack_conv_9f_s43", "exp_dir": "/Users/ozgun/ivmeX/Default Project/.ivmex/experiments/az_stack_conv_9f_s43", "runs_root": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo", "exp_root": "/Users/ozgun/ivmeX/Default Project/.ivmex/experiments", "write_record": true, "no_checkpoint": false, "objective": "Teacher-stacked residual corrector (HPO best 9f config, seed 43) over the frozen H1 Soffritto teacher; val chr6 selection, test chr9 once.", "notes": "", "tags": ["h1", "stack_residual", "option1", "final"], "protocol": "honest: train chroms excl. val/test; scalers fit on train chroms only; frozen teacher outputs only (no targets in forward); select/early-stop on val chr6 full-chrom KL; test chr9 built+evaluated once at the end with the best-val checkpoint"}`
- seed: 43
- code: commit 38034af564006ca2e93f88c0e8bf05f1a4c0d3cd branch hic-integration dirty=True
- command: `'/Users/ozgun/ivmeX/Default Project/transofritto/repo/transofritto/archzoo_hic/stack_train.py' --n_features 9 --hic_col HiC --model_input stack --model_type conv --context 8 --hidden 64 --layers 3 --dropout 0.0 --lr 0.0024490962933945786 --weight_decay 0.0002726318056463926 --lam 0.02836913478687428 --epochs 200 --patience 30 --min_delta 1e-5 --seg_len 256 --seg_batch 16 --eval_len 1024 --seed 43 --device mps --runs_root '/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo' --run_id az_stack_conv_9f_s43 --tags h1 stack_residual option1 final --objective 'Teacher-stacked residual corrector (HPO best 9f config, seed 43) over the frozen H1 Soffritto teacher; val chr6 selection, test chr9 once.'`
- duration: 13.729706048965454 s
- hardware: `{"device": "mps", "gpu_count": 1, "peak_memory": "peak RSS 659 MB; peak mps_driver_allocated 1246 MB", "system_memory": {"total_gb": 16.0, "available_gb": 5.95, "used_gb": 6.6, "percent": 62.8}, "epoch_sec_median": 0.12411212921142578, "epoch_sec_first": 0.34850096702575684, "steps_per_epoch": 13, "segments": 195}`

## Eval protocol

Full-chromosome protocol (matches frozen-teacher validation): frozen H1 Soffritto teacher (hidden 64/layers 4, 9 teacher cols, train-chrom z-scored) forward over the whole chromosome (zero initial hidden) -> per-bin log-probs t_logp; residual model input = concat([t_logp, X]) with local context k=6 bins per side (zero-padded chromosome ends; train segments 256 bins, eval segments 1024 bins covering each bin exactly once); final logp = log_softmax(t_logp + delta); loss = KLDiv(batchmean) + 0.02836913478687428 * mean_rows sum_c delta^2. Train chroms [1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] (scalers fit on train only); select/early-stop on val chr6 full-chrom KL; test chr9 evaluated once with the best-val checkpoint.

## Training history

| epoch | train_kl | val_kl | epoch_sec | ms_per_step | mem_mps_driver_mb | mem_rss_mb |
|---|---|---|---|---|---|---|
| 1 | 0.02796 | 0.03688 | 0.3485 | 26.81 | 1246 | 643.7 |
| 2 | 0.02755 | 0.03656 | 0.113 | 8.693 | 1246 | 647.3 |
| 3 | 0.02745 | 0.03680 | 0.1146 | 8.816 | 1246 | 648.7 |
| 4 | 0.02725 | 0.03667 | 0.1191 | 9.16 | 1246 | 649.3 |
| 5 | 0.02726 | 0.03646 | 0.1358 | 10.45 | 1246 | 649.5 |
| 6 | 0.02718 | 0.03670 | 0.1244 | 9.566 | 1246 | 649.9 |
| 7 | 0.02704 | 0.03653 | 0.1254 | 9.644 | 1246 | 650 |
| 8 | 0.02708 | 0.03674 | 0.1245 | 9.581 | 1246 | 650.1 |
| 9 | 0.02701 | 0.03678 | 0.124 | 9.537 | 1246 | 650.3 |
| 10 | 0.02715 | 0.03647 | 0.126 | 9.691 | 1246 | 650.5 |
| 11 | 0.02701 | 0.03648 | 0.1241 | 9.544 | 1246 | 650.7 |
| 12 | 0.02695 | 0.03654 | 0.1249 | 9.611 | 1246 | 651.2 |
| 13 | 0.02698 | 0.03652 | 0.126 | 9.69 | 1246 | 651.4 |
| 14 | 0.02683 | 0.03648 | 0.1237 | 9.512 | 1246 | 651.5 |
| 15 | 0.02670 | 0.03644 | 0.1235 | 9.497 | 1246 | 651.6 |
| 16 | 0.02682 | 0.03650 | 0.124 | 9.536 | 1246 | 651.7 |
| 17 | 0.02681 | 0.03639 | 0.1251 | 9.621 | 1198 | 651.8 |
| 18 | 0.02681 | 0.03635 | 0.1236 | 9.506 | 1198 | 652 |
| 19 | 0.02672 | 0.03643 | 0.1256 | 9.663 | 1198 | 652.1 |
| 20 | 0.02683 | 0.03647 | 0.126 | 9.691 | 1198 | 652.4 |
| 21 | 0.02702 | 0.03647 | 0.1241 | 9.548 | 1178 | 652.5 |
| 22 | 0.02678 | 0.03669 | 0.1219 | 9.38 | 1178 | 652.7 |
| 23 | 0.02669 | 0.03664 | 0.1226 | 9.432 | 1178 | 652.8 |
| 24 | 0.02667 | 0.03643 | 0.1218 | 9.366 | 1178 | 653 |
| 25 | 0.02658 | 0.03688 | 0.123 | 9.46 | 1178 | 653.1 |
| 26 | 0.02658 | 0.03645 | 0.1254 | 9.643 | 1178 | 653.2 |
| 27 | 0.02673 | 0.03698 | 0.1253 | 9.64 | 1178 | 653.3 |
| 28 | 0.02663 | 0.03633 | 0.125 | 9.612 | 1178 | 653.5 |
| 29 | 0.02646 | 0.03661 | 0.1242 | 9.552 | 1178 | 654.1 |
| 30 | 0.02640 | 0.03625 | 0.123 | 9.46 | 1164 | 654.2 |
| 31 | 0.02661 | 0.03618 | 0.1233 | 9.485 | 1164 | 654.4 |
| 32 | 0.02646 | 0.03657 | 0.122 | 9.387 | 1160 | 654.5 |
| 33 | 0.02643 | 0.03646 | 0.1241 | 9.547 | 1140 | 654.7 |
| 34 | 0.02644 | 0.03653 | 0.1246 | 9.587 | 1104 | 654.8 |
| 35 | 0.02627 | 0.03645 | 0.1215 | 9.345 | 1104 | 655 |
| 36 | 0.02631 | 0.03639 | 0.122 | 9.388 | 1104 | 655.1 |
| 37 | 0.02627 | 0.03634 | 0.1294 | 9.952 | 1104 | 655.8 |
| 38 | 0.02622 | 0.03637 | 0.1216 | 9.353 | 1104 | 656 |
| 39 | 0.02624 | 0.03670 | 0.1211 | 9.312 | 1104 | 656.1 |
| 40 | 0.02626 | 0.03655 | 0.1206 | 9.276 | 1104 | 656.2 |
| 41 | 0.02646 | 0.03634 | 0.1224 | 9.417 | 1104 | 656.3 |
| 42 | 0.02634 | 0.03626 | 0.1252 | 9.631 | 1104 | 656.5 |
| 43 | 0.02608 | 0.03640 | 0.1249 | 9.606 | 1104 | 656.6 |
| 44 | 0.02625 | 0.03686 | 0.1235 | 9.503 | 1104 | 656.8 |
| 45 | 0.02629 | 0.03651 | 0.1247 | 9.596 | 1104 | 656.9 |
| 46 | 0.02608 | 0.03648 | 0.1259 | 9.684 | 1104 | 657 |
| 47 | 0.02608 | 0.03659 | 0.1243 | 9.559 | 1104 | 657.2 |
| 48 | 0.02618 | 0.03629 | 0.1241 | 9.548 | 1104 | 657.3 |
| 49 | 0.02605 | 0.03638 | 0.1234 | 9.494 | 1104 | 657.4 |
| 50 | 0.02602 | 0.03661 | 0.1245 | 9.573 | 1104 | 657.6 |
| 51 | 0.02597 | 0.03679 | 0.1237 | 9.516 | 1104 | 657.7 |
| 52 | 0.02623 | 0.03666 | 0.1233 | 9.484 | 1104 | 657.8 |
| 53 | 0.02594 | 0.03630 | 0.1235 | 9.499 | 1104 | 658 |
| 54 | 0.02592 | 0.03647 | 0.123 | 9.462 | 1104 | 658.1 |
| 55 | 0.02574 | 0.03645 | 0.1238 | 9.523 | 1104 | 658.2 |
| 56 | 0.02594 | 0.03646 | 0.1257 | 9.672 | 1104 | 658.3 |
| 57 | 0.02577 | 0.03660 | 0.1251 | 9.624 | 1104 | 658.5 |
| 58 | 0.02574 | 0.03652 | 0.1242 | 9.557 | 1104 | 658.6 |
| 59 | 0.02583 | 0.03632 | 0.1257 | 9.667 | 1104 | 658.8 |
| 60 | 0.02574 | 0.03660 | 0.1266 | 9.738 | 1104 | 658.9 |
| 61 | 0.02583 | 0.03647 | 0.1225 | 9.427 | 1104 | 659 |

## Metrics

```json
{
  "final": {
    "best_val_kl": 0.0361767001321448,
    "best_epoch": 31,
    "epochs_run": 61,
    "epochs_cap": 200,
    "cap_binding": false,
    "best_epoch_is_last": false,
    "val": {
      "KL": 0.036176700151164275,
      "MAE": 0.009577306393885307,
      "MSE": 0.00022787184935136337,
      "RMSE": 0.015095424782077626,
      "SpearmanR": 0.9412640403094666,
      "Wasserstein": 0.41411952849796574,
      "KSstat": 0.28717833632555356,
      "KL_batchmean_rows": 0.0361767001321448
    },
    "val_reload_check_abs_delta": 0.0,
    "val_per_chrom": {
      "6": {
        "rows": 3342,
        "metrics": {
          "KL": 0.036176700151164275,
          "MAE": 0.009577306393885307,
          "MSE": 0.00022787184935136337,
          "RMSE": 0.015095424782077626,
          "SpearmanR": 0.9412640403094666,
          "Wasserstein": 0.41411952849796574,
          "KSstat": 0.28717833632555356,
          "KL_batchmean_rows": 0.0361767001321448
        },
        "teacher_kl": 0.03686950441705372,
        "delta_rms": 0.035086408257484436
      }
    },
    "test": {
      "KL": 0.037907221292478165,
      "MAE": 0.009546970802079094,
      "MSE": 0.00024122254811085914,
      "RMSE": 0.0155313408342892,
      "SpearmanR": 0.9308988884307876,
      "Wasserstein": 0.425002147998752,
      "KSstat": 0.2796619782214156,
      "KL_batchmean_rows": 0.03790722112042518
    },
    "test_per_chrom": {
      "9": {
        "rows": 2204,
        "metrics": {
          "KL": 0.037907221292478165,
          "MAE": 0.009546970802079094,
          "MSE": 0.00024122254811085914,
          "RMSE": 0.0155313408342892,
          "SpearmanR": 0.9308988884307876,
          "Wasserstein": 0.425002147998752,
          "KSstat": 0.2796619782214156,
          "KL_batchmean_rows": 0.03790722112042518
        },
        "teacher_kl": 0.03883084619033071,
        "delta_rms": 0.03543773666024208
      }
    }
  },
  "history": [
    {
      "epoch": 1,
      "train_kl": 0.02795941039348564,
      "train_reg": 0.004061268981173213,
      "val_kl": 0.03688145039445442,
      "best_val_kl": 0.03688145039445442,
      "best_epoch": 1,
      "epoch_sec": 0.34850096702575684,
      "ms_per_step": 26.807766694288986,
      "steps": 13,
      "delta_rms_val": 0.017306549474596977,
      "mem_rss_mb": 643.7,
      "mem_peak_rss_mb": 646.1,
      "mem_mps_driver_mb": 1246.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 2,
      "train_kl": 0.027550573961601967,
      "train_reg": 0.007363945044673441,
      "val_kl": 0.036559167534564674,
      "best_val_kl": 0.036559167534564674,
      "best_epoch": 2,
      "epoch_sec": 0.11301422119140625,
      "ms_per_step": 8.693401630108173,
      "steps": 13,
      "delta_rms_val": 0.01931857131421566,
      "mem_rss_mb": 647.3,
      "mem_peak_rss_mb": 647.3,
      "mem_mps_driver_mb": 1246.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 3,
      "train_kl": 0.02745051630222818,
      "train_reg": 0.008980998298781288,
      "val_kl": 0.036799062290653196,
      "best_val_kl": 0.036559167534564674,
      "best_epoch": 2,
      "epoch_sec": 0.11460423469543457,
      "ms_per_step": 8.815710361187275,
      "steps": 13,
      "delta_rms_val": 0.023449501022696495,
      "mem_rss_mb": 648.7,
      "mem_peak_rss_mb": 648.7,
      "mem_mps_driver_mb": 1246.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 4,
      "train_kl": 0.02725235587579165,
      "train_reg": 0.009946726464181122,
      "val_kl": 0.0366673879263046,
      "best_val_kl": 0.036559167534564674,
      "best_epoch": 2,
      "epoch_sec": 0.1190791130065918,
      "ms_per_step": 9.159931769737831,
      "steps": 13,
      "delta_rms_val": 0.03021981753408909,
      "mem_rss_mb": 649.3,
      "mem_peak_rss_mb": 649.3,
      "mem_mps_driver_mb": 1246.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 5,
      "train_kl": 0.02726402814800903,
      "train_reg": 0.009951533360892533,
      "val_kl": 0.03645875714423459,
      "best_val_kl": 0.03645875714423459,
      "best_epoch": 5,
      "epoch_sec": 0.13581180572509766,
      "ms_per_step": 10.447061978853666,
      "steps": 13,
      "delta_rms_val": 0.02820766344666481,
      "mem_rss_mb": 649.5,
      "mem_peak_rss_mb": 649.5,
      "mem_mps_driver_mb": 1246.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 6,
      "train_kl": 0.027177881534775683,
      "train_reg": 0.011670392864259433,
      "val_kl": 0.036702023367110106,
      "best_val_kl": 0.03645875714423459,
      "best_epoch": 5,
      "epoch_sec": 0.12435579299926758,
      "ms_per_step": 9.56583023071289,
      "steps": 13,
      "delta_rms_val": 0.0294010192155838,
      "mem_rss_mb": 649.9,
      "mem_peak_rss_mb": 649.9,
      "mem_mps_driver_mb": 1246.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 7,
      "train_kl": 0.027037282968083543,
      "train_reg": 0.013142817661781657,
      "val_kl": 0.03653472957589506,
      "best_val_kl": 0.03645875714423459,
      "best_epoch": 5,
      "epoch_sec": 0.12537312507629395,
      "ms_per_step": 9.644086544330303,
      "steps": 13,
      "delta_rms_val": 0.028457269072532654,
      "mem_rss_mb": 650.0,
      "mem_peak_rss_mb": 650.0,
      "mem_mps_driver_mb": 1246.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 8,
      "train_kl": 0.027079717230254333,
      "train_reg": 0.011893683212947946,
      "val_kl": 0.03674070354140328,
      "best_val_kl": 0.03645875714423459,
      "best_epoch": 5,
      "epoch_sec": 0.12454986572265625,
      "ms_per_step": 9.580758901742788,
      "steps": 13,
      "delta_rms_val": 0.028745044022798538,
      "mem_rss_mb": 650.1,
      "mem_peak_rss_mb": 650.1,
      "mem_mps_driver_mb": 1246.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 9,
      "train_kl": 0.027011261394376155,
      "train_reg": 0.012894433142217238,
      "val_kl": 0.036781947842542385,
      "best_val_kl": 0.03645875714423459,
      "best_epoch": 5,
      "epoch_sec": 0.12398695945739746,
      "ms_per_step": 9.537458419799805,
      "steps": 13,
      "delta_rms_val": 0.030828796327114105,
      "mem_rss_mb": 650.3,
      "mem_peak_rss_mb": 650.3,
      "mem_mps_driver_mb": 1246.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 10,
      "train_kl": 0.027148960485288285,
      "train_reg": 0.010815534338439235,
      "val_kl": 0.03646896031139043,
      "best_val_kl": 0.03645875714423459,
      "best_epoch": 5,
      "epoch_sec": 0.12598586082458496,
      "ms_per_step": 9.691220063429613,
      "steps": 13,
      "delta_rms_val": 0.0297040194272995,
      "mem_rss_mb": 650.5,
      "mem_peak_rss_mb": 650.5,
      "mem_mps_driver_mb": 1246.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 11,
      "train_kl": 0.027007803981196038,
      "train_reg": 0.012881902835928863,
      "val_kl": 0.0364792797201778,
      "best_val_kl": 0.03645875714423459,
      "best_epoch": 5,
      "epoch_sec": 0.12406778335571289,
      "ms_per_step": 9.543675642747145,
      "steps": 13,
      "delta_rms_val": 0.03043888695538044,
      "mem_rss_mb": 650.7,
      "mem_peak_rss_mb": 650.7,
      "mem_mps_driver_mb": 1246.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 12,
      "train_kl": 0.02694551742460699,
      "train_reg": 0.014018744738194595,
      "val_kl": 0.036540894574013535,
      "best_val_kl": 0.03645875714423459,
      "best_epoch": 5,
      "epoch_sec": 0.12494087219238281,
      "ms_per_step": 9.610836322490986,
      "steps": 13,
      "delta_rms_val": 0.03146578371524811,
      "mem_rss_mb": 651.2,
      "mem_peak_rss_mb": 651.2,
      "mem_mps_driver_mb": 1246.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 13,
      "train_kl": 0.026978825737016824,
      "train_reg": 0.012975498275542147,
      "val_kl": 0.036518336228453796,
      "best_val_kl": 0.03645875714423459,
      "best_epoch": 5,
      "epoch_sec": 0.12597107887268066,
      "ms_per_step": 9.690082990206205,
      "steps": 13,
      "delta_rms_val": 0.028782222419977188,
      "mem_rss_mb": 651.4,
      "mem_peak_rss_mb": 651.4,
      "mem_mps_driver_mb": 1246.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 14,
      "train_kl": 0.02683341762018012,
      "train_reg": 0.014664272375774966,
      "val_kl": 0.036479888724249926,
      "best_val_kl": 0.03645875714423459,
      "best_epoch": 5,
      "epoch_sec": 0.12365198135375977,
      "ms_per_step": 9.511690873366137,
      "steps": 13,
      "delta_rms_val": 0.030524808913469315,
      "mem_rss_mb": 651.5,
      "mem_peak_rss_mb": 651.5,
      "mem_mps_driver_mb": 1246.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 15,
      "train_kl": 0.02670396720838605,
      "train_reg": 0.01656342743568652,
      "val_kl": 0.036443076021027185,
      "best_val_kl": 0.036443076021027185,
      "best_epoch": 15,
      "epoch_sec": 0.12346506118774414,
      "ms_per_step": 9.497312399057241,
      "steps": 13,
      "delta_rms_val": 0.030318088829517365,
      "mem_rss_mb": 651.6,
      "mem_peak_rss_mb": 651.6,
      "mem_mps_driver_mb": 1246.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 16,
      "train_kl": 0.02682105970510422,
      "train_reg": 0.01501301811530687,
      "val_kl": 0.03650393161301367,
      "best_val_kl": 0.036443076021027185,
      "best_epoch": 15,
      "epoch_sec": 0.12396907806396484,
      "ms_per_step": 9.536082927997295,
      "steps": 13,
      "delta_rms_val": 0.02663164958357811,
      "mem_rss_mb": 651.7,
      "mem_peak_rss_mb": 651.7,
      "mem_mps_driver_mb": 1246.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 17,
      "train_kl": 0.026811405924960906,
      "train_reg": 0.015370946191582597,
      "val_kl": 0.036388720537051986,
      "best_val_kl": 0.036388720537051986,
      "best_epoch": 17,
      "epoch_sec": 0.1250760555267334,
      "ms_per_step": 9.621235040517954,
      "steps": 13,
      "delta_rms_val": 0.033506445586681366,
      "mem_rss_mb": 651.8,
      "mem_peak_rss_mb": 651.8,
      "mem_mps_driver_mb": 1198.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 18,
      "train_kl": 0.026812345579938023,
      "train_reg": 0.014422271954367898,
      "val_kl": 0.03635460198984989,
      "best_val_kl": 0.03635460198984989,
      "best_epoch": 18,
      "epoch_sec": 0.12358283996582031,
      "ms_per_step": 9.5063723050631,
      "steps": 13,
      "delta_rms_val": 0.030806727707386017,
      "mem_rss_mb": 652.0,
      "mem_peak_rss_mb": 652.0,
      "mem_mps_driver_mb": 1198.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 19,
      "train_kl": 0.026717360756886476,
      "train_reg": 0.017124813426157872,
      "val_kl": 0.03642755020742471,
      "best_val_kl": 0.03635460198984989,
      "best_epoch": 18,
      "epoch_sec": 0.12562203407287598,
      "ms_per_step": 9.66323339022123,
      "steps": 13,
      "delta_rms_val": 0.033110469579696655,
      "mem_rss_mb": 652.1,
      "mem_peak_rss_mb": 652.1,
      "mem_mps_driver_mb": 1198.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 20,
      "train_kl": 0.026830379729402616,
      "train_reg": 0.017554734961766964,
      "val_kl": 0.03646502447485127,
      "best_val_kl": 0.03635460198984989,
      "best_epoch": 18,
      "epoch_sec": 0.1259768009185791,
      "ms_per_step": 9.690523147583008,
      "steps": 13,
      "delta_rms_val": 0.02138604409992695,
      "mem_rss_mb": 652.4,
      "mem_peak_rss_mb": 652.4,
      "mem_mps_driver_mb": 1198.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 21,
      "train_kl": 0.027020823146067793,
      "train_reg": 0.012180778941903742,
      "val_kl": 0.03647399203895646,
      "best_val_kl": 0.03635460198984989,
      "best_epoch": 18,
      "epoch_sec": 0.12411999702453613,
      "ms_per_step": 9.547692078810472,
      "steps": 13,
      "delta_rms_val": 0.02955293096601963,
      "mem_rss_mb": 652.5,
      "mem_peak_rss_mb": 652.5,
      "mem_mps_driver_mb": 1178.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 22,
      "train_kl": 0.02678328339962152,
      "train_reg": 0.015087622906603286,
      "val_kl": 0.03668677203499307,
      "best_val_kl": 0.03635460198984989,
      "best_epoch": 18,
      "epoch_sec": 0.1219339370727539,
      "ms_per_step": 9.37953362098107,
      "steps": 13,
      "delta_rms_val": 0.03065616823732853,
      "mem_rss_mb": 652.7,
      "mem_peak_rss_mb": 652.7,
      "mem_mps_driver_mb": 1178.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 23,
      "train_kl": 0.02669051580476415,
      "train_reg": 0.016318552592958117,
      "val_kl": 0.0366381559020949,
      "best_val_kl": 0.03635460198984989,
      "best_epoch": 18,
      "epoch_sec": 0.1226191520690918,
      "ms_per_step": 9.432242466853214,
      "steps": 13,
      "delta_rms_val": 0.034821026027202606,
      "mem_rss_mb": 652.8,
      "mem_peak_rss_mb": 652.8,
      "mem_mps_driver_mb": 1178.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 24,
      "train_kl": 0.026667175643919433,
      "train_reg": 0.01643926265837087,
      "val_kl": 0.036430200742558976,
      "best_val_kl": 0.03635460198984989,
      "best_epoch": 18,
      "epoch_sec": 0.12175202369689941,
      "ms_per_step": 9.365540284376879,
      "steps": 13,
      "delta_rms_val": 0.030416887253522873,
      "mem_rss_mb": 653.0,
      "mem_peak_rss_mb": 653.0,
      "mem_mps_driver_mb": 1178.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 25,
      "train_kl": 0.02657732335152775,
      "train_reg": 0.017824398727849942,
      "val_kl": 0.03687646098028742,
      "best_val_kl": 0.03635460198984989,
      "best_epoch": 18,
      "epoch_sec": 0.12298393249511719,
      "ms_per_step": 9.4603024996244,
      "steps": 13,
      "delta_rms_val": 0.031479883939027786,
      "mem_rss_mb": 653.1,
      "mem_peak_rss_mb": 653.1,
      "mem_mps_driver_mb": 1178.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 26,
      "train_kl": 0.02657863589489775,
      "train_reg": 0.017803279903104242,
      "val_kl": 0.03645212376961777,
      "best_val_kl": 0.03635460198984989,
      "best_epoch": 18,
      "epoch_sec": 0.1253528594970703,
      "ms_per_step": 9.642527653620792,
      "steps": 13,
      "delta_rms_val": 0.031211519613862038,
      "mem_rss_mb": 653.2,
      "mem_peak_rss_mb": 653.2,
      "mem_mps_driver_mb": 1178.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 27,
      "train_kl": 0.026725601824576343,
      "train_reg": 0.015843551372872564,
      "val_kl": 0.036981680300298386,
      "best_val_kl": 0.03635460198984989,
      "best_epoch": 18,
      "epoch_sec": 0.12531805038452148,
      "ms_per_step": 9.639850029578575,
      "steps": 13,
      "delta_rms_val": 0.03238760307431221,
      "mem_rss_mb": 653.3,
      "mem_peak_rss_mb": 653.3,
      "mem_mps_driver_mb": 1178.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 28,
      "train_kl": 0.026628251096942748,
      "train_reg": 0.01787758574736805,
      "val_kl": 0.03633178894377061,
      "best_val_kl": 0.03633178894377061,
      "best_epoch": 28,
      "epoch_sec": 0.12495303153991699,
      "ms_per_step": 9.61177165691669,
      "steps": 13,
      "delta_rms_val": 0.03192676231265068,
      "mem_rss_mb": 653.5,
      "mem_peak_rss_mb": 653.5,
      "mem_mps_driver_mb": 1178.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 29,
      "train_kl": 0.02646373501385911,
      "train_reg": 0.01905245863547441,
      "val_kl": 0.03660625773000395,
      "best_val_kl": 0.03633178894377061,
      "best_epoch": 28,
      "epoch_sec": 0.12418103218078613,
      "ms_per_step": 9.552387090829702,
      "steps": 13,
      "delta_rms_val": 0.032562270760536194,
      "mem_rss_mb": 654.1,
      "mem_peak_rss_mb": 654.1,
      "mem_mps_driver_mb": 1178.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 30,
      "train_kl": 0.026397740734503173,
      "train_reg": 0.019871440470674934,
      "val_kl": 0.03625450634042464,
      "best_val_kl": 0.03625450634042464,
      "best_epoch": 30,
      "epoch_sec": 0.12297701835632324,
      "ms_per_step": 9.459770642794096,
      "steps": 13,
      "delta_rms_val": 0.036111053079366684,
      "mem_rss_mb": 654.2,
      "mem_peak_rss_mb": 654.2,
      "mem_mps_driver_mb": 1164.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 31,
      "train_kl": 0.02660956949606322,
      "train_reg": 0.01794169373050939,
      "val_kl": 0.0361767001321448,
      "best_val_kl": 0.0361767001321448,
      "best_epoch": 31,
      "epoch_sec": 0.12331080436706543,
      "ms_per_step": 9.485446489774263,
      "steps": 13,
      "delta_rms_val": 0.035086408257484436,
      "mem_rss_mb": 654.4,
      "mem_peak_rss_mb": 654.4,
      "mem_mps_driver_mb": 1164.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 32,
      "train_kl": 0.026456836096698827,
      "train_reg": 0.018813025025876787,
      "val_kl": 0.036571239986969144,
      "best_val_kl": 0.0361767001321448,
      "best_epoch": 31,
      "epoch_sec": 0.12203121185302734,
      "ms_per_step": 9.387016296386719,
      "steps": 13,
      "delta_rms_val": 0.030138444155454636,
      "mem_rss_mb": 654.5,
      "mem_peak_rss_mb": 654.5,
      "mem_mps_driver_mb": 1160.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 33,
      "train_kl": 0.026433877765488018,
      "train_reg": 0.01881961864873662,
      "val_kl": 0.03646044273845578,
      "best_val_kl": 0.0361767001321448,
      "best_epoch": 31,
      "epoch_sec": 0.12411212921142578,
      "ms_per_step": 9.547086862417368,
      "steps": 13,
      "delta_rms_val": 0.032094601541757584,
      "mem_rss_mb": 654.7,
      "mem_peak_rss_mb": 654.7,
      "mem_mps_driver_mb": 1140.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 34,
      "train_kl": 0.0264406019193282,
      "train_reg": 0.018883048601552033,
      "val_kl": 0.036533580917671046,
      "best_val_kl": 0.0361767001321448,
      "best_epoch": 31,
      "epoch_sec": 0.1246330738067627,
      "ms_per_step": 9.58715952359713,
      "steps": 13,
      "delta_rms_val": 0.0372135229408741,
      "mem_rss_mb": 654.8,
      "mem_peak_rss_mb": 654.8,
      "mem_mps_driver_mb": 1104.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 35,
      "train_kl": 0.026265996182936933,
      "train_reg": 0.02188447467213162,
      "val_kl": 0.036449296963311145,
      "best_val_kl": 0.0361767001321448,
      "best_epoch": 31,
      "epoch_sec": 0.12148690223693848,
      "ms_per_step": 9.345146325918344,
      "steps": 13,
      "delta_rms_val": 0.03952233865857124,
      "mem_rss_mb": 655.0,
      "mem_peak_rss_mb": 655.0,
      "mem_mps_driver_mb": 1104.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 36,
      "train_kl": 0.026312939984941334,
      "train_reg": 0.021037415305965687,
      "val_kl": 0.03639345101564037,
      "best_val_kl": 0.0361767001321448,
      "best_epoch": 31,
      "epoch_sec": 0.12204313278198242,
      "ms_per_step": 9.387933290921724,
      "steps": 13,
      "delta_rms_val": 0.03701990842819214,
      "mem_rss_mb": 655.1,
      "mem_peak_rss_mb": 655.1,
      "mem_mps_driver_mb": 1104.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 37,
      "train_kl": 0.026272333354892548,
      "train_reg": 0.022801335136778938,
      "val_kl": 0.03633608109642124,
      "best_val_kl": 0.0361767001321448,
      "best_epoch": 31,
      "epoch_sec": 0.129378080368042,
      "ms_per_step": 9.952160028310923,
      "steps": 13,
      "delta_rms_val": 0.03366614878177643,
      "mem_rss_mb": 655.8,
      "mem_peak_rss_mb": 655.8,
      "mem_mps_driver_mb": 1104.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 38,
      "train_kl": 0.026223245248687285,
      "train_reg": 0.021059438496068884,
      "val_kl": 0.03636836573351459,
      "best_val_kl": 0.0361767001321448,
      "best_epoch": 31,
      "epoch_sec": 0.12158370018005371,
      "ms_per_step": 9.352592321542593,
      "steps": 13,
      "delta_rms_val": 0.03604614734649658,
      "mem_rss_mb": 656.0,
      "mem_peak_rss_mb": 656.0,
      "mem_mps_driver_mb": 1104.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 39,
      "train_kl": 0.026238428355642225,
      "train_reg": 0.020607198860429072,
      "val_kl": 0.03669990764809677,
      "best_val_kl": 0.0361767001321448,
      "best_epoch": 31,
      "epoch_sec": 0.12105202674865723,
      "ms_per_step": 9.311694365281324,
      "steps": 13,
      "delta_rms_val": 0.04235789552330971,
      "mem_rss_mb": 656.1,
      "mem_peak_rss_mb": 656.1,
      "mem_mps_driver_mb": 1104.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 40,
      "train_kl": 0.02625639743495694,
      "train_reg": 0.023724450191866916,
      "val_kl": 0.036549452945662426,
      "best_val_kl": 0.0361767001321448,
      "best_epoch": 31,
      "epoch_sec": 0.12058591842651367,
      "ms_per_step": 9.27583987896259,
      "steps": 13,
      "delta_rms_val": 0.029443765059113503,
      "mem_rss_mb": 656.2,
      "mem_peak_rss_mb": 656.2,
      "mem_mps_driver_mb": 1104.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 41,
      "train_kl": 0.026462455839068567,
      "train_reg": 0.018993176614986985,
      "val_kl": 0.03634129425409894,
      "best_val_kl": 0.0361767001321448,
      "best_epoch": 31,
      "epoch_sec": 0.12241721153259277,
      "ms_per_step": 9.416708579430214,
      "steps": 13,
      "delta_rms_val": 0.034512441605329514,
      "mem_rss_mb": 656.3,
      "mem_peak_rss_mb": 656.3,
      "mem_mps_driver_mb": 1104.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 42,
      "train_kl": 0.026340137099190555,
      "train_reg": 0.020814523688471285,
      "val_kl": 0.036258199319428086,
      "best_val_kl": 0.0361767001321448,
      "best_epoch": 31,
      "epoch_sec": 0.12520194053649902,
      "ms_per_step": 9.630918502807617,
      "steps": 13,
      "delta_rms_val": 0.03646592050790787,
      "mem_rss_mb": 656.5,
      "mem_peak_rss_mb": 656.5,
      "mem_mps_driver_mb": 1104.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 43,
      "train_kl": 0.026077897047146577,
      "train_reg": 0.02548596026275232,
      "val_kl": 0.036397293114347085,
      "best_val_kl": 0.0361767001321448,
      "best_epoch": 31,
      "epoch_sec": 0.12487506866455078,
      "ms_per_step": 9.605774512657753,
      "steps": 13,
      "delta_rms_val": 0.033479418605566025,
      "mem_rss_mb": 656.6,
      "mem_peak_rss_mb": 656.6,
      "mem_mps_driver_mb": 1104.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 44,
      "train_kl": 0.0262543488518,
      "train_reg": 0.01910041172865809,
      "val_kl": 0.036856756159867235,
      "best_val_kl": 0.0361767001321448,
      "best_epoch": 31,
      "epoch_sec": 0.12354207038879395,
      "ms_per_step": 9.50323618375338,
      "steps": 13,
      "delta_rms_val": 0.03866850212216377,
      "mem_rss_mb": 656.8,
      "mem_peak_rss_mb": 656.8,
      "mem_mps_driver_mb": 1104.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 45,
      "train_kl": 0.02628645396123396,
      "train_reg": 0.02314866811891236,
      "val_kl": 0.03651071243463055,
      "best_val_kl": 0.0361767001321448,
      "best_epoch": 31,
      "epoch_sec": 0.12474417686462402,
      "ms_per_step": 9.595705912663387,
      "steps": 13,
      "delta_rms_val": 0.031777139753103256,
      "mem_rss_mb": 656.9,
      "mem_peak_rss_mb": 656.9,
      "mem_mps_driver_mb": 1104.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 46,
      "train_kl": 0.026080636226502835,
      "train_reg": 0.023018261260409352,
      "val_kl": 0.03647591812120453,
      "best_val_kl": 0.0361767001321448,
      "best_epoch": 31,
      "epoch_sec": 0.1258859634399414,
      "ms_per_step": 9.683535649226261,
      "steps": 13,
      "delta_rms_val": 0.03368961066007614,
      "mem_rss_mb": 657.0,
      "mem_peak_rss_mb": 657.0,
      "mem_mps_driver_mb": 1104.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 47,
      "train_kl": 0.026083011951189606,
      "train_reg": 0.024289498587832987,
      "val_kl": 0.036586979013889645,
      "best_val_kl": 0.0361767001321448,
      "best_epoch": 31,
      "epoch_sec": 0.12426304817199707,
      "ms_per_step": 9.558696013230543,
      "steps": 13,
      "delta_rms_val": 0.03049623593688011,
      "mem_rss_mb": 657.2,
      "mem_peak_rss_mb": 657.2,
      "mem_mps_driver_mb": 1104.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 48,
      "train_kl": 0.026183367632012344,
      "train_reg": 0.021811337415655902,
      "val_kl": 0.03629184376991577,
      "best_val_kl": 0.0361767001321448,
      "best_epoch": 31,
      "epoch_sec": 0.12412810325622559,
      "ms_per_step": 9.548315635094276,
      "steps": 13,
      "delta_rms_val": 0.03465672954916954,
      "mem_rss_mb": 657.3,
      "mem_peak_rss_mb": 657.3,
      "mem_mps_driver_mb": 1104.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 49,
      "train_kl": 0.02604905531331316,
      "train_reg": 0.023437878755307007,
      "val_kl": 0.03637946514405111,
      "best_val_kl": 0.0361767001321448,
      "best_epoch": 31,
      "epoch_sec": 0.12341594696044922,
      "ms_per_step": 9.493534381573017,
      "steps": 13,
      "delta_rms_val": 0.03840705379843712,
      "mem_rss_mb": 657.4,
      "mem_peak_rss_mb": 657.4,
      "mem_mps_driver_mb": 1104.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 50,
      "train_kl": 0.02602317119586797,
      "train_reg": 0.024647364253407005,
      "val_kl": 0.036607480236463666,
      "best_val_kl": 0.0361767001321448,
      "best_epoch": 31,
      "epoch_sec": 0.1244502067565918,
      "ms_per_step": 9.573092827430138,
      "steps": 13,
      "delta_rms_val": 0.04503718391060829,
      "mem_rss_mb": 657.6,
      "mem_peak_rss_mb": 657.6,
      "mem_mps_driver_mb": 1104.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 51,
      "train_kl": 0.025971977538728177,
      "train_reg": 0.028662986962952056,
      "val_kl": 0.03679378038779489,
      "best_val_kl": 0.0361767001321448,
      "best_epoch": 31,
      "epoch_sec": 0.12370800971984863,
      "ms_per_step": 9.516000747680664,
      "steps": 13,
      "delta_rms_val": 0.03638777881860733,
      "mem_rss_mb": 657.7,
      "mem_peak_rss_mb": 657.7,
      "mem_mps_driver_mb": 1104.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 52,
      "train_kl": 0.02622697331141772,
      "train_reg": 0.021205447072091595,
      "val_kl": 0.03666179561943647,
      "best_val_kl": 0.0361767001321448,
      "best_epoch": 31,
      "epoch_sec": 0.12328815460205078,
      "ms_per_step": 9.483704200157753,
      "steps": 13,
      "delta_rms_val": 0.037014205008745193,
      "mem_rss_mb": 657.8,
      "mem_peak_rss_mb": 657.8,
      "mem_mps_driver_mb": 1104.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 53,
      "train_kl": 0.025943402804806007,
      "train_reg": 0.02546629845346153,
      "val_kl": 0.03630167257628968,
      "best_val_kl": 0.0361767001321448,
      "best_epoch": 31,
      "epoch_sec": 0.1234900951385498,
      "ms_per_step": 9.499238087580753,
      "steps": 13,
      "delta_rms_val": 0.04496830329298973,
      "mem_rss_mb": 658.0,
      "mem_peak_rss_mb": 658.0,
      "mem_mps_driver_mb": 1104.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 54,
      "train_kl": 0.02592140120022944,
      "train_reg": 0.025174126830964892,
      "val_kl": 0.036465801983902986,
      "best_val_kl": 0.0361767001321448,
      "best_epoch": 31,
      "epoch_sec": 0.12300276756286621,
      "ms_per_step": 9.461751350989708,
      "steps": 13,
      "delta_rms_val": 0.03948044404387474,
      "mem_rss_mb": 658.1,
      "mem_peak_rss_mb": 658.1,
      "mem_mps_driver_mb": 1104.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 55,
      "train_kl": 0.025735687065590946,
      "train_reg": 0.027806551737388035,
      "val_kl": 0.03645248365000338,
      "best_val_kl": 0.0361767001321448,
      "best_epoch": 31,
      "epoch_sec": 0.12380003929138184,
      "ms_per_step": 9.52307994549091,
      "steps": 13,
      "delta_rms_val": 0.04146510362625122,
      "mem_rss_mb": 658.2,
      "mem_peak_rss_mb": 658.2,
      "mem_mps_driver_mb": 1104.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 56,
      "train_kl": 0.025938170018209725,
      "train_reg": 0.024722106599217548,
      "val_kl": 0.03646109982953124,
      "best_val_kl": 0.0361767001321448,
      "best_epoch": 31,
      "epoch_sec": 0.12573814392089844,
      "ms_per_step": 9.672164916992188,
      "steps": 13,
      "delta_rms_val": 0.045119546353816986,
      "mem_rss_mb": 658.3,
      "mem_peak_rss_mb": 658.3,
      "mem_mps_driver_mb": 1104.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 57,
      "train_kl": 0.025765979427024823,
      "train_reg": 0.026751180373278324,
      "val_kl": 0.036602152175878346,
      "best_val_kl": 0.0361767001321448,
      "best_epoch": 31,
      "epoch_sec": 0.12511587142944336,
      "ms_per_step": 9.624297802264874,
      "steps": 13,
      "delta_rms_val": 0.04295472428202629,
      "mem_rss_mb": 658.5,
      "mem_peak_rss_mb": 658.5,
      "mem_mps_driver_mb": 1104.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 58,
      "train_kl": 0.025742876539735733,
      "train_reg": 0.029279875093957436,
      "val_kl": 0.0365161089854823,
      "best_val_kl": 0.0361767001321448,
      "best_epoch": 31,
      "epoch_sec": 0.12424516677856445,
      "ms_per_step": 9.557320521428036,
      "steps": 13,
      "delta_rms_val": 0.03894185647368431,
      "mem_rss_mb": 658.6,
      "mem_peak_rss_mb": 658.6,
      "mem_mps_driver_mb": 1104.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 59,
      "train_kl": 0.025828351540888254,
      "train_reg": 0.024941425927779468,
      "val_kl": 0.03631643251002722,
      "best_val_kl": 0.0361767001321448,
      "best_epoch": 31,
      "epoch_sec": 0.12566924095153809,
      "ms_per_step": 9.666864688579853,
      "steps": 13,
      "delta_rms_val": 0.03839460015296936,
      "mem_rss_mb": 658.8,
      "mem_peak_rss_mb": 658.8,
      "mem_mps_driver_mb": 1104.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 60,
      "train_kl": 0.02574056701618069,
      "train_reg": 0.028385235986255985,
      "val_kl": 0.036602855965317926,
      "best_val_kl": 0.0361767001321448,
      "best_epoch": 31,
      "epoch_sec": 0.12658905982971191,
      "ms_per_step": 9.737619986900917,
      "steps": 13,
      "delta_rms_val": 0.0436239130795002,
      "mem_rss_mb": 658.9,
      "mem_peak_rss_mb": 658.9,
      "mem_mps_driver_mb": 1104.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 61,
      "train_kl": 0.025826560287617553,
      "train_reg": 0.026975856131763426,
      "val_kl": 0.03647468519437553,
      "best_val_kl": 0.0361767001321448,
      "best_epoch": 31,
      "epoch_sec": 0.12254810333251953,
      "ms_per_step": 9.42677717942458,
      "steps": 13,
      "delta_rms_val": 0.03780991956591606,
      "mem_rss_mb": 659.0,
      "mem_peak_rss_mb": 659.0,
      "mem_mps_driver_mb": 1104.1,
      "mem_mps_alloc_mb": 5.7
    }
  ],
  "duration_seconds": 13.729706048965454,
  "hardware": {
    "device": "mps",
    "gpu_count": 1,
    "peak_memory": "peak RSS 659 MB; peak mps_driver_allocated 1246 MB",
    "system_memory": {
      "total_gb": 16.0,
      "available_gb": 5.95,
      "used_gb": 6.6,
      "percent": 62.8
    },
    "epoch_sec_median": 0.12411212921142578,
    "epoch_sec_first": 0.34850096702575684,
    "steps_per_epoch": 13,
    "segments": 195
  },
  "model": {
    "name": "StackResidual[stack](conv, enc_in=9)",
    "params_total": 50192,
    "params_trainable": 50192,
    "arch_hparams": {
      "model_type": "conv",
      "context": 6,
      "hidden": 64,
      "layers": 3,
      "dropout": 0.0,
      "model_input": "stack",
      "in_ch": 25
    },
    "teacher": {
      "ckpt_path": "/Users/ozgun/ivmeX/Default Project/transofritto/data/teachers/H1_intra_cell_line_model.pth",
      "hparams_json": "/Users/ozgun/ivmeX/Default Project/transofritto/data/teachers/H1_intra_cell_line_model_hyperparameters.json",
      "hidden_dim": 64,
      "num_layers": 4,
      "input_dim": 9,
      "num_classes": 16,
      "n_params": 338448,
      "hp_json_values": {
        "hidden_size": 64,
        "num_layers": 4
      },
      "inferred_from_state_dict": {
        "hidden": 64,
        "layers": 4,
        "input_dim": 9,
        "num_classes": 16
      },
      "cell": "H1",
      "frozen": true
    }
  },
  "teacher": {
    "ckpt_path": "/Users/ozgun/ivmeX/Default Project/transofritto/data/teachers/H1_intra_cell_line_model.pth",
    "hparams_json": "/Users/ozgun/ivmeX/Default Project/transofritto/data/teachers/H1_intra_cell_line_model_hyperparameters.json",
    "hidden_dim": 64,
    "num_layers": 4,
    "input_dim": 9,
    "num_classes": 16,
    "n_params": 338448,
    "hp_json_values": {
      "hidden_size": 64,
      "num_layers": 4
    },
    "inferred_from_state_dict": {
      "hidden": 64,
      "layers": 4,
      "input_dim": 9,
      "num_classes": 16
    },
    "cell": "H1",
    "frozen": true
  },
  "run_id": "az_stack_conv_9f_s43",
  "arch": "stack_residual",
  "model_input": "stack",
  "n_features": 9,
  "hic_col": null,
  "seed": 43,
  "cell": "H1",
  "data_csv": "/Users/ozgun/ivmeX/Default Project/transofritto/data/H1_genomic_hic.csv",
  "csv_sha256": "5caffa8f691bb129b04ca7b7a821901e25c4fcf3ffdd1ac4fb3a332f8fdcf4ab",
  "full_chrom_rows": {
    "train": {
      "1": 4509,
      "2": 4631,
      "3": 3794,
      "4": 3716,
      "5": 3451,
      "7": 3074,
      "8": 2803,
      "10": 2615,
      "11": 2607,
      "12": 2588,
      "13": 1921,
      "14": 1715,
      "15": 1531,
      "16": 1569,
      "17": 1552,
      "18": 1478,
      "19": 1082,
      "20": 1219,
      "21": 687,
      "22": 682
    },
    "val": {
      "6": 3342
    },
    "test": {
      "9": 2204
    }
  }
}
```

## Artifacts

```json
{
  "checkpoints": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_stack_conv_9f_s43/best_model.pt"
  ],
  "figures": [],
  "reports": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_stack_conv_9f_s43/metrics.json"
  ],
  "predictions": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_stack_conv_9f_s43/test_predictions.npz",
  "log": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_stack_conv_9f_s43/train.log"
}
```

## Notes / caveats

(none)

## Conclusion

StackResidual[stack] conv (ctx 6, hidden 64, layers 3) 9f (no HiC) seed 43: best val(chr6) KL 0.03618 at epoch 31 (61/200 epochs, cap_binding=False); test(chr9) KL 0.03791, Sp 0.9309; reload_delta=0.00e+00

