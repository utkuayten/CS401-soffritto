# Run az_stack_conv_9f_s44

- **created_at:** 2026-12-27T15:30:43+03:00
- **owner:** ml-trainer
- **status:** completed
- **objective:** Teacher-stacked residual corrector (HPO best 9f config, seed 44) over the frozen H1 Soffritto teacher; val chr6 selection, test chr9 once.

## What was run

- model: `{"name": "StackResidual[stack](conv, enc_in=9)", "params_total": 50192, "params_trainable": 50192, "arch_hparams": {"model_type": "conv", "context": 6, "hidden": 64, "layers": 3, "dropout": 0.0, "model_input": "stack", "in_ch": 25}, "teacher": {"ckpt_path": "/Users/ozgun/ivmeX/Default Project/transofritto/data/teachers/H1_intra_cell_line_model.pth", "hparams_json": "/Users/ozgun/ivmeX/Default Project/transofritto/data/teachers/H1_intra_cell_line_model_hyperparameters.json", "hidden_dim": 64, "num_layers": 4, "input_dim": 9, "num_classes": 16, "n_params": 338448, "hp_json_values": {"hidden_size": 64, "num_layers": 4}, "inferred_from_state_dict": {"hidden": 64, "layers": 4, "input_dim": 9, "num_classes": 16}, "cell": "H1", "frozen": true}}`
- dataset: `{"name": "H1_genomic_hic.csv", "version_or_hash": "5caffa8f691bb129b04ca7b7a821901e25c4fcf3ffdd1ac4fb3a332f8fdcf4ab", "split": "train=[1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] val=[6] test=[9]", "rows": 52770, "n_features": 9, "hic_col": null}`
- hyperparameters: `{"run_id": "az_stack_conv_9f_s44", "cell": "H1", "data_csv": "/Users/ozgun/ivmeX/Default Project/transofritto/data/H1_genomic_hic.csv", "n_features": 9, "hic_col": null, "selected_cols": ["H3K27ac", "H3K27me3", "H3K36me3", "H3K4me1", "H3K4me3", "H3K9me3", "GC_content", "gene_density", "2-stage"], "train_chroms": [1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22], "val_chroms": [6], "test_chroms": [9], "val_only": false, "model_type": "conv", "context": 8, "hidden": 64, "layers": 3, "dropout": 0.0, "lr": 0.0024490962933945786, "weight_decay": 0.0002726318056463926, "lam": 0.02836913478687428, "grad_clip": 1.0, "seg_len": 256, "seg_batch": 16, "eval_len": 1024, "epochs": 200, "patience": 30, "min_delta": 1e-05, "model_input": "stack", "teacher_ckpt": null, "teacher_hidden": null, "teacher_layers": null, "teacher_scaling": "standard", "seed": 44, "device": "mps", "log_every": 0, "log_epochs": true, "run_dir": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_stack_conv_9f_s44", "exp_dir": "/Users/ozgun/ivmeX/Default Project/.ivmex/experiments/az_stack_conv_9f_s44", "runs_root": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo", "exp_root": "/Users/ozgun/ivmeX/Default Project/.ivmex/experiments", "write_record": true, "no_checkpoint": false, "objective": "Teacher-stacked residual corrector (HPO best 9f config, seed 44) over the frozen H1 Soffritto teacher; val chr6 selection, test chr9 once.", "notes": "", "tags": ["h1", "stack_residual", "option1", "final"], "protocol": "honest: train chroms excl. val/test; scalers fit on train chroms only; frozen teacher outputs only (no targets in forward); select/early-stop on val chr6 full-chrom KL; test chr9 built+evaluated once at the end with the best-val checkpoint"}`
- seed: 44
- code: commit 38034af564006ca2e93f88c0e8bf05f1a4c0d3cd branch hic-integration dirty=True
- command: `'/Users/ozgun/ivmeX/Default Project/transofritto/repo/transofritto/archzoo_hic/stack_train.py' --n_features 9 --hic_col HiC --model_input stack --model_type conv --context 8 --hidden 64 --layers 3 --dropout 0.0 --lr 0.0024490962933945786 --weight_decay 0.0002726318056463926 --lam 0.02836913478687428 --epochs 200 --patience 30 --min_delta 1e-5 --seg_len 256 --seg_batch 16 --eval_len 1024 --seed 44 --device mps --runs_root '/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo' --run_id az_stack_conv_9f_s44 --tags h1 stack_residual option1 final --objective 'Teacher-stacked residual corrector (HPO best 9f config, seed 44) over the frozen H1 Soffritto teacher; val chr6 selection, test chr9 once.'`
- duration: 14.395803928375244 s
- hardware: `{"device": "mps", "gpu_count": 1, "peak_memory": "peak RSS 668 MB; peak mps_driver_allocated 1246 MB", "system_memory": {"total_gb": 16.0, "available_gb": 5.95, "used_gb": 6.6, "percent": 62.8}, "epoch_sec_median": 0.12374186515808105, "epoch_sec_first": 0.33606791496276855, "steps_per_epoch": 13, "segments": 195}`

## Eval protocol

Full-chromosome protocol (matches frozen-teacher validation): frozen H1 Soffritto teacher (hidden 64/layers 4, 9 teacher cols, train-chrom z-scored) forward over the whole chromosome (zero initial hidden) -> per-bin log-probs t_logp; residual model input = concat([t_logp, X]) with local context k=6 bins per side (zero-padded chromosome ends; train segments 256 bins, eval segments 1024 bins covering each bin exactly once); final logp = log_softmax(t_logp + delta); loss = KLDiv(batchmean) + 0.02836913478687428 * mean_rows sum_c delta^2. Train chroms [1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] (scalers fit on train only); select/early-stop on val chr6 full-chrom KL; test chr9 evaluated once with the best-val checkpoint.

## Training history

| epoch | train_kl | val_kl | epoch_sec | ms_per_step | mem_mps_driver_mb | mem_rss_mb |
|---|---|---|---|---|---|---|
| 1 | 0.02795 | 0.03679 | 0.3361 | 25.85 | 1246 | 655 |
| 2 | 0.02751 | 0.03682 | 0.1139 | 8.759 | 1246 | 657.5 |
| 3 | 0.02734 | 0.03648 | 0.1145 | 8.805 | 1246 | 657.8 |
| 4 | 0.02739 | 0.03681 | 0.1344 | 10.34 | 1246 | 658.6 |
| 5 | 0.02728 | 0.03666 | 0.1234 | 9.491 | 1246 | 659.2 |
| 6 | 0.02725 | 0.03656 | 0.1228 | 9.446 | 1246 | 659.3 |
| 7 | 0.02710 | 0.03658 | 0.1232 | 9.477 | 1246 | 659.7 |
| 8 | 0.02726 | 0.03660 | 0.1237 | 9.519 | 1246 | 659.8 |
| 9 | 0.02703 | 0.03660 | 0.1237 | 9.518 | 1246 | 660 |
| 10 | 0.02701 | 0.03652 | 0.1259 | 9.682 | 1246 | 660.1 |
| 11 | 0.02697 | 0.03702 | 0.1254 | 9.648 | 1246 | 660.2 |
| 12 | 0.02698 | 0.03657 | 0.1247 | 9.594 | 1246 | 660.3 |
| 13 | 0.02700 | 0.03648 | 0.1249 | 9.609 | 1246 | 660.5 |
| 14 | 0.02682 | 0.03656 | 0.1242 | 9.553 | 1246 | 660.6 |
| 15 | 0.02678 | 0.03639 | 0.1272 | 9.785 | 1246 | 660.7 |
| 16 | 0.02683 | 0.03652 | 0.1267 | 9.743 | 1246 | 660.8 |
| 17 | 0.02697 | 0.03653 | 0.1264 | 9.722 | 1198 | 661 |
| 18 | 0.02682 | 0.03659 | 0.124 | 9.537 | 1198 | 661 |
| 19 | 0.02665 | 0.03648 | 0.1243 | 9.561 | 1198 | 661.2 |
| 20 | 0.02683 | 0.03642 | 0.1234 | 9.492 | 1198 | 661.4 |
| 21 | 0.02676 | 0.03666 | 0.1229 | 9.453 | 1178 | 661.6 |
| 22 | 0.02664 | 0.03652 | 0.1251 | 9.621 | 1178 | 661.7 |
| 23 | 0.02655 | 0.03641 | 0.1236 | 9.51 | 1178 | 661.8 |
| 24 | 0.02650 | 0.03650 | 0.1248 | 9.602 | 1178 | 662.4 |
| 25 | 0.02661 | 0.03639 | 0.124 | 9.539 | 1178 | 662.5 |
| 26 | 0.02654 | 0.03639 | 0.1224 | 9.414 | 1178 | 662.6 |
| 27 | 0.02659 | 0.03682 | 0.1219 | 9.38 | 1178 | 662.8 |
| 28 | 0.02657 | 0.03638 | 0.1225 | 9.423 | 1178 | 662.9 |
| 29 | 0.02656 | 0.03652 | 0.1242 | 9.552 | 1178 | 663 |
| 30 | 0.02647 | 0.03647 | 0.1236 | 9.511 | 1164 | 663.2 |
| 31 | 0.02635 | 0.03673 | 0.1223 | 9.411 | 1164 | 663.3 |
| 32 | 0.02636 | 0.03647 | 0.1223 | 9.409 | 1160 | 663.4 |
| 33 | 0.02634 | 0.03638 | 0.1237 | 9.518 | 1140 | 663.5 |
| 34 | 0.02639 | 0.03673 | 0.123 | 9.462 | 1104 | 663.7 |
| 35 | 0.02650 | 0.03619 | 0.1241 | 9.549 | 1104 | 663.8 |
| 36 | 0.02634 | 0.03610 | 0.1226 | 9.43 | 1104 | 664 |
| 37 | 0.02625 | 0.03638 | 0.124 | 9.539 | 1104 | 664.1 |
| 38 | 0.02618 | 0.03663 | 0.1251 | 9.622 | 1104 | 664.2 |
| 39 | 0.02625 | 0.03691 | 0.124 | 9.537 | 1104 | 664.4 |
| 40 | 0.02628 | 0.03662 | 0.123 | 9.458 | 1104 | 664.5 |
| 41 | 0.02616 | 0.03662 | 0.1236 | 9.509 | 1104 | 664.6 |
| 42 | 0.02618 | 0.03677 | 0.1231 | 9.467 | 1104 | 664.7 |
| 43 | 0.02602 | 0.03626 | 0.1241 | 9.544 | 1104 | 664.9 |
| 44 | 0.02600 | 0.03654 | 0.1256 | 9.665 | 1104 | 665.1 |
| 45 | 0.02589 | 0.03621 | 0.1259 | 9.687 | 1104 | 665.2 |
| 46 | 0.02598 | 0.03645 | 0.1285 | 9.883 | 1104 | 665.4 |
| 47 | 0.02591 | 0.03647 | 0.123 | 9.462 | 1104 | 665.5 |
| 48 | 0.02586 | 0.03629 | 0.1231 | 9.47 | 1104 | 665.6 |
| 49 | 0.02568 | 0.03642 | 0.1232 | 9.479 | 1104 | 665.8 |
| 50 | 0.02568 | 0.03647 | 0.1232 | 9.474 | 1104 | 665.9 |
| 51 | 0.02565 | 0.03613 | 0.1247 | 9.592 | 1104 | 666 |
| 52 | 0.02554 | 0.03679 | 0.1259 | 9.684 | 1104 | 666.2 |
| 53 | 0.02574 | 0.03625 | 0.1238 | 9.52 | 1104 | 666.3 |
| 54 | 0.02593 | 0.03665 | 0.1243 | 9.558 | 1104 | 666.5 |
| 55 | 0.02569 | 0.03649 | 0.1211 | 9.315 | 1104 | 666.6 |
| 56 | 0.02575 | 0.03665 | 0.1225 | 9.422 | 1104 | 666.8 |
| 57 | 0.02564 | 0.03661 | 0.1225 | 9.426 | 1104 | 666.9 |
| 58 | 0.02561 | 0.03664 | 0.1223 | 9.408 | 1104 | 667 |
| 59 | 0.02541 | 0.03656 | 0.1237 | 9.514 | 1104 | 667.2 |
| 60 | 0.02551 | 0.03665 | 0.1242 | 9.551 | 1104 | 667.3 |
| 61 | 0.02550 | 0.03684 | 0.1237 | 9.512 | 1104 | 667.5 |
| 62 | 0.02526 | 0.03650 | 0.1248 | 9.597 | 1104 | 667.6 |
| 63 | 0.02538 | 0.03684 | 0.1225 | 9.421 | 1104 | 667.7 |
| 64 | 0.02529 | 0.03676 | 0.1235 | 9.498 | 1104 | 667.9 |
| 65 | 0.02549 | 0.03673 | 0.1255 | 9.651 | 1104 | 668 |
| 66 | 0.02520 | 0.03653 | 0.1255 | 9.651 | 1104 | 668.1 |

## Metrics

```json
{
  "final": {
    "best_val_kl": 0.03609891513896054,
    "best_epoch": 36,
    "epochs_run": 66,
    "epochs_cap": 200,
    "cap_binding": false,
    "best_epoch_is_last": false,
    "val": {
      "KL": 0.03609891515690613,
      "MAE": 0.0095604302605213,
      "MSE": 0.0002268043751485827,
      "RMSE": 0.015060025735322722,
      "SpearmanR": 0.9414108177059952,
      "Wasserstein": 0.41379641103180975,
      "KSstat": 0.28719703770197486,
      "KL_batchmean_rows": 0.03609891513896054
    },
    "val_reload_check_abs_delta": 0.0,
    "val_per_chrom": {
      "6": {
        "rows": 3342,
        "metrics": {
          "KL": 0.03609891515690613,
          "MAE": 0.0095604302605213,
          "MSE": 0.0002268043751485827,
          "RMSE": 0.015060025735322722,
          "SpearmanR": 0.9414108177059952,
          "Wasserstein": 0.41379641103180975,
          "KSstat": 0.28719703770197486,
          "KL_batchmean_rows": 0.03609891513896054
        },
        "teacher_kl": 0.03686950441705372,
        "delta_rms": 0.03359600901603699
      }
    },
    "test": {
      "KL": 0.037958126902671835,
      "MAE": 0.009544828425317958,
      "MSE": 0.00024143306361240613,
      "RMSE": 0.01553811647569956,
      "SpearmanR": 0.931062575393457,
      "Wasserstein": 0.4245398291068535,
      "KSstat": 0.2793500453720508,
      "KL_batchmean_rows": 0.03795812673112527
    },
    "test_per_chrom": {
      "9": {
        "rows": 2204,
        "metrics": {
          "KL": 0.037958126902671835,
          "MAE": 0.009544828425317958,
          "MSE": 0.00024143306361240613,
          "RMSE": 0.01553811647569956,
          "SpearmanR": 0.931062575393457,
          "Wasserstein": 0.4245398291068535,
          "KSstat": 0.2793500453720508,
          "KL_batchmean_rows": 0.03795812673112527
        },
        "teacher_kl": 0.03883084619033071,
        "delta_rms": 0.03283979743719101
      }
    }
  },
  "history": [
    {
      "epoch": 1,
      "train_kl": 0.027945465963461955,
      "train_reg": 0.003914370981999326,
      "val_kl": 0.0367939450054465,
      "best_val_kl": 0.0367939450054465,
      "best_epoch": 1,
      "epoch_sec": 0.33606791496276855,
      "ms_per_step": 25.85137807405912,
      "steps": 13,
      "delta_rms_val": 0.022875074297189713,
      "mem_rss_mb": 655.0,
      "mem_peak_rss_mb": 657.3,
      "mem_mps_driver_mb": 1246.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 2,
      "train_kl": 0.027508575050531052,
      "train_reg": 0.008376530893266503,
      "val_kl": 0.03681630177518607,
      "best_val_kl": 0.0367939450054465,
      "best_epoch": 1,
      "epoch_sec": 0.11386680603027344,
      "ms_per_step": 8.758985079251802,
      "steps": 13,
      "delta_rms_val": 0.02126729115843773,
      "mem_rss_mb": 657.5,
      "mem_peak_rss_mb": 657.5,
      "mem_mps_driver_mb": 1246.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 3,
      "train_kl": 0.027340773731877474,
      "train_reg": 0.009781683941950206,
      "val_kl": 0.036483455748386504,
      "best_val_kl": 0.036483455748386504,
      "best_epoch": 3,
      "epoch_sec": 0.1144711971282959,
      "ms_per_step": 8.805476702176607,
      "steps": 13,
      "delta_rms_val": 0.027732031419873238,
      "mem_rss_mb": 657.8,
      "mem_peak_rss_mb": 657.8,
      "mem_mps_driver_mb": 1246.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 4,
      "train_kl": 0.027388640318044426,
      "train_reg": 0.009017476114952773,
      "val_kl": 0.03681392328777757,
      "best_val_kl": 0.036483455748386504,
      "best_epoch": 3,
      "epoch_sec": 0.13444995880126953,
      "ms_per_step": 10.34230452317458,
      "steps": 13,
      "delta_rms_val": 0.023378754034638405,
      "mem_rss_mb": 658.6,
      "mem_peak_rss_mb": 658.6,
      "mem_mps_driver_mb": 1246.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 5,
      "train_kl": 0.02728322396729651,
      "train_reg": 0.009316510424181515,
      "val_kl": 0.03666379251332301,
      "best_val_kl": 0.036483455748386504,
      "best_epoch": 3,
      "epoch_sec": 0.12337779998779297,
      "ms_per_step": 9.490599999060997,
      "steps": 13,
      "delta_rms_val": 0.028364118188619614,
      "mem_rss_mb": 659.2,
      "mem_peak_rss_mb": 659.2,
      "mem_mps_driver_mb": 1246.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 6,
      "train_kl": 0.027249251388271476,
      "train_reg": 0.01079406582449984,
      "val_kl": 0.036561590547385545,
      "best_val_kl": 0.036483455748386504,
      "best_epoch": 3,
      "epoch_sec": 0.12279605865478516,
      "ms_per_step": 9.445850665752705,
      "steps": 13,
      "delta_rms_val": 0.028306158259510994,
      "mem_rss_mb": 659.3,
      "mem_peak_rss_mb": 659.3,
      "mem_mps_driver_mb": 1246.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 7,
      "train_kl": 0.027101951964016845,
      "train_reg": 0.012619777994841595,
      "val_kl": 0.036576117691505,
      "best_val_kl": 0.036483455748386504,
      "best_epoch": 3,
      "epoch_sec": 0.12319779396057129,
      "ms_per_step": 9.476753381582407,
      "steps": 13,
      "delta_rms_val": 0.025462621822953224,
      "mem_rss_mb": 659.7,
      "mem_peak_rss_mb": 659.7,
      "mem_mps_driver_mb": 1246.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 8,
      "train_kl": 0.027260327916172687,
      "train_reg": 0.009476287594883033,
      "val_kl": 0.036595599931301064,
      "best_val_kl": 0.036483455748386504,
      "best_epoch": 3,
      "epoch_sec": 0.12374186515808105,
      "ms_per_step": 9.518605012160082,
      "steps": 13,
      "delta_rms_val": 0.025860384106636047,
      "mem_rss_mb": 659.8,
      "mem_peak_rss_mb": 659.8,
      "mem_mps_driver_mb": 1246.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 9,
      "train_kl": 0.027033205296356416,
      "train_reg": 0.013582239811435371,
      "val_kl": 0.03659572477601488,
      "best_val_kl": 0.036483455748386504,
      "best_epoch": 3,
      "epoch_sec": 0.1237339973449707,
      "ms_per_step": 9.517999795766977,
      "steps": 13,
      "delta_rms_val": 0.026072101667523384,
      "mem_rss_mb": 660.0,
      "mem_peak_rss_mb": 660.0,
      "mem_mps_driver_mb": 1246.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 10,
      "train_kl": 0.027012026611278214,
      "train_reg": 0.013019822391664965,
      "val_kl": 0.03652434899278507,
      "best_val_kl": 0.036483455748386504,
      "best_epoch": 3,
      "epoch_sec": 0.12586188316345215,
      "ms_per_step": 9.68168332026555,
      "steps": 13,
      "delta_rms_val": 0.02773183025419712,
      "mem_rss_mb": 660.1,
      "mem_peak_rss_mb": 660.1,
      "mem_mps_driver_mb": 1246.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 11,
      "train_kl": 0.02697314704546218,
      "train_reg": 0.014394044785399993,
      "val_kl": 0.03702428122319939,
      "best_val_kl": 0.036483455748386504,
      "best_epoch": 3,
      "epoch_sec": 0.12542104721069336,
      "ms_per_step": 9.647772862361027,
      "steps": 13,
      "delta_rms_val": 0.02781694009900093,
      "mem_rss_mb": 660.2,
      "mem_peak_rss_mb": 660.2,
      "mem_mps_driver_mb": 1246.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 12,
      "train_kl": 0.026984487435129344,
      "train_reg": 0.012034736672559427,
      "val_kl": 0.03657492851267893,
      "best_val_kl": 0.036483455748386504,
      "best_epoch": 3,
      "epoch_sec": 0.12471604347229004,
      "ms_per_step": 9.593541805560772,
      "steps": 13,
      "delta_rms_val": 0.030456867069005966,
      "mem_rss_mb": 660.3,
      "mem_peak_rss_mb": 660.3,
      "mem_mps_driver_mb": 1246.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 13,
      "train_kl": 0.0270021506229407,
      "train_reg": 0.012176172748707708,
      "val_kl": 0.03648381538304748,
      "best_val_kl": 0.036483455748386504,
      "best_epoch": 3,
      "epoch_sec": 0.12491917610168457,
      "ms_per_step": 9.609167392437275,
      "steps": 13,
      "delta_rms_val": 0.03339027240872383,
      "mem_rss_mb": 660.5,
      "mem_peak_rss_mb": 660.5,
      "mem_mps_driver_mb": 1246.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 14,
      "train_kl": 0.0268234487964314,
      "train_reg": 0.01579975229772002,
      "val_kl": 0.036558134529968554,
      "best_val_kl": 0.036483455748386504,
      "best_epoch": 3,
      "epoch_sec": 0.12418889999389648,
      "ms_per_step": 9.552992307222807,
      "steps": 13,
      "delta_rms_val": 0.029674775898456573,
      "mem_rss_mb": 660.6,
      "mem_peak_rss_mb": 660.6,
      "mem_mps_driver_mb": 1246.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 15,
      "train_kl": 0.026779536915581416,
      "train_reg": 0.015329667904389624,
      "val_kl": 0.03638550676423092,
      "best_val_kl": 0.03638550676423092,
      "best_epoch": 15,
      "epoch_sec": 0.12719988822937012,
      "ms_per_step": 9.784606786874624,
      "steps": 13,
      "delta_rms_val": 0.029430679976940155,
      "mem_rss_mb": 660.7,
      "mem_peak_rss_mb": 660.7,
      "mem_mps_driver_mb": 1246.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 16,
      "train_kl": 0.026826689059399767,
      "train_reg": 0.016849328975708955,
      "val_kl": 0.036522838982605124,
      "best_val_kl": 0.03638550676423092,
      "best_epoch": 15,
      "epoch_sec": 0.1266639232635498,
      "ms_per_step": 9.743378712580753,
      "steps": 13,
      "delta_rms_val": 0.026332911103963852,
      "mem_rss_mb": 660.8,
      "mem_peak_rss_mb": 660.8,
      "mem_mps_driver_mb": 1246.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 17,
      "train_kl": 0.0269685447689426,
      "train_reg": 0.012743015696030181,
      "val_kl": 0.03652620082022372,
      "best_val_kl": 0.03638550676423092,
      "best_epoch": 15,
      "epoch_sec": 0.12639117240905762,
      "ms_per_step": 9.722397877619816,
      "steps": 13,
      "delta_rms_val": 0.02865654230117798,
      "mem_rss_mb": 661.0,
      "mem_peak_rss_mb": 661.0,
      "mem_mps_driver_mb": 1198.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 18,
      "train_kl": 0.026822942685444422,
      "train_reg": 0.01529061942779073,
      "val_kl": 0.03658917852418275,
      "best_val_kl": 0.03638550676423092,
      "best_epoch": 15,
      "epoch_sec": 0.12398314476013184,
      "ms_per_step": 9.537164981548603,
      "steps": 13,
      "delta_rms_val": 0.029357368126511574,
      "mem_rss_mb": 661.0,
      "mem_peak_rss_mb": 661.0,
      "mem_mps_driver_mb": 1198.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 19,
      "train_kl": 0.026653462266143995,
      "train_reg": 0.01760939429319657,
      "val_kl": 0.03647670311355287,
      "best_val_kl": 0.03638550676423092,
      "best_epoch": 15,
      "epoch_sec": 0.12429118156433105,
      "ms_per_step": 9.560860120333158,
      "steps": 13,
      "delta_rms_val": 0.026661356911063194,
      "mem_rss_mb": 661.2,
      "mem_peak_rss_mb": 661.2,
      "mem_mps_driver_mb": 1198.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 20,
      "train_kl": 0.026825100337353167,
      "train_reg": 0.014499687361094723,
      "val_kl": 0.03641816753527561,
      "best_val_kl": 0.03638550676423092,
      "best_epoch": 15,
      "epoch_sec": 0.12339305877685547,
      "ms_per_step": 9.491773752065805,
      "steps": 13,
      "delta_rms_val": 0.030098237097263336,
      "mem_rss_mb": 661.4,
      "mem_peak_rss_mb": 661.4,
      "mem_mps_driver_mb": 1198.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 21,
      "train_kl": 0.0267554595537153,
      "train_reg": 0.015945416013694425,
      "val_kl": 0.03666220062501989,
      "best_val_kl": 0.03638550676423092,
      "best_epoch": 15,
      "epoch_sec": 0.12288403511047363,
      "ms_per_step": 9.452618085421049,
      "steps": 13,
      "delta_rms_val": 0.03063947893679142,
      "mem_rss_mb": 661.6,
      "mem_peak_rss_mb": 661.6,
      "mem_mps_driver_mb": 1178.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 22,
      "train_kl": 0.026644957194575894,
      "train_reg": 0.01687269664804025,
      "val_kl": 0.0365200094095047,
      "best_val_kl": 0.03638550676423092,
      "best_epoch": 15,
      "epoch_sec": 0.12506794929504395,
      "ms_per_step": 9.62061148423415,
      "steps": 13,
      "delta_rms_val": 0.028908902779221535,
      "mem_rss_mb": 661.7,
      "mem_peak_rss_mb": 661.7,
      "mem_mps_driver_mb": 1178.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 23,
      "train_kl": 0.026551273781108883,
      "train_reg": 0.01745841464825453,
      "val_kl": 0.0364079559037305,
      "best_val_kl": 0.03638550676423092,
      "best_epoch": 15,
      "epoch_sec": 0.12363409996032715,
      "ms_per_step": 9.510315381563627,
      "steps": 13,
      "delta_rms_val": 0.03303735330700874,
      "mem_rss_mb": 661.8,
      "mem_peak_rss_mb": 661.8,
      "mem_mps_driver_mb": 1178.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 24,
      "train_kl": 0.02649861873464677,
      "train_reg": 0.018504690187291388,
      "val_kl": 0.03650138582842695,
      "best_val_kl": 0.03638550676423092,
      "best_epoch": 15,
      "epoch_sec": 0.12482404708862305,
      "ms_per_step": 9.601849776047926,
      "steps": 13,
      "delta_rms_val": 0.031581319868564606,
      "mem_rss_mb": 662.4,
      "mem_peak_rss_mb": 662.4,
      "mem_mps_driver_mb": 1178.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 25,
      "train_kl": 0.02660886502926328,
      "train_reg": 0.016868336957050437,
      "val_kl": 0.03639250153347162,
      "best_val_kl": 0.03638550676423092,
      "best_epoch": 15,
      "epoch_sec": 0.12401008605957031,
      "ms_per_step": 9.539237389197716,
      "steps": 13,
      "delta_rms_val": 0.03686947003006935,
      "mem_rss_mb": 662.5,
      "mem_peak_rss_mb": 662.5,
      "mem_mps_driver_mb": 1178.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 26,
      "train_kl": 0.02653815956161817,
      "train_reg": 0.019912349841972855,
      "val_kl": 0.03638673089527089,
      "best_val_kl": 0.03638550676423092,
      "best_epoch": 15,
      "epoch_sec": 0.12238478660583496,
      "ms_per_step": 9.414214354294996,
      "steps": 13,
      "delta_rms_val": 0.029271133244037628,
      "mem_rss_mb": 662.6,
      "mem_peak_rss_mb": 662.6,
      "mem_mps_driver_mb": 1178.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 27,
      "train_kl": 0.02659106761062186,
      "train_reg": 0.01834599848167869,
      "val_kl": 0.036819963876904706,
      "best_val_kl": 0.03638550676423092,
      "best_epoch": 15,
      "epoch_sec": 0.12193489074707031,
      "ms_per_step": 9.37960698054387,
      "steps": 13,
      "delta_rms_val": 0.03291235491633415,
      "mem_rss_mb": 662.8,
      "mem_peak_rss_mb": 662.8,
      "mem_mps_driver_mb": 1178.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 28,
      "train_kl": 0.02656678305938051,
      "train_reg": 0.01997875145463503,
      "val_kl": 0.03638385765177277,
      "best_val_kl": 0.03638550676423092,
      "best_epoch": 15,
      "epoch_sec": 0.12250280380249023,
      "ms_per_step": 9.423292600191557,
      "steps": 13,
      "delta_rms_val": 0.03342751786112785,
      "mem_rss_mb": 662.9,
      "mem_peak_rss_mb": 662.9,
      "mem_mps_driver_mb": 1178.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 29,
      "train_kl": 0.026559980017209262,
      "train_reg": 0.017343521869745956,
      "val_kl": 0.0365184418170964,
      "best_val_kl": 0.03638550676423092,
      "best_epoch": 15,
      "epoch_sec": 0.12417793273925781,
      "ms_per_step": 9.5521486722506,
      "steps": 13,
      "delta_rms_val": 0.03314318135380745,
      "mem_rss_mb": 663.0,
      "mem_peak_rss_mb": 663.0,
      "mem_mps_driver_mb": 1178.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 30,
      "train_kl": 0.026471718123891676,
      "train_reg": 0.0176397079134921,
      "val_kl": 0.03647111756793908,
      "best_val_kl": 0.03638550676423092,
      "best_epoch": 15,
      "epoch_sec": 0.12364625930786133,
      "ms_per_step": 9.511250715989332,
      "steps": 13,
      "delta_rms_val": 0.03474396467208862,
      "mem_rss_mb": 663.2,
      "mem_peak_rss_mb": 663.2,
      "mem_mps_driver_mb": 1164.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 31,
      "train_kl": 0.02634763330595567,
      "train_reg": 0.020426743232304152,
      "val_kl": 0.03672669861427732,
      "best_val_kl": 0.03638550676423092,
      "best_epoch": 15,
      "epoch_sec": 0.1223440170288086,
      "ms_per_step": 9.411078232985277,
      "steps": 13,
      "delta_rms_val": 0.04096997156739235,
      "mem_rss_mb": 663.3,
      "mem_peak_rss_mb": 663.3,
      "mem_mps_driver_mb": 1164.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 32,
      "train_kl": 0.02636091026657217,
      "train_reg": 0.020973036211990887,
      "val_kl": 0.03646520138916853,
      "best_val_kl": 0.03638550676423092,
      "best_epoch": 15,
      "epoch_sec": 0.12231183052062988,
      "ms_per_step": 9.40860234774076,
      "steps": 13,
      "delta_rms_val": 0.034035589545965195,
      "mem_rss_mb": 663.4,
      "mem_peak_rss_mb": 663.4,
      "mem_mps_driver_mb": 1160.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 33,
      "train_kl": 0.02633590922830871,
      "train_reg": 0.02169482799017508,
      "val_kl": 0.03638101454527188,
      "best_val_kl": 0.03638550676423092,
      "best_epoch": 15,
      "epoch_sec": 0.12373709678649902,
      "ms_per_step": 9.518238214346079,
      "steps": 13,
      "delta_rms_val": 0.03205671161413193,
      "mem_rss_mb": 663.5,
      "mem_peak_rss_mb": 663.5,
      "mem_mps_driver_mb": 1140.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 34,
      "train_kl": 0.026393757489466176,
      "train_reg": 0.019594007374702377,
      "val_kl": 0.03672679950095495,
      "best_val_kl": 0.03638550676423092,
      "best_epoch": 15,
      "epoch_sec": 0.12300682067871094,
      "ms_per_step": 9.46206312913161,
      "steps": 13,
      "delta_rms_val": 0.03877270594239235,
      "mem_rss_mb": 663.7,
      "mem_peak_rss_mb": 663.7,
      "mem_mps_driver_mb": 1104.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 35,
      "train_kl": 0.026501772635432245,
      "train_reg": 0.01894292803604677,
      "val_kl": 0.036187012829766746,
      "best_val_kl": 0.036187012829766746,
      "best_epoch": 35,
      "epoch_sec": 0.12413811683654785,
      "ms_per_step": 9.549085910503681,
      "steps": 13,
      "delta_rms_val": 0.034390248358249664,
      "mem_rss_mb": 663.8,
      "mem_peak_rss_mb": 663.8,
      "mem_mps_driver_mb": 1104.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 36,
      "train_kl": 0.02634044102147441,
      "train_reg": 0.02188699374657914,
      "val_kl": 0.03609891513896054,
      "best_val_kl": 0.03609891513896054,
      "best_epoch": 36,
      "epoch_sec": 0.12258720397949219,
      "ms_per_step": 9.4297849214994,
      "steps": 13,
      "delta_rms_val": 0.03359600901603699,
      "mem_rss_mb": 664.0,
      "mem_peak_rss_mb": 664.0,
      "mem_mps_driver_mb": 1104.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 37,
      "train_kl": 0.026249841676639053,
      "train_reg": 0.022370147261370682,
      "val_kl": 0.036377418024273044,
      "best_val_kl": 0.03609891513896054,
      "best_epoch": 36,
      "epoch_sec": 0.12401080131530762,
      "ms_per_step": 9.539292408869816,
      "steps": 13,
      "delta_rms_val": 0.03370777145028114,
      "mem_rss_mb": 664.1,
      "mem_peak_rss_mb": 664.1,
      "mem_mps_driver_mb": 1104.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 38,
      "train_kl": 0.026179333976715267,
      "train_reg": 0.02241672636957168,
      "val_kl": 0.03662614280892517,
      "best_val_kl": 0.03609891513896054,
      "best_epoch": 36,
      "epoch_sec": 0.1250920295715332,
      "ms_per_step": 9.622463813194862,
      "steps": 13,
      "delta_rms_val": 0.03465358167886734,
      "mem_rss_mb": 664.2,
      "mem_peak_rss_mb": 664.2,
      "mem_mps_driver_mb": 1104.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 39,
      "train_kl": 0.026249103513963593,
      "train_reg": 0.02167445592479359,
      "val_kl": 0.0369119777103026,
      "best_val_kl": 0.03609891513896054,
      "best_epoch": 36,
      "epoch_sec": 0.12398099899291992,
      "ms_per_step": 9.536999922532301,
      "steps": 13,
      "delta_rms_val": 0.03518879413604736,
      "mem_rss_mb": 664.4,
      "mem_peak_rss_mb": 664.4,
      "mem_mps_driver_mb": 1104.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 40,
      "train_kl": 0.026284842949765134,
      "train_reg": 0.022028495064492767,
      "val_kl": 0.036620962835025805,
      "best_val_kl": 0.03609891513896054,
      "best_epoch": 36,
      "epoch_sec": 0.12295389175415039,
      "ms_per_step": 9.457991673396183,
      "steps": 13,
      "delta_rms_val": 0.03720339387655258,
      "mem_rss_mb": 664.5,
      "mem_peak_rss_mb": 664.5,
      "mem_mps_driver_mb": 1104.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 41,
      "train_kl": 0.02615930281570659,
      "train_reg": 0.0224883214127403,
      "val_kl": 0.036619249352674514,
      "best_val_kl": 0.03609891513896054,
      "best_epoch": 36,
      "epoch_sec": 0.12362194061279297,
      "ms_per_step": 9.50938004713792,
      "steps": 13,
      "delta_rms_val": 0.03914693370461464,
      "mem_rss_mb": 664.6,
      "mem_peak_rss_mb": 664.6,
      "mem_mps_driver_mb": 1104.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 42,
      "train_kl": 0.026183187079322594,
      "train_reg": 0.021171353180392948,
      "val_kl": 0.0367677176155638,
      "best_val_kl": 0.03609891513896054,
      "best_epoch": 36,
      "epoch_sec": 0.12307620048522949,
      "ms_per_step": 9.467400037325346,
      "steps": 13,
      "delta_rms_val": 0.040109362453222275,
      "mem_rss_mb": 664.7,
      "mem_peak_rss_mb": 664.7,
      "mem_mps_driver_mb": 1104.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 43,
      "train_kl": 0.026017107389254838,
      "train_reg": 0.02472282689846181,
      "val_kl": 0.0362562103615569,
      "best_val_kl": 0.03609891513896054,
      "best_epoch": 36,
      "epoch_sec": 0.12407612800598145,
      "ms_per_step": 9.54431753892165,
      "steps": 13,
      "delta_rms_val": 0.03756187856197357,
      "mem_rss_mb": 664.9,
      "mem_peak_rss_mb": 664.9,
      "mem_mps_driver_mb": 1104.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 44,
      "train_kl": 0.02599929326167196,
      "train_reg": 0.02368701450487587,
      "val_kl": 0.036540285382518335,
      "best_val_kl": 0.03609891513896054,
      "best_epoch": 36,
      "epoch_sec": 0.1256418228149414,
      "ms_per_step": 9.66475560114934,
      "steps": 13,
      "delta_rms_val": 0.03770202398300171,
      "mem_rss_mb": 665.1,
      "mem_peak_rss_mb": 665.1,
      "mem_mps_driver_mb": 1104.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 45,
      "train_kl": 0.025891914744578224,
      "train_reg": 0.026137399027570854,
      "val_kl": 0.0362064177239963,
      "best_val_kl": 0.03609891513896054,
      "best_epoch": 36,
      "epoch_sec": 0.12593388557434082,
      "ms_per_step": 9.687221967256987,
      "steps": 13,
      "delta_rms_val": 0.03902774304151535,
      "mem_rss_mb": 665.2,
      "mem_peak_rss_mb": 665.2,
      "mem_mps_driver_mb": 1104.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 46,
      "train_kl": 0.025982728097180774,
      "train_reg": 0.02330372692649834,
      "val_kl": 0.0364472499232838,
      "best_val_kl": 0.03609891513896054,
      "best_epoch": 36,
      "epoch_sec": 0.12848472595214844,
      "ms_per_step": 9.883440457857573,
      "steps": 13,
      "delta_rms_val": 0.04156208410859108,
      "mem_rss_mb": 665.4,
      "mem_peak_rss_mb": 665.4,
      "mem_mps_driver_mb": 1104.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 47,
      "train_kl": 0.025914528841460758,
      "train_reg": 0.025203116310258036,
      "val_kl": 0.03647442665755648,
      "best_val_kl": 0.03609891513896054,
      "best_epoch": 36,
      "epoch_sec": 0.12300777435302734,
      "ms_per_step": 9.46213648869441,
      "steps": 13,
      "delta_rms_val": 0.03915759176015854,
      "mem_rss_mb": 665.5,
      "mem_peak_rss_mb": 665.5,
      "mem_mps_driver_mb": 1104.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 48,
      "train_kl": 0.025856836397093855,
      "train_reg": 0.02522185628583859,
      "val_kl": 0.036293161562396224,
      "best_val_kl": 0.03609891513896054,
      "best_epoch": 36,
      "epoch_sec": 0.12310504913330078,
      "ms_per_step": 9.46961916410006,
      "steps": 13,
      "delta_rms_val": 0.03967972472310066,
      "mem_rss_mb": 665.6,
      "mem_peak_rss_mb": 665.6,
      "mem_mps_driver_mb": 1104.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 49,
      "train_kl": 0.025684621380858204,
      "train_reg": 0.027811374796364176,
      "val_kl": 0.036420856918957474,
      "best_val_kl": 0.03609891513896054,
      "best_epoch": 36,
      "epoch_sec": 0.12322521209716797,
      "ms_per_step": 9.47886246901292,
      "steps": 13,
      "delta_rms_val": 0.043447040021419525,
      "mem_rss_mb": 665.8,
      "mem_peak_rss_mb": 665.8,
      "mem_mps_driver_mb": 1104.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 50,
      "train_kl": 0.025678530136910894,
      "train_reg": 0.02893051923757983,
      "val_kl": 0.03646962130884365,
      "best_val_kl": 0.03609891513896054,
      "best_epoch": 36,
      "epoch_sec": 0.12316489219665527,
      "ms_per_step": 9.47422247666579,
      "steps": 13,
      "delta_rms_val": 0.041284218430519104,
      "mem_rss_mb": 665.9,
      "mem_peak_rss_mb": 665.9,
      "mem_mps_driver_mb": 1104.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 51,
      "train_kl": 0.025653657144694125,
      "train_reg": 0.02713250714833368,
      "val_kl": 0.036128764158575084,
      "best_val_kl": 0.03609891513896054,
      "best_epoch": 36,
      "epoch_sec": 0.12469100952148438,
      "ms_per_step": 9.59161611703726,
      "steps": 13,
      "delta_rms_val": 0.04688742011785507,
      "mem_rss_mb": 666.0,
      "mem_peak_rss_mb": 666.0,
      "mem_mps_driver_mb": 1104.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 52,
      "train_kl": 0.02554370576323944,
      "train_reg": 0.030750435921250725,
      "val_kl": 0.036787737549754534,
      "best_val_kl": 0.03609891513896054,
      "best_epoch": 36,
      "epoch_sec": 0.1258869171142578,
      "ms_per_step": 9.683609008789062,
      "steps": 13,
      "delta_rms_val": 0.03994409739971161,
      "mem_rss_mb": 666.2,
      "mem_peak_rss_mb": 666.2,
      "mem_mps_driver_mb": 1104.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 53,
      "train_kl": 0.02573989235355695,
      "train_reg": 0.0274804038335712,
      "val_kl": 0.03625364991174255,
      "best_val_kl": 0.03609891513896054,
      "best_epoch": 36,
      "epoch_sec": 0.12375807762145996,
      "ms_per_step": 9.51985212472769,
      "steps": 13,
      "delta_rms_val": 0.04281230643391609,
      "mem_rss_mb": 666.3,
      "mem_peak_rss_mb": 666.3,
      "mem_mps_driver_mb": 1104.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 54,
      "train_kl": 0.025926472236383873,
      "train_reg": 0.02293560272347742,
      "val_kl": 0.03664619929647782,
      "best_val_kl": 0.03609891513896054,
      "best_epoch": 36,
      "epoch_sec": 0.12425112724304199,
      "ms_per_step": 9.557779018695538,
      "steps": 13,
      "delta_rms_val": 0.046980809420347214,
      "mem_rss_mb": 666.5,
      "mem_peak_rss_mb": 666.5,
      "mem_mps_driver_mb": 1104.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 55,
      "train_kl": 0.025693532247444976,
      "train_reg": 0.028859207759297817,
      "val_kl": 0.03649184052057812,
      "best_val_kl": 0.03609891513896054,
      "best_epoch": 36,
      "epoch_sec": 0.12108898162841797,
      "ms_per_step": 9.314537048339844,
      "steps": 13,
      "delta_rms_val": 0.04056130349636078,
      "mem_rss_mb": 666.6,
      "mem_peak_rss_mb": 666.6,
      "mem_mps_driver_mb": 1104.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 56,
      "train_kl": 0.025747749951030532,
      "train_reg": 0.026905042434116917,
      "val_kl": 0.03664541651160048,
      "best_val_kl": 0.03609891513896054,
      "best_epoch": 36,
      "epoch_sec": 0.12248015403747559,
      "ms_per_step": 9.421550310575045,
      "steps": 13,
      "delta_rms_val": 0.043610867112874985,
      "mem_rss_mb": 666.8,
      "mem_peak_rss_mb": 666.8,
      "mem_mps_driver_mb": 1104.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 57,
      "train_kl": 0.02564492171061341,
      "train_reg": 0.029163800733103686,
      "val_kl": 0.03660808063344351,
      "best_val_kl": 0.03609891513896054,
      "best_epoch": 36,
      "epoch_sec": 0.12253713607788086,
      "ms_per_step": 9.425933544452374,
      "steps": 13,
      "delta_rms_val": 0.04263222962617874,
      "mem_rss_mb": 666.9,
      "mem_peak_rss_mb": 666.9,
      "mem_mps_driver_mb": 1104.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 58,
      "train_kl": 0.02561059520100566,
      "train_reg": 0.02807981496322291,
      "val_kl": 0.036642435798120834,
      "best_val_kl": 0.03609891513896054,
      "best_epoch": 36,
      "epoch_sec": 0.12230491638183594,
      "ms_per_step": 9.408070490910458,
      "steps": 13,
      "delta_rms_val": 0.04531744122505188,
      "mem_rss_mb": 667.0,
      "mem_peak_rss_mb": 667.0,
      "mem_mps_driver_mb": 1104.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 59,
      "train_kl": 0.02540856128727016,
      "train_reg": 0.03266229000356374,
      "val_kl": 0.036555233906590594,
      "best_val_kl": 0.03609891513896054,
      "best_epoch": 36,
      "epoch_sec": 0.12367582321166992,
      "ms_per_step": 9.513524862436148,
      "steps": 13,
      "delta_rms_val": 0.04789334535598755,
      "mem_rss_mb": 667.2,
      "mem_peak_rss_mb": 667.2,
      "mem_mps_driver_mb": 1104.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 60,
      "train_kl": 0.025513586629421596,
      "train_reg": 0.030371464925346252,
      "val_kl": 0.03664636072039541,
      "best_val_kl": 0.03609891513896054,
      "best_epoch": 36,
      "epoch_sec": 0.12416911125183105,
      "ms_per_step": 9.551470096294697,
      "steps": 13,
      "delta_rms_val": 0.04722791910171509,
      "mem_rss_mb": 667.3,
      "mem_peak_rss_mb": 667.3,
      "mem_mps_driver_mb": 1104.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 61,
      "train_kl": 0.025496816432640568,
      "train_reg": 0.028511015340055075,
      "val_kl": 0.036839609329604124,
      "best_val_kl": 0.03609891513896054,
      "best_epoch": 36,
      "epoch_sec": 0.12365984916687012,
      "ms_per_step": 9.51229608975924,
      "steps": 13,
      "delta_rms_val": 0.045136742293834686,
      "mem_rss_mb": 667.5,
      "mem_peak_rss_mb": 667.5,
      "mem_mps_driver_mb": 1104.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 62,
      "train_kl": 0.02525584162412489,
      "train_reg": 0.03313758243402293,
      "val_kl": 0.03650143445541509,
      "best_val_kl": 0.03609891513896054,
      "best_epoch": 36,
      "epoch_sec": 0.1247549057006836,
      "ms_per_step": 9.596531207744892,
      "steps": 13,
      "delta_rms_val": 0.04761677607893944,
      "mem_rss_mb": 667.6,
      "mem_peak_rss_mb": 667.6,
      "mem_mps_driver_mb": 1104.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 63,
      "train_kl": 0.025380792803663205,
      "train_reg": 0.030410600594851844,
      "val_kl": 0.03683550722426051,
      "best_val_kl": 0.03609891513896054,
      "best_epoch": 36,
      "epoch_sec": 0.12246990203857422,
      "ms_per_step": 9.42076169527494,
      "steps": 13,
      "delta_rms_val": 0.04701041430234909,
      "mem_rss_mb": 667.7,
      "mem_peak_rss_mb": 667.7,
      "mem_mps_driver_mb": 1104.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 64,
      "train_kl": 0.025289439094918206,
      "train_reg": 0.03512676056843158,
      "val_kl": 0.0367623116490621,
      "best_val_kl": 0.03609891513896054,
      "best_epoch": 36,
      "epoch_sec": 0.12346911430358887,
      "ms_per_step": 9.497624177199144,
      "steps": 13,
      "delta_rms_val": 0.04705418273806572,
      "mem_rss_mb": 667.9,
      "mem_peak_rss_mb": 667.9,
      "mem_mps_driver_mb": 1104.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 65,
      "train_kl": 0.025488446233084123,
      "train_reg": 0.029056259012102195,
      "val_kl": 0.03672857977177305,
      "best_val_kl": 0.03609891513896054,
      "best_epoch": 36,
      "epoch_sec": 0.12546420097351074,
      "ms_per_step": 9.65109238257775,
      "steps": 13,
      "delta_rms_val": 0.050760623067617416,
      "mem_rss_mb": 668.0,
      "mem_peak_rss_mb": 668.0,
      "mem_mps_driver_mb": 1104.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 66,
      "train_kl": 0.025195989764402644,
      "train_reg": 0.036171001170995545,
      "val_kl": 0.03652833641105958,
      "best_val_kl": 0.03609891513896054,
      "best_epoch": 36,
      "epoch_sec": 0.1254582405090332,
      "ms_per_step": 9.650633885310246,
      "steps": 13,
      "delta_rms_val": 0.046600863337516785,
      "mem_rss_mb": 668.1,
      "mem_peak_rss_mb": 668.1,
      "mem_mps_driver_mb": 1104.1,
      "mem_mps_alloc_mb": 5.7
    }
  ],
  "duration_seconds": 14.395803928375244,
  "hardware": {
    "device": "mps",
    "gpu_count": 1,
    "peak_memory": "peak RSS 668 MB; peak mps_driver_allocated 1246 MB",
    "system_memory": {
      "total_gb": 16.0,
      "available_gb": 5.95,
      "used_gb": 6.6,
      "percent": 62.8
    },
    "epoch_sec_median": 0.12374186515808105,
    "epoch_sec_first": 0.33606791496276855,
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
  "run_id": "az_stack_conv_9f_s44",
  "arch": "stack_residual",
  "model_input": "stack",
  "n_features": 9,
  "hic_col": null,
  "seed": 44,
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
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_stack_conv_9f_s44/best_model.pt"
  ],
  "figures": [],
  "reports": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_stack_conv_9f_s44/metrics.json"
  ],
  "predictions": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_stack_conv_9f_s44/test_predictions.npz",
  "log": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_stack_conv_9f_s44/train.log"
}
```

## Notes / caveats

(none)

## Conclusion

StackResidual[stack] conv (ctx 6, hidden 64, layers 3) 9f (no HiC) seed 44: best val(chr6) KL 0.03610 at epoch 36 (66/200 epochs, cap_binding=False); test(chr9) KL 0.03796, Sp 0.9311; reload_delta=0.00e+00

