# Run az_stack_conv_9f_s42

- **created_at:** 2026-12-27T15:30:05+03:00
- **owner:** ml-trainer
- **status:** completed
- **objective:** Teacher-stacked residual corrector (HPO best 9f config, seed 42) over the frozen H1 Soffritto teacher; val chr6 selection, test chr9 once.

## What was run

- model: `{"name": "StackResidual[stack](conv, enc_in=9)", "params_total": 50192, "params_trainable": 50192, "arch_hparams": {"model_type": "conv", "context": 6, "hidden": 64, "layers": 3, "dropout": 0.0, "model_input": "stack", "in_ch": 25}, "teacher": {"ckpt_path": "/Users/ozgun/ivmeX/Default Project/transofritto/data/teachers/H1_intra_cell_line_model.pth", "hparams_json": "/Users/ozgun/ivmeX/Default Project/transofritto/data/teachers/H1_intra_cell_line_model_hyperparameters.json", "hidden_dim": 64, "num_layers": 4, "input_dim": 9, "num_classes": 16, "n_params": 338448, "hp_json_values": {"hidden_size": 64, "num_layers": 4}, "inferred_from_state_dict": {"hidden": 64, "layers": 4, "input_dim": 9, "num_classes": 16}, "cell": "H1", "frozen": true}}`
- dataset: `{"name": "H1_genomic_hic.csv", "version_or_hash": "5caffa8f691bb129b04ca7b7a821901e25c4fcf3ffdd1ac4fb3a332f8fdcf4ab", "split": "train=[1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] val=[6] test=[9]", "rows": 52770, "n_features": 9, "hic_col": null}`
- hyperparameters: `{"run_id": "az_stack_conv_9f_s42", "cell": "H1", "data_csv": "/Users/ozgun/ivmeX/Default Project/transofritto/data/H1_genomic_hic.csv", "n_features": 9, "hic_col": null, "selected_cols": ["H3K27ac", "H3K27me3", "H3K36me3", "H3K4me1", "H3K4me3", "H3K9me3", "GC_content", "gene_density", "2-stage"], "train_chroms": [1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22], "val_chroms": [6], "test_chroms": [9], "val_only": false, "model_type": "conv", "context": 8, "hidden": 64, "layers": 3, "dropout": 0.0, "lr": 0.0024490962933945786, "weight_decay": 0.0002726318056463926, "lam": 0.02836913478687428, "grad_clip": 1.0, "seg_len": 256, "seg_batch": 16, "eval_len": 1024, "epochs": 200, "patience": 30, "min_delta": 1e-05, "model_input": "stack", "teacher_ckpt": null, "teacher_hidden": null, "teacher_layers": null, "teacher_scaling": "standard", "seed": 42, "device": "mps", "log_every": 0, "log_epochs": true, "run_dir": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_stack_conv_9f_s42", "exp_dir": "/Users/ozgun/ivmeX/Default Project/.ivmex/experiments/az_stack_conv_9f_s42", "runs_root": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo", "exp_root": "/Users/ozgun/ivmeX/Default Project/.ivmex/experiments", "write_record": true, "no_checkpoint": false, "objective": "Teacher-stacked residual corrector (HPO best 9f config, seed 42) over the frozen H1 Soffritto teacher; val chr6 selection, test chr9 once.", "notes": "", "tags": ["h1", "stack_residual", "option1", "final"], "protocol": "honest: train chroms excl. val/test; scalers fit on train chroms only; frozen teacher outputs only (no targets in forward); select/early-stop on val chr6 full-chrom KL; test chr9 built+evaluated once at the end with the best-val checkpoint"}`
- seed: 42
- code: commit 38034af564006ca2e93f88c0e8bf05f1a4c0d3cd branch hic-integration dirty=True
- command: `'/Users/ozgun/ivmeX/Default Project/transofritto/repo/transofritto/archzoo_hic/stack_train.py' --n_features 9 --hic_col HiC --model_input stack --model_type conv --context 8 --hidden 64 --layers 3 --dropout 0.0 --lr 0.0024490962933945786 --weight_decay 0.0002726318056463926 --lam 0.02836913478687428 --epochs 200 --patience 30 --min_delta 1e-5 --seg_len 256 --seg_batch 16 --eval_len 1024 --seed 42 --device mps --runs_root '/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo' --run_id az_stack_conv_9f_s42 --tags h1 stack_residual option1 final --objective 'Teacher-stacked residual corrector (HPO best 9f config, seed 42) over the frozen H1 Soffritto teacher; val chr6 selection, test chr9 once.'`
- duration: 13.220639944076538 s
- hardware: `{"device": "mps", "gpu_count": 1, "peak_memory": "peak RSS 656 MB; peak mps_driver_allocated 1246 MB", "system_memory": {"total_gb": 16.0, "available_gb": 5.95, "used_gb": 6.6, "percent": 62.8}, "epoch_sec_median": 0.12366104125976562, "epoch_sec_first": 0.3362541198730469, "steps_per_epoch": 13, "segments": 195}`

## Eval protocol

Full-chromosome protocol (matches frozen-teacher validation): frozen H1 Soffritto teacher (hidden 64/layers 4, 9 teacher cols, train-chrom z-scored) forward over the whole chromosome (zero initial hidden) -> per-bin log-probs t_logp; residual model input = concat([t_logp, X]) with local context k=6 bins per side (zero-padded chromosome ends; train segments 256 bins, eval segments 1024 bins covering each bin exactly once); final logp = log_softmax(t_logp + delta); loss = KLDiv(batchmean) + 0.02836913478687428 * mean_rows sum_c delta^2. Train chroms [1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] (scalers fit on train only); select/early-stop on val chr6 full-chrom KL; test chr9 evaluated once with the best-val checkpoint.

## Training history

| epoch | train_kl | val_kl | epoch_sec | ms_per_step | mem_mps_driver_mb | mem_rss_mb |
|---|---|---|---|---|---|---|
| 1 | 0.02791 | 0.03679 | 0.3363 | 25.87 | 1246 | 644.1 |
| 2 | 0.02761 | 0.03655 | 0.1137 | 8.749 | 1246 | 646.6 |
| 3 | 0.02731 | 0.03676 | 0.1178 | 9.063 | 1246 | 647.7 |
| 4 | 0.02734 | 0.03692 | 0.1349 | 10.38 | 1246 | 647.8 |
| 5 | 0.02725 | 0.03651 | 0.1224 | 9.412 | 1246 | 648.2 |
| 6 | 0.02715 | 0.03652 | 0.1225 | 9.423 | 1246 | 648.3 |
| 7 | 0.02703 | 0.03699 | 0.1236 | 9.505 | 1246 | 648.5 |
| 8 | 0.02713 | 0.03680 | 0.1235 | 9.502 | 1246 | 648.5 |
| 9 | 0.02698 | 0.03658 | 0.1256 | 9.661 | 1246 | 648.7 |
| 10 | 0.02710 | 0.03719 | 0.1237 | 9.512 | 1246 | 648.8 |
| 11 | 0.02702 | 0.03650 | 0.1241 | 9.548 | 1246 | 648.9 |
| 12 | 0.02681 | 0.03644 | 0.1259 | 9.681 | 1246 | 649 |
| 13 | 0.02685 | 0.03643 | 0.1255 | 9.655 | 1246 | 649.2 |
| 14 | 0.02680 | 0.03666 | 0.1237 | 9.513 | 1246 | 649.4 |
| 15 | 0.02682 | 0.03657 | 0.1254 | 9.646 | 1246 | 649.5 |
| 16 | 0.02674 | 0.03647 | 0.1256 | 9.662 | 1246 | 649.6 |
| 17 | 0.02671 | 0.03656 | 0.1263 | 9.715 | 1198 | 649.8 |
| 18 | 0.02671 | 0.03625 | 0.1263 | 9.719 | 1198 | 649.9 |
| 19 | 0.02671 | 0.03637 | 0.1262 | 9.707 | 1198 | 650.4 |
| 20 | 0.02671 | 0.03652 | 0.1259 | 9.687 | 1198 | 650.7 |
| 21 | 0.02677 | 0.03657 | 0.1235 | 9.498 | 1178 | 650.8 |
| 22 | 0.02669 | 0.03649 | 0.1231 | 9.466 | 1178 | 650.9 |
| 23 | 0.02660 | 0.03681 | 0.1233 | 9.482 | 1178 | 651.1 |
| 24 | 0.02669 | 0.03648 | 0.1237 | 9.519 | 1178 | 651.2 |
| 25 | 0.02656 | 0.03635 | 0.1239 | 9.531 | 1178 | 651.3 |
| 26 | 0.02647 | 0.03642 | 0.1237 | 9.518 | 1178 | 651.5 |
| 27 | 0.02645 | 0.03603 | 0.1241 | 9.548 | 1178 | 651.6 |
| 28 | 0.02649 | 0.03621 | 0.1238 | 9.52 | 1178 | 651.7 |
| 29 | 0.02649 | 0.03656 | 0.1262 | 9.707 | 1178 | 651.8 |
| 30 | 0.02642 | 0.03655 | 0.1246 | 9.581 | 1164 | 652 |
| 31 | 0.02634 | 0.03631 | 0.1243 | 9.565 | 1162 | 652.1 |
| 32 | 0.02632 | 0.03621 | 0.1235 | 9.503 | 1160 | 652.2 |
| 33 | 0.02619 | 0.03630 | 0.1223 | 9.409 | 1140 | 652.4 |
| 34 | 0.02612 | 0.03639 | 0.1233 | 9.483 | 1104 | 652.5 |
| 35 | 0.02616 | 0.03675 | 0.1226 | 9.43 | 1104 | 652.6 |
| 36 | 0.02620 | 0.03650 | 0.1221 | 9.39 | 1104 | 652.7 |
| 37 | 0.02606 | 0.03643 | 0.1215 | 9.348 | 1104 | 652.8 |
| 38 | 0.02607 | 0.03673 | 0.1232 | 9.479 | 1104 | 653 |
| 39 | 0.02612 | 0.03620 | 0.1243 | 9.562 | 1104 | 653.5 |
| 40 | 0.02603 | 0.03622 | 0.1238 | 9.521 | 1104 | 653.7 |
| 41 | 0.02603 | 0.03633 | 0.1227 | 9.437 | 1104 | 653.8 |
| 42 | 0.02636 | 0.03657 | 0.1236 | 9.506 | 1104 | 653.9 |
| 43 | 0.02622 | 0.03675 | 0.1237 | 9.518 | 1104 | 654 |
| 44 | 0.02600 | 0.03696 | 0.1221 | 9.395 | 1104 | 654.2 |
| 45 | 0.02625 | 0.03659 | 0.1235 | 9.497 | 1104 | 654.3 |
| 46 | 0.02603 | 0.03658 | 0.1224 | 9.415 | 1104 | 654.4 |
| 47 | 0.02592 | 0.03653 | 0.125 | 9.616 | 1104 | 654.6 |
| 48 | 0.02572 | 0.03663 | 0.1241 | 9.543 | 1104 | 654.7 |
| 49 | 0.02588 | 0.03645 | 0.1225 | 9.422 | 1104 | 654.9 |
| 50 | 0.02570 | 0.03657 | 0.1219 | 9.373 | 1104 | 655 |
| 51 | 0.02564 | 0.03654 | 0.1233 | 9.485 | 1104 | 655.2 |
| 52 | 0.02563 | 0.03638 | 0.1238 | 9.524 | 1104 | 655.3 |
| 53 | 0.02558 | 0.03626 | 0.1231 | 9.473 | 1104 | 655.5 |
| 54 | 0.02552 | 0.03666 | 0.125 | 9.617 | 1104 | 655.6 |
| 55 | 0.02545 | 0.03657 | 0.1233 | 9.488 | 1104 | 655.8 |
| 56 | 0.02548 | 0.03666 | 0.1224 | 9.416 | 1104 | 655.9 |
| 57 | 0.02552 | 0.03660 | 0.1235 | 9.503 | 1104 | 656 |

## Metrics

```json
{
  "final": {
    "best_val_kl": 0.03602767046533092,
    "best_epoch": 27,
    "epochs_run": 57,
    "epochs_cap": 200,
    "cap_binding": false,
    "best_epoch_is_last": false,
    "val": {
      "KL": 0.03602767048386368,
      "MAE": 0.009556632997721297,
      "MSE": 0.0002261778245040935,
      "RMSE": 0.015039209570455939,
      "SpearmanR": 0.9417070520015609,
      "Wasserstein": 0.41361047580810073,
      "KSstat": 0.2872718432076601,
      "KL_batchmean_rows": 0.03602767046533092
    },
    "val_reload_check_abs_delta": 0.0,
    "val_per_chrom": {
      "6": {
        "rows": 3342,
        "metrics": {
          "KL": 0.03602767048386368,
          "MAE": 0.009556632997721297,
          "MSE": 0.0002261778245040935,
          "RMSE": 0.015039209570455939,
          "SpearmanR": 0.9417070520015609,
          "Wasserstein": 0.41361047580810073,
          "KSstat": 0.2872718432076601,
          "KL_batchmean_rows": 0.03602767046533092
        },
        "teacher_kl": 0.03686950441705372,
        "delta_rms": 0.03533291816711426
      }
    },
    "test": {
      "KL": 0.03762947102727569,
      "MAE": 0.009486572668924501,
      "MSE": 0.00023868339326935318,
      "RMSE": 0.015449381646828237,
      "SpearmanR": 0.9316929161519493,
      "Wasserstein": 0.423532341716642,
      "KSstat": 0.279491833030853,
      "KL_batchmean_rows": 0.03762947085579823
    },
    "test_per_chrom": {
      "9": {
        "rows": 2204,
        "metrics": {
          "KL": 0.03762947102727569,
          "MAE": 0.009486572668924501,
          "MSE": 0.00023868339326935318,
          "RMSE": 0.015449381646828237,
          "SpearmanR": 0.9316929161519493,
          "Wasserstein": 0.423532341716642,
          "KSstat": 0.279491833030853,
          "KL_batchmean_rows": 0.03762947085579823
        },
        "teacher_kl": 0.03883084619033071,
        "delta_rms": 0.035372789949178696
      }
    }
  },
  "history": [
    {
      "epoch": 1,
      "train_kl": 0.027908232462373596,
      "train_reg": 0.00463776002643596,
      "val_kl": 0.03679012496654293,
      "best_val_kl": 0.03679012496654293,
      "best_epoch": 1,
      "epoch_sec": 0.3362541198730469,
      "ms_per_step": 25.865701528695915,
      "steps": 13,
      "delta_rms_val": 0.015891864895820618,
      "mem_rss_mb": 644.1,
      "mem_peak_rss_mb": 646.5,
      "mem_mps_driver_mb": 1246.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 2,
      "train_kl": 0.02761156817255395,
      "train_reg": 0.006652477721563144,
      "val_kl": 0.03655002845609264,
      "best_val_kl": 0.03655002845609264,
      "best_epoch": 2,
      "epoch_sec": 0.11374282836914062,
      "ms_per_step": 8.74944833608774,
      "steps": 13,
      "delta_rms_val": 0.019123610109090805,
      "mem_rss_mb": 646.6,
      "mem_peak_rss_mb": 646.6,
      "mem_mps_driver_mb": 1246.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 3,
      "train_kl": 0.02730821222559125,
      "train_reg": 0.009530057922364108,
      "val_kl": 0.0367637038998939,
      "best_val_kl": 0.03655002845609264,
      "best_epoch": 2,
      "epoch_sec": 0.11782407760620117,
      "ms_per_step": 9.063390585092398,
      "steps": 13,
      "delta_rms_val": 0.025717303156852722,
      "mem_rss_mb": 647.7,
      "mem_peak_rss_mb": 647.7,
      "mem_mps_driver_mb": 1246.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 4,
      "train_kl": 0.02734210716965797,
      "train_reg": 0.00937994601636574,
      "val_kl": 0.0369156801202164,
      "best_val_kl": 0.03655002845609264,
      "best_epoch": 2,
      "epoch_sec": 0.13493895530700684,
      "ms_per_step": 10.379919639000526,
      "steps": 13,
      "delta_rms_val": 0.0243147574365139,
      "mem_rss_mb": 647.8,
      "mem_peak_rss_mb": 647.8,
      "mem_mps_driver_mb": 1246.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 5,
      "train_kl": 0.027247762308905178,
      "train_reg": 0.010040571454650288,
      "val_kl": 0.03651482208534356,
      "best_val_kl": 0.03651482208534356,
      "best_epoch": 5,
      "epoch_sec": 0.1223602294921875,
      "ms_per_step": 9.412325345552885,
      "steps": 13,
      "delta_rms_val": 0.026534030213952065,
      "mem_rss_mb": 648.2,
      "mem_peak_rss_mb": 648.2,
      "mem_mps_driver_mb": 1246.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 6,
      "train_kl": 0.027145487102718562,
      "train_reg": 0.011421809080179908,
      "val_kl": 0.03652444952062783,
      "best_val_kl": 0.03651482208534356,
      "best_epoch": 5,
      "epoch_sec": 0.1224977970123291,
      "ms_per_step": 9.422907462486855,
      "steps": 13,
      "delta_rms_val": 0.02662011794745922,
      "mem_rss_mb": 648.3,
      "mem_peak_rss_mb": 648.3,
      "mem_mps_driver_mb": 1246.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 7,
      "train_kl": 0.027027287512500796,
      "train_reg": 0.012710926480945966,
      "val_kl": 0.0369892510787338,
      "best_val_kl": 0.03651482208534356,
      "best_epoch": 5,
      "epoch_sec": 0.1235661506652832,
      "ms_per_step": 9.505088512714092,
      "steps": 13,
      "delta_rms_val": 0.030804365873336792,
      "mem_rss_mb": 648.5,
      "mem_peak_rss_mb": 648.5,
      "mem_mps_driver_mb": 1246.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 8,
      "train_kl": 0.027126276816850283,
      "train_reg": 0.011748389339418592,
      "val_kl": 0.036795239144254,
      "best_val_kl": 0.03651482208534356,
      "best_epoch": 5,
      "epoch_sec": 0.12352490425109863,
      "ms_per_step": 9.501915711622972,
      "steps": 13,
      "delta_rms_val": 0.02822580188512802,
      "mem_rss_mb": 648.5,
      "mem_peak_rss_mb": 648.5,
      "mem_mps_driver_mb": 1246.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 9,
      "train_kl": 0.026983793075853562,
      "train_reg": 0.014645303909142406,
      "val_kl": 0.03657748342688101,
      "best_val_kl": 0.03651482208534356,
      "best_epoch": 5,
      "epoch_sec": 0.12558889389038086,
      "ms_per_step": 9.660684145413912,
      "steps": 13,
      "delta_rms_val": 0.023862825706601143,
      "mem_rss_mb": 648.7,
      "mem_peak_rss_mb": 648.7,
      "mem_mps_driver_mb": 1246.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 10,
      "train_kl": 0.02710337013874109,
      "train_reg": 0.010806579225648582,
      "val_kl": 0.03718758366350654,
      "best_val_kl": 0.03651482208534356,
      "best_epoch": 5,
      "epoch_sec": 0.12366104125976562,
      "ms_per_step": 9.51238778921274,
      "steps": 13,
      "delta_rms_val": 0.03261282294988632,
      "mem_rss_mb": 648.8,
      "mem_peak_rss_mb": 648.8,
      "mem_mps_driver_mb": 1246.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 11,
      "train_kl": 0.02702347937440927,
      "train_reg": 0.013636154768624512,
      "val_kl": 0.036497734808012376,
      "best_val_kl": 0.036497734808012376,
      "best_epoch": 11,
      "epoch_sec": 0.12412190437316895,
      "ms_per_step": 9.547838797936073,
      "steps": 13,
      "delta_rms_val": 0.03304629772901535,
      "mem_rss_mb": 648.9,
      "mem_peak_rss_mb": 648.9,
      "mem_mps_driver_mb": 1246.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 12,
      "train_kl": 0.02681229015311039,
      "train_reg": 0.015601539343341336,
      "val_kl": 0.03644460541108189,
      "best_val_kl": 0.03644460541108189,
      "best_epoch": 12,
      "epoch_sec": 0.12585115432739258,
      "ms_per_step": 9.680858025184044,
      "steps": 13,
      "delta_rms_val": 0.024467328563332558,
      "mem_rss_mb": 649.0,
      "mem_peak_rss_mb": 649.0,
      "mem_mps_driver_mb": 1246.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 13,
      "train_kl": 0.026848372173428222,
      "train_reg": 0.014920297540091143,
      "val_kl": 0.03642776845842946,
      "best_val_kl": 0.03642776845842946,
      "best_epoch": 13,
      "epoch_sec": 0.125518798828125,
      "ms_per_step": 9.655292217548077,
      "steps": 13,
      "delta_rms_val": 0.030664963647723198,
      "mem_rss_mb": 649.2,
      "mem_peak_rss_mb": 649.2,
      "mem_mps_driver_mb": 1246.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 14,
      "train_kl": 0.02680294618709289,
      "train_reg": 0.016276860804537316,
      "val_kl": 0.0366571756596038,
      "best_val_kl": 0.03642776845842946,
      "best_epoch": 13,
      "epoch_sec": 0.12366795539855957,
      "ms_per_step": 9.512919646043043,
      "steps": 13,
      "delta_rms_val": 0.02570256032049656,
      "mem_rss_mb": 649.4,
      "mem_peak_rss_mb": 649.4,
      "mem_mps_driver_mb": 1246.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 15,
      "train_kl": 0.02681780250083706,
      "train_reg": 0.01455209944102968,
      "val_kl": 0.03656767531705005,
      "best_val_kl": 0.03642776845842946,
      "best_epoch": 13,
      "epoch_sec": 0.12540292739868164,
      "ms_per_step": 9.646379030667818,
      "steps": 13,
      "delta_rms_val": 0.029933741316199303,
      "mem_rss_mb": 649.5,
      "mem_peak_rss_mb": 649.5,
      "mem_mps_driver_mb": 1246.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 16,
      "train_kl": 0.026736027511193597,
      "train_reg": 0.016094595584109635,
      "val_kl": 0.036474412565925624,
      "best_val_kl": 0.03642776845842946,
      "best_epoch": 13,
      "epoch_sec": 0.1256120204925537,
      "ms_per_step": 9.662463114811825,
      "steps": 13,
      "delta_rms_val": 0.02559293620288372,
      "mem_rss_mb": 649.6,
      "mem_peak_rss_mb": 649.6,
      "mem_mps_driver_mb": 1246.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 17,
      "train_kl": 0.026713107637822812,
      "train_reg": 0.016866302608708608,
      "val_kl": 0.036558801570402796,
      "best_val_kl": 0.03642776845842946,
      "best_epoch": 13,
      "epoch_sec": 0.12630081176757812,
      "ms_per_step": 9.715447059044472,
      "steps": 13,
      "delta_rms_val": 0.028239067643880844,
      "mem_rss_mb": 649.8,
      "mem_peak_rss_mb": 649.8,
      "mem_mps_driver_mb": 1198.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 18,
      "train_kl": 0.02671005576395392,
      "train_reg": 0.0164277176302696,
      "val_kl": 0.03624888732122805,
      "best_val_kl": 0.03624888732122805,
      "best_epoch": 18,
      "epoch_sec": 0.1263418197631836,
      "ms_per_step": 9.718601520244892,
      "steps": 13,
      "delta_rms_val": 0.031595394015312195,
      "mem_rss_mb": 649.9,
      "mem_peak_rss_mb": 649.9,
      "mem_mps_driver_mb": 1198.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 19,
      "train_kl": 0.02671062608772339,
      "train_reg": 0.01705560689151013,
      "val_kl": 0.03637026514245413,
      "best_val_kl": 0.03624888732122805,
      "best_epoch": 18,
      "epoch_sec": 0.12619400024414062,
      "ms_per_step": 9.707230788010817,
      "steps": 13,
      "delta_rms_val": 0.030408073216676712,
      "mem_rss_mb": 650.4,
      "mem_peak_rss_mb": 650.4,
      "mem_mps_driver_mb": 1198.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 20,
      "train_kl": 0.026708904419339815,
      "train_reg": 0.01620619070981494,
      "val_kl": 0.03651767494978691,
      "best_val_kl": 0.03624888732122805,
      "best_epoch": 18,
      "epoch_sec": 0.12592816352844238,
      "ms_per_step": 9.686781809880184,
      "steps": 13,
      "delta_rms_val": 0.030787188559770584,
      "mem_rss_mb": 650.7,
      "mem_peak_rss_mb": 650.7,
      "mem_mps_driver_mb": 1198.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 21,
      "train_kl": 0.026774455637205787,
      "train_reg": 0.014551562611898746,
      "val_kl": 0.036573062043686315,
      "best_val_kl": 0.03624888732122805,
      "best_epoch": 18,
      "epoch_sec": 0.12346792221069336,
      "ms_per_step": 9.497532477745644,
      "steps": 13,
      "delta_rms_val": 0.03585434705018997,
      "mem_rss_mb": 650.8,
      "mem_peak_rss_mb": 650.8,
      "mem_mps_driver_mb": 1178.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 22,
      "train_kl": 0.02668518316770307,
      "train_reg": 0.015364170374050414,
      "val_kl": 0.03649156010624013,
      "best_val_kl": 0.03624888732122805,
      "best_epoch": 18,
      "epoch_sec": 0.12305712699890137,
      "ms_per_step": 9.465932846069336,
      "steps": 13,
      "delta_rms_val": 0.03341889753937721,
      "mem_rss_mb": 650.9,
      "mem_peak_rss_mb": 650.9,
      "mem_mps_driver_mb": 1178.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 23,
      "train_kl": 0.026599998043620666,
      "train_reg": 0.01896085390362301,
      "val_kl": 0.03680527391971651,
      "best_val_kl": 0.03624888732122805,
      "best_epoch": 18,
      "epoch_sec": 0.12326693534851074,
      "ms_per_step": 9.48207194988544,
      "steps": 13,
      "delta_rms_val": 0.028095971792936325,
      "mem_rss_mb": 651.1,
      "mem_peak_rss_mb": 651.1,
      "mem_mps_driver_mb": 1178.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 24,
      "train_kl": 0.026687953647141844,
      "train_reg": 0.01594318487425386,
      "val_kl": 0.036477666142100296,
      "best_val_kl": 0.03624888732122805,
      "best_epoch": 18,
      "epoch_sec": 0.12374687194824219,
      "ms_per_step": 9.518990149864784,
      "steps": 13,
      "delta_rms_val": 0.027928616851568222,
      "mem_rss_mb": 651.2,
      "mem_peak_rss_mb": 651.2,
      "mem_mps_driver_mb": 1178.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 25,
      "train_kl": 0.026557198013186106,
      "train_reg": 0.01757053743996447,
      "val_kl": 0.03634751168395287,
      "best_val_kl": 0.03624888732122805,
      "best_epoch": 18,
      "epoch_sec": 0.12389731407165527,
      "ms_per_step": 9.530562620896559,
      "steps": 13,
      "delta_rms_val": 0.03320635110139847,
      "mem_rss_mb": 651.3,
      "mem_peak_rss_mb": 651.3,
      "mem_mps_driver_mb": 1178.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 26,
      "train_kl": 0.026468387722056192,
      "train_reg": 0.018618605350079996,
      "val_kl": 0.03641959836424502,
      "best_val_kl": 0.03624888732122805,
      "best_epoch": 18,
      "epoch_sec": 0.12373900413513184,
      "ms_per_step": 9.51838493347168,
      "steps": 13,
      "delta_rms_val": 0.03242621570825577,
      "mem_rss_mb": 651.5,
      "mem_peak_rss_mb": 651.5,
      "mem_mps_driver_mb": 1178.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 27,
      "train_kl": 0.0264542826619624,
      "train_reg": 0.019514062756757065,
      "val_kl": 0.03602767046533092,
      "best_val_kl": 0.03602767046533092,
      "best_epoch": 27,
      "epoch_sec": 0.12412118911743164,
      "ms_per_step": 9.547783778263973,
      "steps": 13,
      "delta_rms_val": 0.03533291816711426,
      "mem_rss_mb": 651.6,
      "mem_peak_rss_mb": 651.6,
      "mem_mps_driver_mb": 1178.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 28,
      "train_kl": 0.02649072893645457,
      "train_reg": 0.018616758212938622,
      "val_kl": 0.036209785968315755,
      "best_val_kl": 0.03602767046533092,
      "best_epoch": 27,
      "epoch_sec": 0.12375807762145996,
      "ms_per_step": 9.51985212472769,
      "steps": 13,
      "delta_rms_val": 0.033984243869781494,
      "mem_rss_mb": 651.7,
      "mem_peak_rss_mb": 651.7,
      "mem_mps_driver_mb": 1178.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 29,
      "train_kl": 0.02648840275420816,
      "train_reg": 0.01854759549022992,
      "val_kl": 0.03655647431828292,
      "best_val_kl": 0.03602767046533092,
      "best_epoch": 27,
      "epoch_sec": 0.12619304656982422,
      "ms_per_step": 9.707157428448017,
      "steps": 13,
      "delta_rms_val": 0.03579942137002945,
      "mem_rss_mb": 651.8,
      "mem_peak_rss_mb": 651.8,
      "mem_mps_driver_mb": 1178.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 30,
      "train_kl": 0.026421517885334103,
      "train_reg": 0.019747487083901786,
      "val_kl": 0.036552219183256546,
      "best_val_kl": 0.03602767046533092,
      "best_epoch": 27,
      "epoch_sec": 0.12455487251281738,
      "ms_per_step": 9.58114403944749,
      "steps": 13,
      "delta_rms_val": 0.03846124932169914,
      "mem_rss_mb": 652.0,
      "mem_peak_rss_mb": 652.0,
      "mem_mps_driver_mb": 1164.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 31,
      "train_kl": 0.026340915457790933,
      "train_reg": 0.02195862457478823,
      "val_kl": 0.0363127583118447,
      "best_val_kl": 0.03602767046533092,
      "best_epoch": 27,
      "epoch_sec": 0.1243429183959961,
      "ms_per_step": 9.564839876615084,
      "steps": 13,
      "delta_rms_val": 0.03848196193575859,
      "mem_rss_mb": 652.1,
      "mem_peak_rss_mb": 652.1,
      "mem_mps_driver_mb": 1162.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 32,
      "train_kl": 0.02632219762096124,
      "train_reg": 0.02035910279395233,
      "val_kl": 0.036212792030452245,
      "best_val_kl": 0.03602767046533092,
      "best_epoch": 27,
      "epoch_sec": 0.12353682518005371,
      "ms_per_step": 9.502832706157978,
      "steps": 13,
      "delta_rms_val": 0.037844352424144745,
      "mem_rss_mb": 652.2,
      "mem_peak_rss_mb": 652.2,
      "mem_mps_driver_mb": 1160.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 33,
      "train_kl": 0.026190399493774115,
      "train_reg": 0.02177833382830853,
      "val_kl": 0.036296173529395286,
      "best_val_kl": 0.03602767046533092,
      "best_epoch": 27,
      "epoch_sec": 0.12231683731079102,
      "ms_per_step": 9.408987485445463,
      "steps": 13,
      "delta_rms_val": 0.036904219537973404,
      "mem_rss_mb": 652.4,
      "mem_peak_rss_mb": 652.4,
      "mem_mps_driver_mb": 1140.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 34,
      "train_kl": 0.026124192045283063,
      "train_reg": 0.02360171136788187,
      "val_kl": 0.03638905196976091,
      "best_val_kl": 0.03602767046533092,
      "best_epoch": 27,
      "epoch_sec": 0.1232759952545166,
      "ms_per_step": 9.482768865732046,
      "steps": 13,
      "delta_rms_val": 0.03666885197162628,
      "mem_rss_mb": 652.5,
      "mem_peak_rss_mb": 652.5,
      "mem_mps_driver_mb": 1104.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 35,
      "train_kl": 0.02616305935690244,
      "train_reg": 0.02193452394153281,
      "val_kl": 0.036752909990304346,
      "best_val_kl": 0.03602767046533092,
      "best_epoch": 27,
      "epoch_sec": 0.12259221076965332,
      "ms_per_step": 9.430170059204102,
      "steps": 13,
      "delta_rms_val": 0.03708477318286896,
      "mem_rss_mb": 652.6,
      "mem_peak_rss_mb": 652.6,
      "mem_mps_driver_mb": 1104.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 36,
      "train_kl": 0.02620111212512854,
      "train_reg": 0.02139222246598119,
      "val_kl": 0.03649653595964762,
      "best_val_kl": 0.03602767046533092,
      "best_epoch": 27,
      "epoch_sec": 0.1220710277557373,
      "ms_per_step": 9.390079058133638,
      "steps": 13,
      "delta_rms_val": 0.040313418954610825,
      "mem_rss_mb": 652.7,
      "mem_peak_rss_mb": 652.7,
      "mem_mps_driver_mb": 1104.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 37,
      "train_kl": 0.026058722805418294,
      "train_reg": 0.024475347764008146,
      "val_kl": 0.03642793149937827,
      "best_val_kl": 0.03602767046533092,
      "best_epoch": 27,
      "epoch_sec": 0.12152695655822754,
      "ms_per_step": 9.348227427555965,
      "steps": 13,
      "delta_rms_val": 0.036562271416187286,
      "mem_rss_mb": 652.8,
      "mem_peak_rss_mb": 652.8,
      "mem_mps_driver_mb": 1104.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 38,
      "train_kl": 0.02606859240667049,
      "train_reg": 0.023676672920647155,
      "val_kl": 0.036727038744232936,
      "best_val_kl": 0.03602767046533092,
      "best_epoch": 27,
      "epoch_sec": 0.12322473526000977,
      "ms_per_step": 9.47882578923152,
      "steps": 13,
      "delta_rms_val": 0.03818567469716072,
      "mem_rss_mb": 653.0,
      "mem_peak_rss_mb": 653.0,
      "mem_mps_driver_mb": 1104.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 39,
      "train_kl": 0.026124796494854198,
      "train_reg": 0.021856423827391808,
      "val_kl": 0.0362019361901889,
      "best_val_kl": 0.03602767046533092,
      "best_epoch": 27,
      "epoch_sec": 0.12430787086486816,
      "ms_per_step": 9.562143912682167,
      "steps": 13,
      "delta_rms_val": 0.039932914078235626,
      "mem_rss_mb": 653.5,
      "mem_peak_rss_mb": 653.5,
      "mem_mps_driver_mb": 1104.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 40,
      "train_kl": 0.026032651725202905,
      "train_reg": 0.02506432377134707,
      "val_kl": 0.036215940003927034,
      "best_val_kl": 0.03602767046533092,
      "best_epoch": 27,
      "epoch_sec": 0.12377595901489258,
      "ms_per_step": 9.521227616530199,
      "steps": 13,
      "delta_rms_val": 0.041866276413202286,
      "mem_rss_mb": 653.7,
      "mem_peak_rss_mb": 653.7,
      "mem_mps_driver_mb": 1104.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 41,
      "train_kl": 0.02602537535722619,
      "train_reg": 0.024618526454423303,
      "val_kl": 0.03632932168482493,
      "best_val_kl": 0.03602767046533092,
      "best_epoch": 27,
      "epoch_sec": 0.1226797103881836,
      "ms_per_step": 9.436900799091045,
      "steps": 13,
      "delta_rms_val": 0.04085787013173103,
      "mem_rss_mb": 653.8,
      "mem_peak_rss_mb": 653.8,
      "mem_mps_driver_mb": 1104.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 42,
      "train_kl": 0.02635600571730462,
      "train_reg": 0.02209854620166802,
      "val_kl": 0.03657203256981316,
      "best_val_kl": 0.03602767046533092,
      "best_epoch": 27,
      "epoch_sec": 0.1235811710357666,
      "ms_per_step": 9.5062439258282,
      "steps": 13,
      "delta_rms_val": 0.04013879597187042,
      "mem_rss_mb": 653.9,
      "mem_peak_rss_mb": 653.9,
      "mem_mps_driver_mb": 1104.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 43,
      "train_kl": 0.026215920775051825,
      "train_reg": 0.022243473694091635,
      "val_kl": 0.036753797478109446,
      "best_val_kl": 0.03602767046533092,
      "best_epoch": 27,
      "epoch_sec": 0.12372779846191406,
      "ms_per_step": 9.517522958608774,
      "steps": 13,
      "delta_rms_val": 0.04088966175913811,
      "mem_rss_mb": 654.0,
      "mem_peak_rss_mb": 654.0,
      "mem_mps_driver_mb": 1104.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 44,
      "train_kl": 0.02599506422399423,
      "train_reg": 0.025550851585681426,
      "val_kl": 0.03695648079430215,
      "best_val_kl": 0.03602767046533092,
      "best_epoch": 27,
      "epoch_sec": 0.12213921546936035,
      "ms_per_step": 9.395324266873873,
      "steps": 13,
      "delta_rms_val": 0.034462518990039825,
      "mem_rss_mb": 654.2,
      "mem_peak_rss_mb": 654.2,
      "mem_mps_driver_mb": 1104.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 45,
      "train_kl": 0.02624534095040968,
      "train_reg": 0.02034126971370657,
      "val_kl": 0.03658588387862558,
      "best_val_kl": 0.03602767046533092,
      "best_epoch": 27,
      "epoch_sec": 0.1234579086303711,
      "ms_per_step": 9.496762202336239,
      "steps": 13,
      "delta_rms_val": 0.03985564038157463,
      "mem_rss_mb": 654.3,
      "mem_peak_rss_mb": 654.3,
      "mem_mps_driver_mb": 1104.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 46,
      "train_kl": 0.02602588398797479,
      "train_reg": 0.024970957114997517,
      "val_kl": 0.03657968591791073,
      "best_val_kl": 0.03602767046533092,
      "best_epoch": 27,
      "epoch_sec": 0.12239289283752441,
      "ms_per_step": 9.4148379105788,
      "steps": 13,
      "delta_rms_val": 0.040421485900878906,
      "mem_rss_mb": 654.4,
      "mem_peak_rss_mb": 654.4,
      "mem_mps_driver_mb": 1104.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 47,
      "train_kl": 0.025923546818821017,
      "train_reg": 0.024340102562141894,
      "val_kl": 0.03653374882293132,
      "best_val_kl": 0.03602767046533092,
      "best_epoch": 27,
      "epoch_sec": 0.12500381469726562,
      "ms_per_step": 9.615678053635817,
      "steps": 13,
      "delta_rms_val": 0.04517609626054764,
      "mem_rss_mb": 654.6,
      "mem_peak_rss_mb": 654.6,
      "mem_mps_driver_mb": 1104.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 48,
      "train_kl": 0.025719940832303466,
      "train_reg": 0.02863741424235252,
      "val_kl": 0.03663438058943349,
      "best_val_kl": 0.03602767046533092,
      "best_epoch": 27,
      "epoch_sec": 0.12405681610107422,
      "ms_per_step": 9.54283200777494,
      "steps": 13,
      "delta_rms_val": 0.03474563732743263,
      "mem_rss_mb": 654.7,
      "mem_peak_rss_mb": 654.7,
      "mem_mps_driver_mb": 1104.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 49,
      "train_kl": 0.025883530870885574,
      "train_reg": 0.02508789996803343,
      "val_kl": 0.03645275221355146,
      "best_val_kl": 0.03602767046533092,
      "best_epoch": 27,
      "epoch_sec": 0.12249231338500977,
      "ms_per_step": 9.422485645000751,
      "steps": 13,
      "delta_rms_val": 0.04598867893218994,
      "mem_rss_mb": 654.9,
      "mem_peak_rss_mb": 654.9,
      "mem_mps_driver_mb": 1104.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 50,
      "train_kl": 0.02570344990166038,
      "train_reg": 0.027006125396815548,
      "val_kl": 0.036574964636842996,
      "best_val_kl": 0.03602767046533092,
      "best_epoch": 27,
      "epoch_sec": 0.12185525894165039,
      "ms_per_step": 9.37348145705003,
      "steps": 13,
      "delta_rms_val": 0.040393464267253876,
      "mem_rss_mb": 655.0,
      "mem_peak_rss_mb": 655.0,
      "mem_mps_driver_mb": 1104.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 51,
      "train_kl": 0.025642872903027133,
      "train_reg": 0.028474534064092408,
      "val_kl": 0.03654359007504275,
      "best_val_kl": 0.03602767046533092,
      "best_epoch": 27,
      "epoch_sec": 0.12330508232116699,
      "ms_per_step": 9.485006332397461,
      "steps": 13,
      "delta_rms_val": 0.04208635166287422,
      "mem_rss_mb": 655.2,
      "mem_peak_rss_mb": 655.2,
      "mem_mps_driver_mb": 1104.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 52,
      "train_kl": 0.025628997403929522,
      "train_reg": 0.028837731837050608,
      "val_kl": 0.03638288274555696,
      "best_val_kl": 0.03602767046533092,
      "best_epoch": 27,
      "epoch_sec": 0.12381696701049805,
      "ms_per_step": 9.52438207773062,
      "steps": 13,
      "delta_rms_val": 0.03727946802973747,
      "mem_rss_mb": 655.3,
      "mem_peak_rss_mb": 655.3,
      "mem_mps_driver_mb": 1104.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 53,
      "train_kl": 0.025582102346280566,
      "train_reg": 0.0283523691113197,
      "val_kl": 0.036258868272977474,
      "best_val_kl": 0.03602767046533092,
      "best_epoch": 27,
      "epoch_sec": 0.12314701080322266,
      "ms_per_step": 9.472846984863281,
      "steps": 13,
      "delta_rms_val": 0.04031030088663101,
      "mem_rss_mb": 655.5,
      "mem_peak_rss_mb": 655.5,
      "mem_mps_driver_mb": 1104.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 54,
      "train_kl": 0.02551901324293364,
      "train_reg": 0.02930046553105367,
      "val_kl": 0.03666263283119091,
      "best_val_kl": 0.03602767046533092,
      "best_epoch": 27,
      "epoch_sec": 0.12502098083496094,
      "ms_per_step": 9.616998525766226,
      "steps": 13,
      "delta_rms_val": 0.04892401397228241,
      "mem_rss_mb": 655.6,
      "mem_peak_rss_mb": 655.6,
      "mem_mps_driver_mb": 1104.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 55,
      "train_kl": 0.025447380592271574,
      "train_reg": 0.031910816407739594,
      "val_kl": 0.03657245946047999,
      "best_val_kl": 0.03602767046533092,
      "best_epoch": 27,
      "epoch_sec": 0.12334609031677246,
      "ms_per_step": 9.488160793597881,
      "steps": 13,
      "delta_rms_val": 0.04176939278841019,
      "mem_rss_mb": 655.8,
      "mem_peak_rss_mb": 655.8,
      "mem_mps_driver_mb": 1104.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 56,
      "train_kl": 0.02548329467945465,
      "train_reg": 0.028800802258837747,
      "val_kl": 0.036663130971002225,
      "best_val_kl": 0.03602767046533092,
      "best_epoch": 27,
      "epoch_sec": 0.12240791320800781,
      "ms_per_step": 9.41599332369291,
      "steps": 13,
      "delta_rms_val": 0.049258649349212646,
      "mem_rss_mb": 655.9,
      "mem_peak_rss_mb": 655.9,
      "mem_mps_driver_mb": 1104.1,
      "mem_mps_alloc_mb": 5.7
    },
    {
      "epoch": 57,
      "train_kl": 0.02551825934401476,
      "train_reg": 0.029481013513230292,
      "val_kl": 0.03659814446423803,
      "best_val_kl": 0.03602767046533092,
      "best_epoch": 27,
      "epoch_sec": 0.1235361099243164,
      "ms_per_step": 9.502777686485878,
      "steps": 13,
      "delta_rms_val": 0.04745772108435631,
      "mem_rss_mb": 656.0,
      "mem_peak_rss_mb": 656.0,
      "mem_mps_driver_mb": 1104.1,
      "mem_mps_alloc_mb": 5.7
    }
  ],
  "duration_seconds": 13.220639944076538,
  "hardware": {
    "device": "mps",
    "gpu_count": 1,
    "peak_memory": "peak RSS 656 MB; peak mps_driver_allocated 1246 MB",
    "system_memory": {
      "total_gb": 16.0,
      "available_gb": 5.95,
      "used_gb": 6.6,
      "percent": 62.8
    },
    "epoch_sec_median": 0.12366104125976562,
    "epoch_sec_first": 0.3362541198730469,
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
  "run_id": "az_stack_conv_9f_s42",
  "arch": "stack_residual",
  "model_input": "stack",
  "n_features": 9,
  "hic_col": null,
  "seed": 42,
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
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_stack_conv_9f_s42/best_model.pt"
  ],
  "figures": [],
  "reports": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_stack_conv_9f_s42/metrics.json"
  ],
  "predictions": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_stack_conv_9f_s42/test_predictions.npz",
  "log": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_stack_conv_9f_s42/train.log"
}
```

## Notes / caveats

(none)

## Conclusion

StackResidual[stack] conv (ctx 6, hidden 64, layers 3) 9f (no HiC) seed 42: best val(chr6) KL 0.03603 at epoch 27 (57/200 epochs, cap_binding=False); test(chr9) KL 0.03763, Sp 0.9317; reload_delta=0.00e+00

