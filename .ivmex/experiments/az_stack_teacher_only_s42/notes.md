# Run az_stack_teacher_only_s42

- **created_at:** 2026-12-27T15:32:09+03:00
- **owner:** ml-trainer
- **status:** completed
- **objective:** Teacher-stacked residual corrector (HPO best 9f config, seed 42) over the frozen H1 Soffritto teacher; val chr6 selection, test chr9 once.

## What was run

- model: `{"name": "StackResidual[teacher_only](conv, enc_in=9)", "params_total": 47312, "params_trainable": 47312, "arch_hparams": {"model_type": "conv", "context": 6, "hidden": 64, "layers": 3, "dropout": 0.0, "model_input": "teacher_only", "in_ch": 16}, "teacher": {"ckpt_path": "/Users/ozgun/ivmeX/Default Project/transofritto/data/teachers/H1_intra_cell_line_model.pth", "hparams_json": "/Users/ozgun/ivmeX/Default Project/transofritto/data/teachers/H1_intra_cell_line_model_hyperparameters.json", "hidden_dim": 64, "num_layers": 4, "input_dim": 9, "num_classes": 16, "n_params": 338448, "hp_json_values": {"hidden_size": 64, "num_layers": 4}, "inferred_from_state_dict": {"hidden": 64, "layers": 4, "input_dim": 9, "num_classes": 16}, "cell": "H1", "frozen": true}}`
- dataset: `{"name": "H1_genomic_hic.csv", "version_or_hash": "5caffa8f691bb129b04ca7b7a821901e25c4fcf3ffdd1ac4fb3a332f8fdcf4ab", "split": "train=[1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] val=[6] test=[9]", "rows": 52770, "n_features": 9, "hic_col": null}`
- hyperparameters: `{"run_id": "az_stack_teacher_only_s42", "cell": "H1", "data_csv": "/Users/ozgun/ivmeX/Default Project/transofritto/data/H1_genomic_hic.csv", "n_features": 9, "hic_col": null, "selected_cols": ["H3K27ac", "H3K27me3", "H3K36me3", "H3K4me1", "H3K4me3", "H3K9me3", "GC_content", "gene_density", "2-stage"], "train_chroms": [1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22], "val_chroms": [6], "test_chroms": [9], "val_only": false, "model_type": "conv", "context": 8, "hidden": 64, "layers": 3, "dropout": 0.0, "lr": 0.0024490962933945786, "weight_decay": 0.0002726318056463926, "lam": 0.02836913478687428, "grad_clip": 1.0, "seg_len": 256, "seg_batch": 16, "eval_len": 1024, "epochs": 200, "patience": 30, "min_delta": 1e-05, "model_input": "teacher_only", "teacher_ckpt": null, "teacher_hidden": null, "teacher_layers": null, "teacher_scaling": "standard", "seed": 42, "device": "mps", "log_every": 0, "log_epochs": true, "run_dir": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_stack_teacher_only_s42", "exp_dir": "/Users/ozgun/ivmeX/Default Project/.ivmex/experiments/az_stack_teacher_only_s42", "runs_root": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo", "exp_root": "/Users/ozgun/ivmeX/Default Project/.ivmex/experiments", "write_record": true, "no_checkpoint": false, "objective": "Teacher-stacked residual corrector (HPO best 9f config, seed 42) over the frozen H1 Soffritto teacher; val chr6 selection, test chr9 once.", "notes": "", "tags": ["h1", "stack_residual", "option1", "final"], "protocol": "honest: train chroms excl. val/test; scalers fit on train chroms only; frozen teacher outputs only (no targets in forward); select/early-stop on val chr6 full-chrom KL; test chr9 built+evaluated once at the end with the best-val checkpoint"}`
- seed: 42
- code: commit 38034af564006ca2e93f88c0e8bf05f1a4c0d3cd branch hic-integration dirty=True
- command: `'/Users/ozgun/ivmeX/Default Project/transofritto/repo/transofritto/archzoo_hic/stack_train.py' --n_features 9 --hic_col HiC --model_input teacher_only --model_type conv --context 8 --hidden 64 --layers 3 --dropout 0.0 --lr 0.0024490962933945786 --weight_decay 0.0002726318056463926 --lam 0.02836913478687428 --epochs 200 --patience 30 --min_delta 1e-5 --seg_len 256 --seg_batch 16 --eval_len 1024 --seed 42 --device mps --runs_root '/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo' --run_id az_stack_teacher_only_s42 --tags h1 stack_residual option1 final --objective 'Teacher-stacked residual corrector (HPO best 9f config, seed 42) over the frozen H1 Soffritto teacher; val chr6 selection, test chr9 once.'`
- duration: 14.255702018737793 s
- hardware: `{"device": "mps", "gpu_count": 1, "peak_memory": "peak RSS 658 MB; peak mps_driver_allocated 1246 MB", "system_memory": {"total_gb": 16.0, "available_gb": 5.93, "used_gb": 6.62, "percent": 62.9}, "epoch_sec_median": 0.11963915824890137, "epoch_sec_first": 0.4328038692474365, "steps_per_epoch": 13, "segments": 195}`

## Eval protocol

Full-chromosome protocol (matches frozen-teacher validation): frozen H1 Soffritto teacher (hidden 64/layers 4, 9 teacher cols, train-chrom z-scored) forward over the whole chromosome (zero initial hidden) -> per-bin log-probs t_logp; residual model input = teacher_only with local context k=6 bins per side (zero-padded chromosome ends; train segments 256 bins, eval segments 1024 bins covering each bin exactly once); final logp = log_softmax(t_logp + delta); loss = KLDiv(batchmean) + 0.02836913478687428 * mean_rows sum_c delta^2. Train chroms [1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] (scalers fit on train only); select/early-stop on val chr6 full-chrom KL; test chr9 evaluated once with the best-val checkpoint.

## Training history

| epoch | train_kl | val_kl | epoch_sec | ms_per_step | mem_mps_driver_mb | mem_rss_mb |
|---|---|---|---|---|---|---|
| 1 | 0.02786 | 0.03695 | 0.4328 | 33.29 | 1246 | 643.1 |
| 2 | 0.02761 | 0.03662 | 0.1093 | 8.408 | 1246 | 645.1 |
| 3 | 0.02741 | 0.03666 | 0.1262 | 9.709 | 1246 | 646.5 |
| 4 | 0.02739 | 0.03686 | 0.1181 | 9.088 | 1246 | 647.1 |
| 5 | 0.02735 | 0.03651 | 0.1172 | 9.014 | 1246 | 648.1 |
| 6 | 0.02725 | 0.03671 | 0.1188 | 9.137 | 1246 | 648.2 |
| 7 | 0.02726 | 0.03684 | 0.1179 | 9.068 | 1246 | 648.6 |
| 8 | 0.02736 | 0.03687 | 0.1188 | 9.139 | 1246 | 649.2 |
| 9 | 0.02722 | 0.03669 | 0.1194 | 9.188 | 1246 | 649.3 |
| 10 | 0.02731 | 0.03693 | 0.1203 | 9.257 | 1246 | 649.4 |
| 11 | 0.02720 | 0.03671 | 0.1182 | 9.095 | 1246 | 649.5 |
| 12 | 0.02709 | 0.03659 | 0.1194 | 9.186 | 1246 | 649.7 |
| 13 | 0.02723 | 0.03641 | 0.1196 | 9.2 | 1246 | 649.8 |
| 14 | 0.02717 | 0.03659 | 0.1201 | 9.24 | 1246 | 649.9 |
| 15 | 0.02713 | 0.03653 | 0.1197 | 9.205 | 1246 | 650 |
| 16 | 0.02707 | 0.03645 | 0.119 | 9.157 | 1246 | 650.1 |
| 17 | 0.02718 | 0.03651 | 0.1185 | 9.119 | 1198 | 650.3 |
| 18 | 0.02712 | 0.03655 | 0.1181 | 9.085 | 1198 | 650.4 |
| 19 | 0.02704 | 0.03636 | 0.1186 | 9.12 | 1198 | 650.8 |
| 20 | 0.02711 | 0.03648 | 0.1191 | 9.165 | 1198 | 650.9 |
| 21 | 0.02707 | 0.03654 | 0.1183 | 9.099 | 1178 | 651.1 |
| 22 | 0.02709 | 0.03646 | 0.1192 | 9.169 | 1178 | 651.2 |
| 23 | 0.02702 | 0.03662 | 0.119 | 9.156 | 1178 | 651.5 |
| 24 | 0.02713 | 0.03637 | 0.1184 | 9.104 | 1178 | 651.7 |
| 25 | 0.02701 | 0.03636 | 0.1199 | 9.225 | 1178 | 651.8 |
| 26 | 0.02702 | 0.03642 | 0.1198 | 9.219 | 1178 | 651.9 |
| 27 | 0.02706 | 0.03628 | 0.1198 | 9.215 | 1178 | 652 |
| 28 | 0.02704 | 0.03647 | 0.1193 | 9.176 | 1178 | 652.2 |
| 29 | 0.02708 | 0.03647 | 0.121 | 9.307 | 1178 | 652.3 |
| 30 | 0.02704 | 0.03652 | 0.1201 | 9.235 | 1178 | 652.5 |
| 31 | 0.02701 | 0.03645 | 0.1209 | 9.3 | 1164 | 652.7 |
| 32 | 0.02699 | 0.03648 | 0.1197 | 9.204 | 1162 | 652.9 |
| 33 | 0.02694 | 0.03637 | 0.1193 | 9.176 | 1160 | 653 |
| 34 | 0.02689 | 0.03631 | 0.119 | 9.151 | 1150 | 653.1 |
| 35 | 0.02687 | 0.03657 | 0.1196 | 9.203 | 1114 | 653.2 |
| 36 | 0.02692 | 0.03660 | 0.1201 | 9.237 | 1114 | 653.4 |
| 37 | 0.02687 | 0.03626 | 0.1199 | 9.226 | 1114 | 653.5 |
| 38 | 0.02694 | 0.03645 | 0.1196 | 9.204 | 1114 | 653.6 |
| 39 | 0.02700 | 0.03644 | 0.1202 | 9.246 | 1114 | 653.8 |
| 40 | 0.02695 | 0.03657 | 0.12 | 9.234 | 1114 | 653.9 |
| 41 | 0.02692 | 0.03634 | 0.1193 | 9.175 | 1114 | 654 |
| 42 | 0.02709 | 0.03666 | 0.1192 | 9.171 | 1114 | 654.2 |
| 43 | 0.02704 | 0.03663 | 0.12 | 9.229 | 1114 | 654.3 |
| 44 | 0.02693 | 0.03666 | 0.1187 | 9.132 | 1114 | 654.5 |
| 45 | 0.02708 | 0.03648 | 0.1187 | 9.131 | 1114 | 654.6 |
| 46 | 0.02694 | 0.03668 | 0.1206 | 9.277 | 1114 | 654.7 |
| 47 | 0.02707 | 0.03645 | 0.1189 | 9.146 | 1114 | 654.9 |
| 48 | 0.02689 | 0.03644 | 0.12 | 9.232 | 1114 | 655 |
| 49 | 0.02682 | 0.03637 | 0.1204 | 9.26 | 1114 | 655.1 |
| 50 | 0.02683 | 0.03665 | 0.1198 | 9.212 | 1114 | 655.2 |
| 51 | 0.02683 | 0.03646 | 0.1191 | 9.16 | 1114 | 655.4 |
| 52 | 0.02682 | 0.03650 | 0.1186 | 9.126 | 1114 | 655.5 |
| 53 | 0.02695 | 0.03639 | 0.1192 | 9.169 | 1114 | 655.7 |
| 54 | 0.02687 | 0.03641 | 0.1203 | 9.254 | 1114 | 655.8 |
| 55 | 0.02679 | 0.03647 | 0.1203 | 9.255 | 1114 | 656 |
| 56 | 0.02682 | 0.03645 | 0.1189 | 9.148 | 1114 | 656.1 |
| 57 | 0.02682 | 0.03634 | 0.1193 | 9.178 | 1114 | 656.2 |
| 58 | 0.02684 | 0.03638 | 0.1201 | 9.24 | 1114 | 656.4 |
| 59 | 0.02681 | 0.03661 | 0.1203 | 9.254 | 1114 | 656.6 |
| 60 | 0.02675 | 0.03641 | 0.1202 | 9.249 | 1114 | 656.7 |
| 61 | 0.02673 | 0.03661 | 0.1203 | 9.251 | 1104 | 656.8 |
| 62 | 0.02677 | 0.03676 | 0.1188 | 9.135 | 1104 | 656.9 |
| 63 | 0.02672 | 0.03640 | 0.1207 | 9.284 | 1104 | 657.1 |
| 64 | 0.02673 | 0.03642 | 0.1199 | 9.222 | 1104 | 657.2 |
| 65 | 0.02676 | 0.03645 | 0.1199 | 9.227 | 1104 | 657.4 |
| 66 | 0.02678 | 0.03660 | 0.1204 | 9.262 | 1104 | 657.6 |
| 67 | 0.02675 | 0.03643 | 0.1204 | 9.265 | 1104 | 657.7 |

## Metrics

```json
{
  "final": {
    "best_val_kl": 0.036257534442799486,
    "best_epoch": 37,
    "epochs_run": 67,
    "epochs_cap": 200,
    "cap_binding": false,
    "best_epoch_is_last": false,
    "val": {
      "KL": 0.03625753446116232,
      "MAE": 0.0095889984448173,
      "MSE": 0.0002275956994451163,
      "RMSE": 0.015086275201159374,
      "SpearmanR": 0.9409867785228098,
      "Wasserstein": 0.41596982079319644,
      "KSstat": 0.2870287253141831,
      "KL_batchmean_rows": 0.036257534442799486
    },
    "val_reload_check_abs_delta": 0.0,
    "val_per_chrom": {
      "6": {
        "rows": 3342,
        "metrics": {
          "KL": 0.03625753446116232,
          "MAE": 0.0095889984448173,
          "MSE": 0.0002275956994451163,
          "RMSE": 0.015086275201159374,
          "SpearmanR": 0.9409867785228098,
          "Wasserstein": 0.41596982079319644,
          "KSstat": 0.2870287253141831,
          "KL_batchmean_rows": 0.036257534442799486
        },
        "teacher_kl": 0.03686950441705372,
        "delta_rms": 0.02901296690106392
      }
    },
    "test": {
      "KL": 0.03793266701086978,
      "MAE": 0.009527417232566605,
      "MSE": 0.0002398771961964504,
      "RMSE": 0.015487969401972952,
      "SpearmanR": 0.9313690635802512,
      "Wasserstein": 0.42433760922397246,
      "KSstat": 0.28025748638838477,
      "KL_batchmean_rows": 0.037932666840123405
    },
    "test_per_chrom": {
      "9": {
        "rows": 2204,
        "metrics": {
          "KL": 0.03793266701086978,
          "MAE": 0.009527417232566605,
          "MSE": 0.0002398771961964504,
          "RMSE": 0.015487969401972952,
          "SpearmanR": 0.9313690635802512,
          "Wasserstein": 0.42433760922397246,
          "KSstat": 0.28025748638838477,
          "KL_batchmean_rows": 0.037932666840123405
        },
        "teacher_kl": 0.03883084619033071,
        "delta_rms": 0.027748452499508858
      }
    }
  },
  "history": [
    {
      "epoch": 1,
      "train_kl": 0.027861727718457924,
      "train_reg": 0.004658760314585391,
      "val_kl": 0.03695429120582825,
      "best_val_kl": 0.03695429120582825,
      "best_epoch": 1,
      "epoch_sec": 0.4328038692474365,
      "ms_per_step": 33.292605326725884,
      "steps": 13,
      "delta_rms_val": 0.018842551857233047,
      "mem_rss_mb": 643.1,
      "mem_peak_rss_mb": 645.5,
      "mem_mps_driver_mb": 1246.1,
      "mem_mps_alloc_mb": 5.3
    },
    {
      "epoch": 2,
      "train_kl": 0.027608747274296016,
      "train_reg": 0.0072479919030731185,
      "val_kl": 0.03662052726125033,
      "best_val_kl": 0.03662052726125033,
      "best_epoch": 2,
      "epoch_sec": 0.10930395126342773,
      "ms_per_step": 8.407996251032902,
      "steps": 13,
      "delta_rms_val": 0.018505288287997246,
      "mem_rss_mb": 645.1,
      "mem_peak_rss_mb": 645.5,
      "mem_mps_driver_mb": 1246.1,
      "mem_mps_alloc_mb": 5.3
    },
    {
      "epoch": 3,
      "train_kl": 0.027414954823861318,
      "train_reg": 0.008269132081785337,
      "val_kl": 0.036660416185128636,
      "best_val_kl": 0.03662052726125033,
      "best_epoch": 2,
      "epoch_sec": 0.12621116638183594,
      "ms_per_step": 9.708551260141226,
      "steps": 13,
      "delta_rms_val": 0.022949567064642906,
      "mem_rss_mb": 646.5,
      "mem_peak_rss_mb": 646.5,
      "mem_mps_driver_mb": 1246.1,
      "mem_mps_alloc_mb": 5.3
    },
    {
      "epoch": 4,
      "train_kl": 0.02738828659287963,
      "train_reg": 0.009438312606922395,
      "val_kl": 0.036863583147331624,
      "best_val_kl": 0.03662052726125033,
      "best_epoch": 2,
      "epoch_sec": 0.11814308166503906,
      "ms_per_step": 9.08792935884916,
      "steps": 13,
      "delta_rms_val": 0.021503498777747154,
      "mem_rss_mb": 647.1,
      "mem_peak_rss_mb": 647.1,
      "mem_mps_driver_mb": 1246.1,
      "mem_mps_alloc_mb": 5.3
    },
    {
      "epoch": 5,
      "train_kl": 0.027354268475643775,
      "train_reg": 0.00864766214679942,
      "val_kl": 0.03651454993509927,
      "best_val_kl": 0.03651454993509927,
      "best_epoch": 5,
      "epoch_sec": 0.1171879768371582,
      "ms_per_step": 9.014459756704477,
      "steps": 13,
      "delta_rms_val": 0.027539849281311035,
      "mem_rss_mb": 648.1,
      "mem_peak_rss_mb": 648.1,
      "mem_mps_driver_mb": 1246.1,
      "mem_mps_alloc_mb": 5.3
    },
    {
      "epoch": 6,
      "train_kl": 0.027248238030188107,
      "train_reg": 0.010588419072835023,
      "val_kl": 0.03671325418635381,
      "best_val_kl": 0.03651454993509927,
      "best_epoch": 5,
      "epoch_sec": 0.11878204345703125,
      "ms_per_step": 9.13708026592548,
      "steps": 13,
      "delta_rms_val": 0.025914035737514496,
      "mem_rss_mb": 648.2,
      "mem_peak_rss_mb": 648.2,
      "mem_mps_driver_mb": 1246.1,
      "mem_mps_alloc_mb": 5.3
    },
    {
      "epoch": 7,
      "train_kl": 0.02725811758154838,
      "train_reg": 0.010894892723365827,
      "val_kl": 0.03684309235581345,
      "best_val_kl": 0.03651454993509927,
      "best_epoch": 5,
      "epoch_sec": 0.11788320541381836,
      "ms_per_step": 9.067938877986027,
      "steps": 13,
      "delta_rms_val": 0.025632034987211227,
      "mem_rss_mb": 648.6,
      "mem_peak_rss_mb": 648.6,
      "mem_mps_driver_mb": 1246.1,
      "mem_mps_alloc_mb": 5.3
    },
    {
      "epoch": 8,
      "train_kl": 0.027357661724634885,
      "train_reg": 0.009778580199533453,
      "val_kl": 0.036867019346938805,
      "best_val_kl": 0.03651454993509927,
      "best_epoch": 5,
      "epoch_sec": 0.1188058853149414,
      "ms_per_step": 9.138914254995493,
      "steps": 13,
      "delta_rms_val": 0.026109082624316216,
      "mem_rss_mb": 649.2,
      "mem_peak_rss_mb": 649.2,
      "mem_mps_driver_mb": 1246.1,
      "mem_mps_alloc_mb": 5.3
    },
    {
      "epoch": 9,
      "train_kl": 0.02721854591782863,
      "train_reg": 0.011205822030061362,
      "val_kl": 0.036693350183809564,
      "best_val_kl": 0.03651454993509927,
      "best_epoch": 5,
      "epoch_sec": 0.11944389343261719,
      "ms_per_step": 9.187991802509014,
      "steps": 13,
      "delta_rms_val": 0.023658692836761475,
      "mem_rss_mb": 649.3,
      "mem_peak_rss_mb": 649.3,
      "mem_mps_driver_mb": 1246.1,
      "mem_mps_alloc_mb": 5.3
    },
    {
      "epoch": 10,
      "train_kl": 0.02730686835038731,
      "train_reg": 0.009565834960807635,
      "val_kl": 0.0369267361803492,
      "best_val_kl": 0.03651454993509927,
      "best_epoch": 5,
      "epoch_sec": 0.12033796310424805,
      "ms_per_step": 9.256766392634464,
      "steps": 13,
      "delta_rms_val": 0.027746587991714478,
      "mem_rss_mb": 649.4,
      "mem_peak_rss_mb": 649.4,
      "mem_mps_driver_mb": 1246.1,
      "mem_mps_alloc_mb": 5.3
    },
    {
      "epoch": 11,
      "train_kl": 0.027201322177011666,
      "train_reg": 0.01218423107067035,
      "val_kl": 0.036709257698228484,
      "best_val_kl": 0.03651454993509927,
      "best_epoch": 5,
      "epoch_sec": 0.11823725700378418,
      "ms_per_step": 9.095173615675707,
      "steps": 13,
      "delta_rms_val": 0.025056393817067146,
      "mem_rss_mb": 649.5,
      "mem_peak_rss_mb": 649.5,
      "mem_mps_driver_mb": 1246.1,
      "mem_mps_alloc_mb": 5.3
    },
    {
      "epoch": 12,
      "train_kl": 0.027094759161297093,
      "train_reg": 0.012259894602895907,
      "val_kl": 0.0365859843030117,
      "best_val_kl": 0.03651454993509927,
      "best_epoch": 5,
      "epoch_sec": 0.11942219734191895,
      "ms_per_step": 9.186322872455303,
      "steps": 13,
      "delta_rms_val": 0.022880760952830315,
      "mem_rss_mb": 649.7,
      "mem_peak_rss_mb": 649.7,
      "mem_mps_driver_mb": 1246.1,
      "mem_mps_alloc_mb": 5.3
    },
    {
      "epoch": 13,
      "train_kl": 0.027225471041984913,
      "train_reg": 0.009811040436500008,
      "val_kl": 0.03641398837519606,
      "best_val_kl": 0.03641398837519606,
      "best_epoch": 13,
      "epoch_sec": 0.11959409713745117,
      "ms_per_step": 9.19954593365009,
      "steps": 13,
      "delta_rms_val": 0.031062867492437363,
      "mem_rss_mb": 649.8,
      "mem_peak_rss_mb": 649.8,
      "mem_mps_driver_mb": 1246.1,
      "mem_mps_alloc_mb": 5.3
    },
    {
      "epoch": 14,
      "train_kl": 0.02716967403098585,
      "train_reg": 0.011022923949596463,
      "val_kl": 0.03658724664219586,
      "best_val_kl": 0.03641398837519606,
      "best_epoch": 13,
      "epoch_sec": 0.1201169490814209,
      "ms_per_step": 9.239765313955454,
      "steps": 13,
      "delta_rms_val": 0.027385316789150238,
      "mem_rss_mb": 649.9,
      "mem_peak_rss_mb": 649.9,
      "mem_mps_driver_mb": 1246.1,
      "mem_mps_alloc_mb": 5.3
    },
    {
      "epoch": 15,
      "train_kl": 0.02713084336769075,
      "train_reg": 0.01180620034702227,
      "val_kl": 0.03653453192593707,
      "best_val_kl": 0.03641398837519606,
      "best_epoch": 13,
      "epoch_sec": 0.11966109275817871,
      "ms_per_step": 9.204699442936825,
      "steps": 13,
      "delta_rms_val": 0.027010641992092133,
      "mem_rss_mb": 650.0,
      "mem_peak_rss_mb": 650.0,
      "mem_mps_driver_mb": 1246.1,
      "mem_mps_alloc_mb": 5.3
    },
    {
      "epoch": 16,
      "train_kl": 0.027069592686270936,
      "train_reg": 0.013083564061147695,
      "val_kl": 0.03644974734645761,
      "best_val_kl": 0.03641398837519606,
      "best_epoch": 13,
      "epoch_sec": 0.11904406547546387,
      "ms_per_step": 9.157235805804913,
      "steps": 13,
      "delta_rms_val": 0.02364414930343628,
      "mem_rss_mb": 650.1,
      "mem_peak_rss_mb": 650.1,
      "mem_mps_driver_mb": 1246.1,
      "mem_mps_alloc_mb": 5.3
    },
    {
      "epoch": 17,
      "train_kl": 0.02718382514898834,
      "train_reg": 0.011188553648711472,
      "val_kl": 0.03651109561554212,
      "best_val_kl": 0.03641398837519606,
      "best_epoch": 13,
      "epoch_sec": 0.11854887008666992,
      "ms_per_step": 9.119143852820763,
      "steps": 13,
      "delta_rms_val": 0.023785129189491272,
      "mem_rss_mb": 650.3,
      "mem_peak_rss_mb": 650.3,
      "mem_mps_driver_mb": 1198.1,
      "mem_mps_alloc_mb": 5.3
    },
    {
      "epoch": 18,
      "train_kl": 0.027120066470937187,
      "train_reg": 0.011140718351425289,
      "val_kl": 0.03654618035338912,
      "best_val_kl": 0.03641398837519606,
      "best_epoch": 13,
      "epoch_sec": 0.1181027889251709,
      "ms_per_step": 9.084829917320839,
      "steps": 13,
      "delta_rms_val": 0.027835125103592873,
      "mem_rss_mb": 650.4,
      "mem_peak_rss_mb": 650.4,
      "mem_mps_driver_mb": 1198.1,
      "mem_mps_alloc_mb": 5.3
    },
    {
      "epoch": 19,
      "train_kl": 0.027037130650655116,
      "train_reg": 0.013781118799563747,
      "val_kl": 0.03635899214681751,
      "best_val_kl": 0.03635899214681751,
      "best_epoch": 19,
      "epoch_sec": 0.11855387687683105,
      "ms_per_step": 9.119528990525465,
      "steps": 13,
      "delta_rms_val": 0.025907078757882118,
      "mem_rss_mb": 650.8,
      "mem_peak_rss_mb": 650.8,
      "mem_mps_driver_mb": 1198.1,
      "mem_mps_alloc_mb": 5.3
    },
    {
      "epoch": 20,
      "train_kl": 0.027110166907658845,
      "train_reg": 0.011596704694607638,
      "val_kl": 0.03647506286491079,
      "best_val_kl": 0.03635899214681751,
      "best_epoch": 19,
      "epoch_sec": 0.11914491653442383,
      "ms_per_step": 9.164993579571064,
      "steps": 13,
      "delta_rms_val": 0.02792206034064293,
      "mem_rss_mb": 650.9,
      "mem_peak_rss_mb": 650.9,
      "mem_mps_driver_mb": 1198.1,
      "mem_mps_alloc_mb": 5.3
    },
    {
      "epoch": 21,
      "train_kl": 0.02707078705698614,
      "train_reg": 0.01239283835060526,
      "val_kl": 0.036541519656323164,
      "best_val_kl": 0.03635899214681751,
      "best_epoch": 19,
      "epoch_sec": 0.11828422546386719,
      "ms_per_step": 9.09878657414363,
      "steps": 13,
      "delta_rms_val": 0.028209779411554337,
      "mem_rss_mb": 651.1,
      "mem_peak_rss_mb": 651.1,
      "mem_mps_driver_mb": 1178.1,
      "mem_mps_alloc_mb": 5.3
    },
    {
      "epoch": 22,
      "train_kl": 0.027093576813525613,
      "train_reg": 0.011141154403659759,
      "val_kl": 0.03646160559884035,
      "best_val_kl": 0.03635899214681751,
      "best_epoch": 19,
      "epoch_sec": 0.11919498443603516,
      "ms_per_step": 9.16884495661809,
      "steps": 13,
      "delta_rms_val": 0.026845797896385193,
      "mem_rss_mb": 651.2,
      "mem_peak_rss_mb": 651.2,
      "mem_mps_driver_mb": 1178.1,
      "mem_mps_alloc_mb": 5.3
    },
    {
      "epoch": 23,
      "train_kl": 0.027018527232120598,
      "train_reg": 0.014180396856470644,
      "val_kl": 0.03661917929781835,
      "best_val_kl": 0.03635899214681751,
      "best_epoch": 19,
      "epoch_sec": 0.1190340518951416,
      "ms_per_step": 9.156465530395508,
      "steps": 13,
      "delta_rms_val": 0.024688061326742172,
      "mem_rss_mb": 651.5,
      "mem_peak_rss_mb": 651.5,
      "mem_mps_driver_mb": 1178.1,
      "mem_mps_alloc_mb": 5.3
    },
    {
      "epoch": 24,
      "train_kl": 0.02712878603301248,
      "train_reg": 0.010871032891446681,
      "val_kl": 0.03637104193495926,
      "best_val_kl": 0.03635899214681751,
      "best_epoch": 19,
      "epoch_sec": 0.11835074424743652,
      "ms_per_step": 9.103903403648964,
      "steps": 13,
      "delta_rms_val": 0.023943375796079636,
      "mem_rss_mb": 651.7,
      "mem_peak_rss_mb": 651.7,
      "mem_mps_driver_mb": 1178.1,
      "mem_mps_alloc_mb": 5.3
    },
    {
      "epoch": 25,
      "train_kl": 0.027010141661757952,
      "train_reg": 0.012745068448800174,
      "val_kl": 0.03636287795491496,
      "best_val_kl": 0.03635899214681751,
      "best_epoch": 19,
      "epoch_sec": 0.11992096900939941,
      "ms_per_step": 9.224689923799955,
      "steps": 13,
      "delta_rms_val": 0.028553256765007973,
      "mem_rss_mb": 651.8,
      "mem_peak_rss_mb": 651.8,
      "mem_mps_driver_mb": 1178.1,
      "mem_mps_alloc_mb": 5.3
    },
    {
      "epoch": 26,
      "train_kl": 0.027015311772104113,
      "train_reg": 0.012832156494913007,
      "val_kl": 0.036416400130058764,
      "best_val_kl": 0.03635899214681751,
      "best_epoch": 19,
      "epoch_sec": 0.1198418140411377,
      "ms_per_step": 9.218601080087515,
      "steps": 13,
      "delta_rms_val": 0.024971287697553635,
      "mem_rss_mb": 651.9,
      "mem_peak_rss_mb": 651.9,
      "mem_mps_driver_mb": 1178.1,
      "mem_mps_alloc_mb": 5.3
    },
    {
      "epoch": 27,
      "train_kl": 0.027064495218533397,
      "train_reg": 0.011994819916789023,
      "val_kl": 0.03628105130163378,
      "best_val_kl": 0.03628105130163378,
      "best_epoch": 27,
      "epoch_sec": 0.11979508399963379,
      "ms_per_step": 9.215006461510292,
      "steps": 13,
      "delta_rms_val": 0.02770351432263851,
      "mem_rss_mb": 652.0,
      "mem_peak_rss_mb": 652.0,
      "mem_mps_driver_mb": 1178.1,
      "mem_mps_alloc_mb": 5.3
    },
    {
      "epoch": 28,
      "train_kl": 0.02704148797703143,
      "train_reg": 0.012845613899850259,
      "val_kl": 0.036473404510753045,
      "best_val_kl": 0.03628105130163378,
      "best_epoch": 27,
      "epoch_sec": 0.11928725242614746,
      "ms_per_step": 9.175942494319035,
      "steps": 13,
      "delta_rms_val": 0.026377718895673752,
      "mem_rss_mb": 652.2,
      "mem_peak_rss_mb": 652.2,
      "mem_mps_driver_mb": 1178.1,
      "mem_mps_alloc_mb": 5.3
    },
    {
      "epoch": 29,
      "train_kl": 0.027078816263778532,
      "train_reg": 0.01208086617650455,
      "val_kl": 0.03647387034177595,
      "best_val_kl": 0.03628105130163378,
      "best_epoch": 27,
      "epoch_sec": 0.1209859848022461,
      "ms_per_step": 9.306614215557392,
      "steps": 13,
      "delta_rms_val": 0.030183760449290276,
      "mem_rss_mb": 652.3,
      "mem_peak_rss_mb": 652.3,
      "mem_mps_driver_mb": 1178.1,
      "mem_mps_alloc_mb": 5.3
    },
    {
      "epoch": 30,
      "train_kl": 0.02703718220085056,
      "train_reg": 0.013354322813615687,
      "val_kl": 0.03652160609761416,
      "best_val_kl": 0.03628105130163378,
      "best_epoch": 27,
      "epoch_sec": 0.12006092071533203,
      "ms_per_step": 9.235455439640926,
      "steps": 13,
      "delta_rms_val": 0.02803477831184864,
      "mem_rss_mb": 652.5,
      "mem_peak_rss_mb": 652.5,
      "mem_mps_driver_mb": 1178.1,
      "mem_mps_alloc_mb": 5.3
    },
    {
      "epoch": 31,
      "train_kl": 0.02701156675198224,
      "train_reg": 0.013546415356082668,
      "val_kl": 0.036450460568551404,
      "best_val_kl": 0.03628105130163378,
      "best_epoch": 27,
      "epoch_sec": 0.12090492248535156,
      "ms_per_step": 9.30037865271935,
      "steps": 13,
      "delta_rms_val": 0.032533951103687286,
      "mem_rss_mb": 652.7,
      "mem_peak_rss_mb": 652.7,
      "mem_mps_driver_mb": 1164.1,
      "mem_mps_alloc_mb": 5.3
    },
    {
      "epoch": 32,
      "train_kl": 0.026994728223726283,
      "train_reg": 0.013615852395887782,
      "val_kl": 0.036476660243371435,
      "best_val_kl": 0.03628105130163378,
      "best_epoch": 27,
      "epoch_sec": 0.11965203285217285,
      "ms_per_step": 9.20400252709022,
      "steps": 13,
      "delta_rms_val": 0.030201375484466553,
      "mem_rss_mb": 652.9,
      "mem_peak_rss_mb": 652.9,
      "mem_mps_driver_mb": 1162.1,
      "mem_mps_alloc_mb": 5.3
    },
    {
      "epoch": 33,
      "train_kl": 0.026941446626412804,
      "train_reg": 0.013210030487566107,
      "val_kl": 0.0363727484962984,
      "best_val_kl": 0.03628105130163378,
      "best_epoch": 27,
      "epoch_sec": 0.11928701400756836,
      "ms_per_step": 9.175924154428335,
      "steps": 13,
      "delta_rms_val": 0.02942812815308571,
      "mem_rss_mb": 653.0,
      "mem_peak_rss_mb": 653.0,
      "mem_mps_driver_mb": 1160.1,
      "mem_mps_alloc_mb": 5.3
    },
    {
      "epoch": 34,
      "train_kl": 0.026894213824939818,
      "train_reg": 0.014339492935920016,
      "val_kl": 0.036310957240317035,
      "best_val_kl": 0.03628105130163378,
      "best_epoch": 27,
      "epoch_sec": 0.1189570426940918,
      "ms_per_step": 9.15054174569937,
      "steps": 13,
      "delta_rms_val": 0.031416427344083786,
      "mem_rss_mb": 653.1,
      "mem_peak_rss_mb": 653.1,
      "mem_mps_driver_mb": 1150.1,
      "mem_mps_alloc_mb": 5.3
    },
    {
      "epoch": 35,
      "train_kl": 0.026867832534593253,
      "train_reg": 0.01461165947303985,
      "val_kl": 0.036574249604778376,
      "best_val_kl": 0.03628105130163378,
      "best_epoch": 27,
      "epoch_sec": 0.11963915824890137,
      "ms_per_step": 9.203012172992413,
      "steps": 13,
      "delta_rms_val": 0.029158689081668854,
      "mem_rss_mb": 653.2,
      "mem_peak_rss_mb": 653.2,
      "mem_mps_driver_mb": 1114.1,
      "mem_mps_alloc_mb": 5.3
    },
    {
      "epoch": 36,
      "train_kl": 0.026922605190550435,
      "train_reg": 0.013253015442013768,
      "val_kl": 0.03659902819230886,
      "best_val_kl": 0.03628105130163378,
      "best_epoch": 27,
      "epoch_sec": 0.12007784843444824,
      "ms_per_step": 9.236757571880634,
      "steps": 13,
      "delta_rms_val": 0.029232988134026527,
      "mem_rss_mb": 653.4,
      "mem_peak_rss_mb": 653.4,
      "mem_mps_driver_mb": 1114.1,
      "mem_mps_alloc_mb": 5.3
    },
    {
      "epoch": 37,
      "train_kl": 0.026867967226430357,
      "train_reg": 0.014305369063262696,
      "val_kl": 0.036257534442799486,
      "best_val_kl": 0.036257534442799486,
      "best_epoch": 37,
      "epoch_sec": 0.11994004249572754,
      "ms_per_step": 9.226157115055965,
      "steps": 13,
      "delta_rms_val": 0.02901296690106392,
      "mem_rss_mb": 653.5,
      "mem_peak_rss_mb": 653.5,
      "mem_mps_driver_mb": 1114.1,
      "mem_mps_alloc_mb": 5.3
    },
    {
      "epoch": 38,
      "train_kl": 0.026935985585677485,
      "train_reg": 0.013851599712327897,
      "val_kl": 0.036454342845658,
      "best_val_kl": 0.036257534442799486,
      "best_epoch": 37,
      "epoch_sec": 0.11964702606201172,
      "ms_per_step": 9.203617389385517,
      "steps": 13,
      "delta_rms_val": 0.029740093275904655,
      "mem_rss_mb": 653.6,
      "mem_peak_rss_mb": 653.6,
      "mem_mps_driver_mb": 1114.1,
      "mem_mps_alloc_mb": 5.3
    },
    {
      "epoch": 39,
      "train_kl": 0.026996321168397012,
      "train_reg": 0.012495669036690766,
      "val_kl": 0.03644114578955358,
      "best_val_kl": 0.036257534442799486,
      "best_epoch": 37,
      "epoch_sec": 0.12020111083984375,
      "ms_per_step": 9.246239295372597,
      "steps": 13,
      "delta_rms_val": 0.030841762199997902,
      "mem_rss_mb": 653.8,
      "mem_peak_rss_mb": 653.8,
      "mem_mps_driver_mb": 1114.1,
      "mem_mps_alloc_mb": 5.3
    },
    {
      "epoch": 40,
      "train_kl": 0.02695353843262897,
      "train_reg": 0.014680856345906127,
      "val_kl": 0.03656589962540151,
      "best_val_kl": 0.036257534442799486,
      "best_epoch": 37,
      "epoch_sec": 0.12004804611206055,
      "ms_per_step": 9.23446508554312,
      "steps": 13,
      "delta_rms_val": 0.0318080335855484,
      "mem_rss_mb": 653.9,
      "mem_peak_rss_mb": 653.9,
      "mem_mps_driver_mb": 1114.1,
      "mem_mps_alloc_mb": 5.3
    },
    {
      "epoch": 41,
      "train_kl": 0.02691577874836702,
      "train_reg": 0.014445127443281558,
      "val_kl": 0.036338897837393205,
      "best_val_kl": 0.036257534442799486,
      "best_epoch": 37,
      "epoch_sec": 0.11927103996276855,
      "ms_per_step": 9.174695381751427,
      "steps": 13,
      "delta_rms_val": 0.02849983610212803,
      "mem_rss_mb": 654.0,
      "mem_peak_rss_mb": 654.0,
      "mem_mps_driver_mb": 1114.1,
      "mem_mps_alloc_mb": 5.3
    },
    {
      "epoch": 42,
      "train_kl": 0.02708695183090636,
      "train_reg": 0.012023494635596928,
      "val_kl": 0.036658606078084716,
      "best_val_kl": 0.036257534442799486,
      "best_epoch": 37,
      "epoch_sec": 0.11922121047973633,
      "ms_per_step": 9.170862344595102,
      "steps": 13,
      "delta_rms_val": 0.02712887153029442,
      "mem_rss_mb": 654.2,
      "mem_peak_rss_mb": 654.2,
      "mem_mps_driver_mb": 1114.1,
      "mem_mps_alloc_mb": 5.3
    },
    {
      "epoch": 43,
      "train_kl": 0.027038201137876423,
      "train_reg": 0.01300089274976903,
      "val_kl": 0.03662621406654838,
      "best_val_kl": 0.036257534442799486,
      "best_epoch": 37,
      "epoch_sec": 0.11997509002685547,
      "ms_per_step": 9.228853078988882,
      "steps": 13,
      "delta_rms_val": 0.02864784561097622,
      "mem_rss_mb": 654.3,
      "mem_peak_rss_mb": 654.3,
      "mem_mps_driver_mb": 1114.1,
      "mem_mps_alloc_mb": 5.3
    },
    {
      "epoch": 44,
      "train_kl": 0.02693114294399945,
      "train_reg": 0.014150239490524002,
      "val_kl": 0.03665803298175213,
      "best_val_kl": 0.036257534442799486,
      "best_epoch": 37,
      "epoch_sec": 0.11872220039367676,
      "ms_per_step": 9.13247695335975,
      "steps": 13,
      "delta_rms_val": 0.028629126027226448,
      "mem_rss_mb": 654.5,
      "mem_peak_rss_mb": 654.5,
      "mem_mps_driver_mb": 1114.1,
      "mem_mps_alloc_mb": 5.3
    },
    {
      "epoch": 45,
      "train_kl": 0.027076281525701722,
      "train_reg": 0.011513480193534806,
      "val_kl": 0.036478167921632845,
      "best_val_kl": 0.036257534442799486,
      "best_epoch": 37,
      "epoch_sec": 0.11870908737182617,
      "ms_per_step": 9.131468259371244,
      "steps": 13,
      "delta_rms_val": 0.03286619484424591,
      "mem_rss_mb": 654.6,
      "mem_peak_rss_mb": 654.6,
      "mem_mps_driver_mb": 1114.1,
      "mem_mps_alloc_mb": 5.3
    },
    {
      "epoch": 46,
      "train_kl": 0.02694423779638242,
      "train_reg": 0.015101799156115894,
      "val_kl": 0.03668239200834872,
      "best_val_kl": 0.036257534442799486,
      "best_epoch": 37,
      "epoch_sec": 0.12060117721557617,
      "ms_per_step": 9.277013631967398,
      "steps": 13,
      "delta_rms_val": 0.028503628447651863,
      "mem_rss_mb": 654.7,
      "mem_peak_rss_mb": 654.7,
      "mem_mps_driver_mb": 1114.1,
      "mem_mps_alloc_mb": 5.3
    },
    {
      "epoch": 47,
      "train_kl": 0.027065798955280527,
      "train_reg": 0.011663231012435396,
      "val_kl": 0.03644989815580902,
      "best_val_kl": 0.036257534442799486,
      "best_epoch": 37,
      "epoch_sec": 0.11889910697937012,
      "ms_per_step": 9.14608515225924,
      "steps": 13,
      "delta_rms_val": 0.028202524408698082,
      "mem_rss_mb": 654.9,
      "mem_peak_rss_mb": 654.9,
      "mem_mps_driver_mb": 1114.1,
      "mem_mps_alloc_mb": 5.3
    },
    {
      "epoch": 48,
      "train_kl": 0.026886017416715407,
      "train_reg": 0.014067859015601552,
      "val_kl": 0.03643997944935601,
      "best_val_kl": 0.036257534442799486,
      "best_epoch": 37,
      "epoch_sec": 0.1200110912322998,
      "ms_per_step": 9.2316224024846,
      "steps": 13,
      "delta_rms_val": 0.02917298674583435,
      "mem_rss_mb": 655.0,
      "mem_peak_rss_mb": 655.0,
      "mem_mps_driver_mb": 1114.1,
      "mem_mps_alloc_mb": 5.3
    },
    {
      "epoch": 49,
      "train_kl": 0.02682408314657685,
      "train_reg": 0.014462700879277654,
      "val_kl": 0.03636721025558995,
      "best_val_kl": 0.036257534442799486,
      "best_epoch": 37,
      "epoch_sec": 0.12038111686706543,
      "ms_per_step": 9.260085912851187,
      "steps": 13,
      "delta_rms_val": 0.030652966350317,
      "mem_rss_mb": 655.1,
      "mem_peak_rss_mb": 655.1,
      "mem_mps_driver_mb": 1114.1,
      "mem_mps_alloc_mb": 5.3
    },
    {
      "epoch": 50,
      "train_kl": 0.026828414315773375,
      "train_reg": 0.0145063605357721,
      "val_kl": 0.03664897326542543,
      "best_val_kl": 0.036257534442799486,
      "best_epoch": 37,
      "epoch_sec": 0.1197512149810791,
      "ms_per_step": 9.21163192162147,
      "steps": 13,
      "delta_rms_val": 0.029714830219745636,
      "mem_rss_mb": 655.2,
      "mem_peak_rss_mb": 655.2,
      "mem_mps_driver_mb": 1114.1,
      "mem_mps_alloc_mb": 5.3
    },
    {
      "epoch": 51,
      "train_kl": 0.02683430564189533,
      "train_reg": 0.0147463206201634,
      "val_kl": 0.03646359410366088,
      "best_val_kl": 0.036257534442799486,
      "best_epoch": 37,
      "epoch_sec": 0.11907696723937988,
      "ms_per_step": 9.159766710721529,
      "steps": 13,
      "delta_rms_val": 0.029812786728143692,
      "mem_rss_mb": 655.4,
      "mem_peak_rss_mb": 655.4,
      "mem_mps_driver_mb": 1114.1,
      "mem_mps_alloc_mb": 5.3
    },
    {
      "epoch": 52,
      "train_kl": 0.026820843822937934,
      "train_reg": 0.015634095010717795,
      "val_kl": 0.0364974374273216,
      "best_val_kl": 0.036257534442799486,
      "best_epoch": 37,
      "epoch_sec": 0.11863398551940918,
      "ms_per_step": 9.125691193800707,
      "steps": 13,
      "delta_rms_val": 0.026860130950808525,
      "mem_rss_mb": 655.5,
      "mem_peak_rss_mb": 655.5,
      "mem_mps_driver_mb": 1114.1,
      "mem_mps_alloc_mb": 5.3
    },
    {
      "epoch": 53,
      "train_kl": 0.026946419646506573,
      "train_reg": 0.013141807057690769,
      "val_kl": 0.036386266788956824,
      "best_val_kl": 0.036257534442799486,
      "best_epoch": 37,
      "epoch_sec": 0.11919498443603516,
      "ms_per_step": 9.16884495661809,
      "steps": 13,
      "delta_rms_val": 0.030054597184062004,
      "mem_rss_mb": 655.7,
      "mem_peak_rss_mb": 655.7,
      "mem_mps_driver_mb": 1114.1,
      "mem_mps_alloc_mb": 5.3
    },
    {
      "epoch": 54,
      "train_kl": 0.026872383524473947,
      "train_reg": 0.015396784259027364,
      "val_kl": 0.036408234381841174,
      "best_val_kl": 0.036257534442799486,
      "best_epoch": 37,
      "epoch_sec": 0.12029600143432617,
      "ms_per_step": 9.253538571871244,
      "steps": 13,
      "delta_rms_val": 0.030740201473236084,
      "mem_rss_mb": 655.8,
      "mem_peak_rss_mb": 655.8,
      "mem_mps_driver_mb": 1114.1,
      "mem_mps_alloc_mb": 5.3
    },
    {
      "epoch": 55,
      "train_kl": 0.026786369064896315,
      "train_reg": 0.01514799613919751,
      "val_kl": 0.036470301319757446,
      "best_val_kl": 0.036257534442799486,
      "best_epoch": 37,
      "epoch_sec": 0.1203150749206543,
      "ms_per_step": 9.255005763127254,
      "steps": 13,
      "delta_rms_val": 0.02901078201830387,
      "mem_rss_mb": 656.0,
      "mem_peak_rss_mb": 656.0,
      "mem_mps_driver_mb": 1114.1,
      "mem_mps_alloc_mb": 5.3
    },
    {
      "epoch": 56,
      "train_kl": 0.026816425353175688,
      "train_reg": 0.014388455674084581,
      "val_kl": 0.036445423074923655,
      "best_val_kl": 0.036257534442799486,
      "best_epoch": 37,
      "epoch_sec": 0.11892390251159668,
      "ms_per_step": 9.147992500892052,
      "steps": 13,
      "delta_rms_val": 0.03133479133248329,
      "mem_rss_mb": 656.1,
      "mem_peak_rss_mb": 656.1,
      "mem_mps_driver_mb": 1114.1,
      "mem_mps_alloc_mb": 5.3
    },
    {
      "epoch": 57,
      "train_kl": 0.02682089966277076,
      "train_reg": 0.015411496836018097,
      "val_kl": 0.03633575366481675,
      "best_val_kl": 0.036257534442799486,
      "best_epoch": 37,
      "epoch_sec": 0.1193079948425293,
      "ms_per_step": 9.177538064809946,
      "steps": 13,
      "delta_rms_val": 0.029547424986958504,
      "mem_rss_mb": 656.2,
      "mem_peak_rss_mb": 656.2,
      "mem_mps_driver_mb": 1114.1,
      "mem_mps_alloc_mb": 5.3
    },
    {
      "epoch": 58,
      "train_kl": 0.02683691615461243,
      "train_reg": 0.015631904304903976,
      "val_kl": 0.036378785462347185,
      "best_val_kl": 0.036257534442799486,
      "best_epoch": 37,
      "epoch_sec": 0.1201179027557373,
      "ms_per_step": 9.239838673518253,
      "steps": 13,
      "delta_rms_val": 0.028672095388174057,
      "mem_rss_mb": 656.4,
      "mem_peak_rss_mb": 656.4,
      "mem_mps_driver_mb": 1114.1,
      "mem_mps_alloc_mb": 5.3
    },
    {
      "epoch": 59,
      "train_kl": 0.026814618492008325,
      "train_reg": 0.014850416488994551,
      "val_kl": 0.03660788627321603,
      "best_val_kl": 0.036257534442799486,
      "best_epoch": 37,
      "epoch_sec": 0.12029576301574707,
      "ms_per_step": 9.253520231980543,
      "steps": 13,
      "delta_rms_val": 0.030733108520507812,
      "mem_rss_mb": 656.6,
      "mem_peak_rss_mb": 656.6,
      "mem_mps_driver_mb": 1114.1,
      "mem_mps_alloc_mb": 5.3
    },
    {
      "epoch": 60,
      "train_kl": 0.026749790763320264,
      "train_reg": 0.015733842237089058,
      "val_kl": 0.03641358802459067,
      "best_val_kl": 0.036257534442799486,
      "best_epoch": 37,
      "epoch_sec": 0.12023496627807617,
      "ms_per_step": 9.248843559852013,
      "steps": 13,
      "delta_rms_val": 0.029934989288449287,
      "mem_rss_mb": 656.7,
      "mem_peak_rss_mb": 656.7,
      "mem_mps_driver_mb": 1114.1,
      "mem_mps_alloc_mb": 5.3
    },
    {
      "epoch": 61,
      "train_kl": 0.02672677138701489,
      "train_reg": 0.01629066114777274,
      "val_kl": 0.036607402435190894,
      "best_val_kl": 0.036257534442799486,
      "best_epoch": 37,
      "epoch_sec": 0.12026000022888184,
      "ms_per_step": 9.250769248375526,
      "steps": 13,
      "delta_rms_val": 0.029439011588692665,
      "mem_rss_mb": 656.8,
      "mem_peak_rss_mb": 656.8,
      "mem_mps_driver_mb": 1104.1,
      "mem_mps_alloc_mb": 5.3
    },
    {
      "epoch": 62,
      "train_kl": 0.026772903287384103,
      "train_reg": 0.014991790358794091,
      "val_kl": 0.03676407513205364,
      "best_val_kl": 0.036257534442799486,
      "best_epoch": 37,
      "epoch_sec": 0.11875510215759277,
      "ms_per_step": 9.135007858276367,
      "steps": 13,
      "delta_rms_val": 0.03469732403755188,
      "mem_rss_mb": 656.9,
      "mem_peak_rss_mb": 656.9,
      "mem_mps_driver_mb": 1104.1,
      "mem_mps_alloc_mb": 5.3
    },
    {
      "epoch": 63,
      "train_kl": 0.026715747179429112,
      "train_reg": 0.01610358057660938,
      "val_kl": 0.0363971388336755,
      "best_val_kl": 0.036257534442799486,
      "best_epoch": 37,
      "epoch_sec": 0.12069201469421387,
      "ms_per_step": 9.284001130324144,
      "steps": 13,
      "delta_rms_val": 0.03349120542407036,
      "mem_rss_mb": 657.1,
      "mem_peak_rss_mb": 657.1,
      "mem_mps_driver_mb": 1104.1,
      "mem_mps_alloc_mb": 5.3
    },
    {
      "epoch": 64,
      "train_kl": 0.026732981840488407,
      "train_reg": 0.016004807470343007,
      "val_kl": 0.036417033097430086,
      "best_val_kl": 0.036257534442799486,
      "best_epoch": 37,
      "epoch_sec": 0.11988210678100586,
      "ms_per_step": 9.221700521615835,
      "steps": 13,
      "delta_rms_val": 0.032907746732234955,
      "mem_rss_mb": 657.2,
      "mem_peak_rss_mb": 657.2,
      "mem_mps_driver_mb": 1104.1,
      "mem_mps_alloc_mb": 5.3
    },
    {
      "epoch": 65,
      "train_kl": 0.026762682589156893,
      "train_reg": 0.0152195302450292,
      "val_kl": 0.036450862585006225,
      "best_val_kl": 0.036257534442799486,
      "best_epoch": 37,
      "epoch_sec": 0.11994695663452148,
      "ms_per_step": 9.226688971886269,
      "steps": 13,
      "delta_rms_val": 0.03196192532777786,
      "mem_rss_mb": 657.4,
      "mem_peak_rss_mb": 657.4,
      "mem_mps_driver_mb": 1104.1,
      "mem_mps_alloc_mb": 5.3
    },
    {
      "epoch": 66,
      "train_kl": 0.026778979049967143,
      "train_reg": 0.01626925131436371,
      "val_kl": 0.03659995340352975,
      "best_val_kl": 0.036257534442799486,
      "best_epoch": 37,
      "epoch_sec": 0.12040281295776367,
      "ms_per_step": 9.261754842904898,
      "steps": 13,
      "delta_rms_val": 0.030646590515971184,
      "mem_rss_mb": 657.6,
      "mem_peak_rss_mb": 657.6,
      "mem_mps_driver_mb": 1104.1,
      "mem_mps_alloc_mb": 5.3
    },
    {
      "epoch": 67,
      "train_kl": 0.026748216433268197,
      "train_reg": 0.01686385702053074,
      "val_kl": 0.03643072793505379,
      "best_val_kl": 0.036257534442799486,
      "best_epoch": 37,
      "epoch_sec": 0.12044382095336914,
      "ms_per_step": 9.264909304105318,
      "steps": 13,
      "delta_rms_val": 0.025345413014292717,
      "mem_rss_mb": 657.7,
      "mem_peak_rss_mb": 657.7,
      "mem_mps_driver_mb": 1104.1,
      "mem_mps_alloc_mb": 5.3
    }
  ],
  "duration_seconds": 14.255702018737793,
  "hardware": {
    "device": "mps",
    "gpu_count": 1,
    "peak_memory": "peak RSS 658 MB; peak mps_driver_allocated 1246 MB",
    "system_memory": {
      "total_gb": 16.0,
      "available_gb": 5.93,
      "used_gb": 6.62,
      "percent": 62.9
    },
    "epoch_sec_median": 0.11963915824890137,
    "epoch_sec_first": 0.4328038692474365,
    "steps_per_epoch": 13,
    "segments": 195
  },
  "model": {
    "name": "StackResidual[teacher_only](conv, enc_in=9)",
    "params_total": 47312,
    "params_trainable": 47312,
    "arch_hparams": {
      "model_type": "conv",
      "context": 6,
      "hidden": 64,
      "layers": 3,
      "dropout": 0.0,
      "model_input": "teacher_only",
      "in_ch": 16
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
  "run_id": "az_stack_teacher_only_s42",
  "arch": "stack_residual",
  "model_input": "teacher_only",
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
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_stack_teacher_only_s42/best_model.pt"
  ],
  "figures": [],
  "reports": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_stack_teacher_only_s42/metrics.json"
  ],
  "predictions": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_stack_teacher_only_s42/test_predictions.npz",
  "log": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_stack_teacher_only_s42/train.log"
}
```

## Notes / caveats

(none)

## Conclusion

StackResidual[teacher_only] conv (ctx 6, hidden 64, layers 3) 9f (no HiC) seed 42: best val(chr6) KL 0.03626 at epoch 37 (67/200 epochs, cap_binding=False); test(chr9) KL 0.03793, Sp 0.9314; reload_delta=0.00e+00

