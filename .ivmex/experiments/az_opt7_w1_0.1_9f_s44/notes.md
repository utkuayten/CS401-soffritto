# Run az_opt7_w1_0.1_9f_s44

- **created_at:** 2026-12-27T23:40:11+03:00
- **owner:** ml-trainer
- **status:** completed
- **objective:** Option 7 final: Soffritto + wasserstein {'variant': 'wasserstein', 'lam': 0.1} on 9f, seed 44 (+EMA 0.9999 arm)

## What was run

- model: `{"name": "SoffrittoBiLSTM(enc_in=9)", "params_total": 338448, "params_trainable": 338448, "params_graph": 0, "arch_hparams": {"hidden_dim": 64, "num_layers": 4}, "loss": {"variant": "wasserstein", "eps": 0.0, "lam": 0.1, "sinkhorn_tau": 0.1, "sinkhorn_iters": 40}, "graph": {"mode": "none", "K": 8, "kernel": "gauss", "tau": 0.5, "gate": 0.5, "layers": 1, "learn_gate": false, "topo_hic_col": null}, "ema": {"decay": 0.9999, "warmup_epochs": 1.0}, "topology_stats": null}`
- dataset: `{"name": "H1_genomic_hic.csv", "version_or_hash": "5caffa8f691bb129b04ca7b7a821901e25c4fcf3ffdd1ac4fb3a332f8fdcf4ab", "split": "train=[1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22] val=[6] test=[9]", "rows": 52770, "n_features": 9, "hic_col": null}`
- hyperparameters: `{"run_id": "az_opt7_w1_0.1_9f_s44", "cell": "H1", "data_csv": "/Users/ozgun/ivmeX/Default Project/transofritto/data/H1_genomic_hic.csv", "n_features": 9, "hic_col": null, "selected_cols": ["H3K27ac", "H3K27me3", "H3K36me3", "H3K4me1", "H3K4me3", "H3K9me3", "GC_content", "gene_density", "2-stage"], "arch": "soffritto_ext", "mode": "plain", "train_chroms": [1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22], "val_chroms": [6], "test_chroms": [9], "val_only": false, "arch_hparams": {"hidden_dim": 64, "num_layers": 4}, "batch_size": 32, "lr": 0.001, "weight_decay": 0.01, "grad_clip": 1.0, "lr_schedule": "constant", "epochs": 200, "patience": 30, "min_delta": 1e-05, "loss": {"variant": "wasserstein", "eps": 0.0, "lam": 0.1, "sinkhorn_tau": 0.1, "sinkhorn_iters": 40}, "graph": {"mode": "none", "K": 8, "kernel": "gauss", "tau": 0.5, "gate": 0.5, "layers": 1, "learn_gate": false, "topo_hic_col": null}, "ema": {"decay": 0.9999, "warmup_epochs": 1.0}, "tag": "wasserstein_l0.1", "seed": 44, "device": "mps", "log_every": 0, "max_chunks_per_epoch": null, "run_dir": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_opt7_w1_0.1_9f_s44", "exp_dir": "/Users/ozgun/ivmeX/Default Project/.ivmex/experiments/az_opt7_w1_0.1_9f_s44", "runs_root": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo", "exp_root": "/Users/ozgun/ivmeX/Default Project/.ivmex/experiments", "write_record": true, "objective": "Option 7 final: Soffritto + wasserstein {'variant': 'wasserstein', 'lam': 0.1} on 9f, seed 44 (+EMA 0.9999 arm)", "notes": "Option 7 HPO (val chr6 only) winner on 9f: {'variant': 'wasserstein', 'lam': 0.1}; final honest run 200 ep / patience 30, test chr9 once. Raw arm = primary; EMA arm (0.9999) tracked orthogonally.", "tags": ["opt7", "wasserstein"], "protocol": "honest Soffritto protocol: train chroms excl. val/test; scaler fit on train only; select/early-stop on val chr6 full-chrom KL (always the plain KL metric); test chr9 built+evaluated once at the end (final mode only) with the best-val checkpoint"}`
- seed: 44
- code: commit 9b0dbd5c17ccc92bdf2971f1a505744d9b79b5a8 branch hic-integration dirty=False
- command: `repo/transofritto/archzoo_hic/train_soffritto_ext.py --n_features 9 --seed 44 --epochs 200 --patience 30 --device mps --run_id az_opt7_w1_0.1_9f_s44 --runs_root '/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo' --variant wasserstein --eps 0.0 --lam 0.1 --sinkhorn_tau 0.1 --graph_mode none --K 8 --graph_kernel gauss --graph_tau 0.5 --gate 0.5 --graph_layers 1 --objective 'Option 7 final: Soffritto + wasserstein {'"'"'variant'"'"': '"'"'wasserstein'"'"', '"'"'lam'"'"': 0.1} on 9f, seed 44 (+EMA 0.9999 arm)' --notes 'Option 7 HPO (val chr6 only) winner on 9f: {'"'"'variant'"'"': '"'"'wasserstein'"'"', '"'"'lam'"'"': 0.1}; final honest run 200 ep / patience 30, test chr9 once. Raw arm = primary; EMA arm (0.9999) tracked orthogonally.' --ema_decay 0.9999 --tags opt7 wasserstein`
- duration: 2181.1307990550995 s
- hardware: `{"device": "mps", "gpu_count": 1, "peak_memory": "peak RSS 884 MB; peak mps_driver_allocated 173 MB", "system_memory": {"total_gb": 16.0, "available_gb": 4.32, "used_gb": 6.1, "percent": 73.0}, "epoch_sec_median": 45.91585087776184, "steps_per_epoch": 1484}`

## Eval protocol

honest Soffritto protocol: train chroms excl. val/test; scaler fit on train only; select/early-stop on val chr6 full-chrom KL (always the plain KL metric); test chr9 built+evaluated once at the end (final mode only) with the best-val checkpoint

## Training history

| epoch | train_kl | val_kl | epoch_sec | ms_per_step | mem_mps_driver_mb | mem_rss_mb |
|---|---|---|---|---|---|---|
| 1 | 0.09524 | 0.05317 | 43.49 | 29.3 | 172.7 | 714.8 |
| 2 | 0.05360 | 0.05040 | 52.77 | 35.56 | 172.7 | 448 |
| 3 | 0.04800 | 0.06544 | 51.45 | 34.67 | 172.7 | 481.2 |
| 4 | 0.04384 | 0.05425 | 51.2 | 34.5 | 172.7 | 495.7 |
| 5 | 0.04270 | 0.04286 | 51.07 | 34.41 | 172.7 | 520.7 |
| 6 | 0.04025 | 0.04344 | 51.81 | 34.91 | 172.7 | 534.2 |
| 7 | 0.03868 | 0.04210 | 52.75 | 35.54 | 172.7 | 540.5 |
| 8 | 0.03715 | 0.04370 | 52.78 | 35.57 | 172.7 | 530.4 |
| 9 | 0.03498 | 0.04705 | 53.32 | 35.93 | 172.7 | 537.9 |
| 10 | 0.03429 | 0.04149 | 53.67 | 36.17 | 172.7 | 551.3 |
| 11 | 0.03289 | 0.04393 | 53.86 | 36.29 | 172.7 | 568 |
| 12 | 0.03198 | 0.04076 | 62.08 | 41.83 | 172.7 | 372 |
| 13 | 0.03033 | 0.04424 | 69.46 | 46.8 | 172.7 | 418.1 |
| 14 | 0.03011 | 0.05321 | 68.99 | 46.49 | 172.7 | 449.8 |
| 15 | 0.02927 | 0.04865 | 68.41 | 46.1 | 172.7 | 465.7 |
| 16 | 0.02724 | 0.04606 | 68.48 | 46.14 | 172.7 | 428.9 |
| 17 | 0.02769 | 0.04578 | 65.68 | 44.26 | 172.7 | 465.6 |
| 18 | 0.02566 | 0.04655 | 54.4 | 36.66 | 172.7 | 511.7 |
| 19 | 0.02467 | 0.04645 | 53.2 | 35.85 | 172.7 | 573.6 |
| 20 | 0.02338 | 0.05224 | 45.39 | 30.58 | 172.7 | 596.8 |
| 21 | 0.02278 | 0.04257 | 44.44 | 29.95 | 172.7 | 621.5 |
| 22 | 0.02165 | 0.04517 | 44.19 | 29.78 | 172.7 | 645.2 |
| 23 | 0.02043 | 0.04785 | 44.57 | 30.04 | 172.7 | 669.1 |
| 24 | 0.01998 | 0.04877 | 44.49 | 29.98 | 172.7 | 693.6 |
| 25 | 0.01878 | 0.05730 | 44.47 | 29.96 | 172.7 | 718.4 |
| 26 | 0.01821 | 0.05081 | 44.98 | 30.31 | 172.7 | 742 |
| 27 | 0.01767 | 0.05248 | 44.96 | 30.29 | 172.7 | 765.6 |
| 28 | 0.01717 | 0.04658 | 45.44 | 30.62 | 172.7 | 790.3 |
| 29 | 0.01651 | 0.04626 | 45.69 | 30.79 | 172.7 | 814 |
| 30 | 0.01630 | 0.04653 | 45.67 | 30.77 | 172.7 | 837.8 |
| 31 | 0.01559 | 0.04561 | 44.72 | 30.14 | 172.7 | 861.1 |
| 32 | 0.01469 | 0.04937 | 44.64 | 30.08 | 172.7 | 884.2 |
| 33 | 0.01440 | 0.05312 | 44.84 | 30.22 | 172.7 | 872.6 |
| 34 | 0.01366 | 0.04460 | 45.07 | 30.37 | 172.7 | 849.7 |
| 35 | 0.01398 | 0.04634 | 45.1 | 30.39 | 172.7 | 832 |
| 36 | 0.01365 | 0.04617 | 45.36 | 30.57 | 172.7 | 769.2 |
| 37 | 0.01320 | 0.04638 | 45.29 | 30.52 | 172.7 | 770.9 |
| 38 | 0.01235 | 0.04903 | 45.69 | 30.79 | 172.7 | 783.6 |
| 39 | 0.01327 | 0.04614 | 45.79 | 30.85 | 172.7 | 796.4 |
| 40 | 0.01205 | 0.04630 | 45.92 | 30.94 | 172.7 | 795 |
| 41 | 0.01201 | 0.04879 | 46.17 | 31.11 | 172.7 | 788.2 |
| 42 | 0.01205 | 0.04901 | 46.33 | 31.22 | 172.7 | 765 |

## Metrics

```json
{
  "final": {
    "best_epoch": 12,
    "epochs_run": 42,
    "epochs_cap": 200,
    "cap_binding": false,
    "arms": {
      "raw": {
        "best_val_kl": 0.040763068944215775,
        "best_epoch": 12,
        "val": {
          "KL": 0.04076306850368802,
          "MAE": 0.010155294197151284,
          "MSE": 0.000267630462181963,
          "RMSE": 0.01635941509290485,
          "SpearmanR": 0.939354341493196,
          "Wasserstein": 0.4375943119037317,
          "KSstat": 0.2881321065230401,
          "KL_batchmean_rows": 0.040763068944215775
        },
        "val_per_chrom": {
          "6": {
            "rows": 3342,
            "metrics": {
              "KL": 0.04076306850368802,
              "MAE": 0.010155294197151284,
              "MSE": 0.000267630462181963,
              "RMSE": 0.01635941509290485,
              "SpearmanR": 0.939354341493196,
              "Wasserstein": 0.4375943119037317,
              "KSstat": 0.2881321065230401,
              "KL_batchmean_rows": 0.040763068944215775
            },
            "window_matched_kl": 0.04069375991821289
          }
        },
        "val_reload_check_abs_delta": 0.0,
        "test": {
          "KL": 0.04408245929778088,
          "MAE": 0.01029764325089316,
          "MSE": 0.00028128825328945276,
          "RMSE": 0.01677165028521203,
          "SpearmanR": 0.9228733402187408,
          "Wasserstein": 0.45931662065449075,
          "KSstat": 0.28000226860254085,
          "KL_batchmean_rows": 0.044082462787628174
        },
        "test_per_chrom": {
          "9": {
            "rows": 2204,
            "metrics": {
              "KL": 0.04408245929778088,
              "MAE": 0.01029764325089316,
              "MSE": 0.00028128825328945276,
              "RMSE": 0.01677165028521203,
              "SpearmanR": 0.9228733402187408,
              "Wasserstein": 0.45931662065449075,
              "KSstat": 0.28000226860254085,
              "KL_batchmean_rows": 0.044082462787628174
            },
            "window_matched_kl": 0.04419860243797302
          }
        }
      },
      "ema0.9999": {
        "best_val_kl": 0.038505252450704575,
        "best_epoch": 18,
        "val": {
          "KL": 0.03850525216797076,
          "MAE": 0.009921567562170825,
          "MSE": 0.00025107538203828384,
          "RMSE": 0.015845358375192523,
          "SpearmanR": 0.9396895266900264,
          "Wasserstein": 0.42781401869812696,
          "KSstat": 0.28867444643925794,
          "KL_batchmean_rows": 0.038505252450704575
        },
        "val_per_chrom": {
          "6": {
            "rows": 3342,
            "metrics": {
              "KL": 0.03850525216797076,
              "MAE": 0.009921567562170825,
              "MSE": 0.00025107538203828384,
              "RMSE": 0.015845358375192523,
              "SpearmanR": 0.9396895266900264,
              "Wasserstein": 0.42781401869812696,
              "KSstat": 0.28867444643925794,
              "KL_batchmean_rows": 0.038505252450704575
            },
            "window_matched_kl": 0.038509301841259
          }
        },
        "val_reload_check_abs_delta": 0.0,
        "test": {
          "KL": 0.03580808536580361,
          "MAE": 0.009431023677280994,
          "MSE": 0.00022345076708332864,
          "RMSE": 0.014948269701986537,
          "SpearmanR": 0.9330788142166334,
          "Wasserstein": 0.4194773488328333,
          "KSstat": 0.28113656987295826,
          "KL_batchmean_rows": 0.03580808639526367
        },
        "test_per_chrom": {
          "9": {
            "rows": 2204,
            "metrics": {
              "KL": 0.03580808536580361,
              "MAE": 0.009431023677280994,
              "MSE": 0.00022345076708332864,
              "RMSE": 0.014948269701986537,
              "SpearmanR": 0.9330788142166334,
              "Wasserstein": 0.4194773488328333,
              "KSstat": 0.28113656987295826,
              "KL_batchmean_rows": 0.03580808639526367
            },
            "window_matched_kl": 0.03568243607878685
          }
        }
      }
    }
  },
  "history": [
    {
      "epoch": 1,
      "train_kl": 0.09523667395114899,
      "train_loss": 0.10005801286747018,
      "train_aux": 0.0482136495411396,
      "val_kl": 0.05317342281341553,
      "best_val_kl": 0.05317342281341553,
      "best_epoch": 1,
      "epoch_sec": 43.486217975616455,
      "ms_per_step": 29.30338138518629,
      "steps": 1484,
      "ema0.9999_val_kl": 0.05781063064932823,
      "mem_rss_mb": 714.8,
      "mem_peak_rss_mb": 825.4,
      "mem_mps_driver_mb": 172.7
    },
    {
      "epoch": 2,
      "train_kl": 0.053596381098032,
      "train_loss": 0.05697620865445893,
      "train_aux": 0.03379813954234123,
      "val_kl": 0.050399523228406906,
      "best_val_kl": 0.050399523228406906,
      "best_epoch": 2,
      "epoch_sec": 52.768195152282715,
      "ms_per_step": 35.55808298671342,
      "steps": 1484,
      "ema0.9999_val_kl": 0.05459540709853172,
      "mem_rss_mb": 448.0,
      "mem_peak_rss_mb": 825.4,
      "mem_mps_driver_mb": 172.7
    },
    {
      "epoch": 3,
      "train_kl": 0.04800351709127426,
      "train_loss": 0.051198829531867315,
      "train_aux": 0.031953223049640656,
      "val_kl": 0.06544366478919983,
      "best_val_kl": 0.050399523228406906,
      "best_epoch": 2,
      "epoch_sec": 51.4512882232666,
      "ms_per_step": 34.670679395732215,
      "steps": 1484,
      "ema0.9999_val_kl": 0.051446277648210526,
      "mem_rss_mb": 481.2,
      "mem_peak_rss_mb": 825.4,
      "mem_mps_driver_mb": 172.7
    },
    {
      "epoch": 4,
      "train_kl": 0.04383985698223114,
      "train_loss": 0.04687345778089698,
      "train_aux": 0.03033606708049774,
      "val_kl": 0.05425471067428589,
      "best_val_kl": 0.050399523228406906,
      "best_epoch": 2,
      "epoch_sec": 51.2033212184906,
      "ms_per_step": 34.50358572674569,
      "steps": 1484,
      "ema0.9999_val_kl": 0.0488428920507431,
      "mem_rss_mb": 495.7,
      "mem_peak_rss_mb": 825.4,
      "mem_mps_driver_mb": 172.7
    },
    {
      "epoch": 5,
      "train_kl": 0.04270182177424431,
      "train_loss": 0.04571628255123432,
      "train_aux": 0.03014478273689747,
      "val_kl": 0.04286057874560356,
      "best_val_kl": 0.04286057874560356,
      "best_epoch": 5,
      "epoch_sec": 51.06671500205994,
      "ms_per_step": 34.41153302025602,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04673439636826515,
      "mem_rss_mb": 520.7,
      "mem_peak_rss_mb": 825.4,
      "mem_mps_driver_mb": 172.7
    },
    {
      "epoch": 6,
      "train_kl": 0.04025424271821976,
      "train_loss": 0.04316037779888591,
      "train_aux": 0.02906138077378273,
      "val_kl": 0.04344095662236214,
      "best_val_kl": 0.04286057874560356,
      "best_epoch": 5,
      "epoch_sec": 51.80737090110779,
      "ms_per_step": 34.91062729185161,
      "steps": 1484,
      "ema0.9999_val_kl": 0.045183438807725906,
      "mem_rss_mb": 534.2,
      "mem_peak_rss_mb": 825.4,
      "mem_mps_driver_mb": 172.7
    },
    {
      "epoch": 7,
      "train_kl": 0.03868064284324646,
      "train_loss": 0.04152819621129574,
      "train_aux": 0.028475908562541008,
      "val_kl": 0.04209866002202034,
      "best_val_kl": 0.04209866002202034,
      "best_epoch": 7,
      "epoch_sec": 52.74815011024475,
      "ms_per_step": 35.54457554598703,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04399904981255531,
      "mem_rss_mb": 540.5,
      "mem_peak_rss_mb": 825.4,
      "mem_mps_driver_mb": 172.7
    },
    {
      "epoch": 8,
      "train_kl": 0.03715100511908531,
      "train_loss": 0.03993500219184289,
      "train_aux": 0.027839912101626396,
      "val_kl": 0.04370342567563057,
      "best_val_kl": 0.04209866002202034,
      "best_epoch": 7,
      "epoch_sec": 52.78462290763855,
      "ms_per_step": 35.56915290272139,
      "steps": 1484,
      "ema0.9999_val_kl": 0.042933084070682526,
      "mem_rss_mb": 530.4,
      "mem_peak_rss_mb": 825.4,
      "mem_mps_driver_mb": 172.7
    },
    {
      "epoch": 9,
      "train_kl": 0.03497523441910744,
      "train_loss": 0.0376704433970136,
      "train_aux": 0.026952335610985756,
      "val_kl": 0.047053586691617966,
      "best_val_kl": 0.04209866002202034,
      "best_epoch": 7,
      "epoch_sec": 53.31598901748657,
      "ms_per_step": 35.92721631906103,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04207943007349968,
      "mem_rss_mb": 537.9,
      "mem_peak_rss_mb": 825.4,
      "mem_mps_driver_mb": 172.7
    },
    {
      "epoch": 10,
      "train_kl": 0.03428904339671135,
      "train_loss": 0.036966517608301795,
      "train_aux": 0.026774579659104347,
      "val_kl": 0.041488178074359894,
      "best_val_kl": 0.041488178074359894,
      "best_epoch": 10,
      "epoch_sec": 53.672252893447876,
      "ms_per_step": 36.16728631633954,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04137395694851875,
      "mem_rss_mb": 551.3,
      "mem_peak_rss_mb": 825.4,
      "mem_mps_driver_mb": 172.7
    },
    {
      "epoch": 11,
      "train_kl": 0.03289010003209114,
      "train_loss": 0.03550248847047076,
      "train_aux": 0.026123888790607452,
      "val_kl": 0.04393437132239342,
      "best_val_kl": 0.041488178074359894,
      "best_epoch": 10,
      "epoch_sec": 53.85528588294983,
      "ms_per_step": 36.29062391034355,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04077703505754471,
      "mem_rss_mb": 568.0,
      "mem_peak_rss_mb": 825.4,
      "mem_mps_driver_mb": 172.7
    },
    {
      "epoch": 12,
      "train_kl": 0.03198467195034027,
      "train_loss": 0.034564278084605035,
      "train_aux": 0.02579602412879467,
      "val_kl": 0.040763068944215775,
      "best_val_kl": 0.040763068944215775,
      "best_epoch": 12,
      "epoch_sec": 62.075284242630005,
      "ms_per_step": 41.82970636295823,
      "steps": 1484,
      "ema0.9999_val_kl": 0.040218286216259,
      "mem_rss_mb": 372.0,
      "mem_peak_rss_mb": 825.4,
      "mem_mps_driver_mb": 172.7
    },
    {
      "epoch": 13,
      "train_kl": 0.0303338672965765,
      "train_loss": 0.032834138286865516,
      "train_aux": 0.02500253915786743,
      "val_kl": 0.044235922396183014,
      "best_val_kl": 0.040763068944215775,
      "best_epoch": 12,
      "epoch_sec": 69.4565680027008,
      "ms_per_step": 46.8036172524938,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03966231271624565,
      "mem_rss_mb": 418.1,
      "mem_peak_rss_mb": 825.4,
      "mem_mps_driver_mb": 172.7
    },
    {
      "epoch": 14,
      "train_kl": 0.030110113322734833,
      "train_loss": 0.032609946498541854,
      "train_aux": 0.024998458102345467,
      "val_kl": 0.053210318088531494,
      "best_val_kl": 0.040763068944215775,
      "best_epoch": 12,
      "epoch_sec": 68.98694014549255,
      "ms_per_step": 46.48715643227261,
      "steps": 1484,
      "ema0.9999_val_kl": 0.0392535999417305,
      "mem_rss_mb": 449.8,
      "mem_peak_rss_mb": 825.4,
      "mem_mps_driver_mb": 172.7
    },
    {
      "epoch": 15,
      "train_kl": 0.029271867126226425,
      "train_loss": 0.03173917409612495,
      "train_aux": 0.024672942236065865,
      "val_kl": 0.04865223169326782,
      "best_val_kl": 0.040763068944215775,
      "best_epoch": 12,
      "epoch_sec": 68.40918302536011,
      "ms_per_step": 46.09783222733161,
      "steps": 1484,
      "ema0.9999_val_kl": 0.038968607783317566,
      "mem_rss_mb": 465.7,
      "mem_peak_rss_mb": 825.4,
      "mem_mps_driver_mb": 172.7
    },
    {
      "epoch": 16,
      "train_kl": 0.02724098227918148,
      "train_loss": 0.02960242791531912,
      "train_aux": 0.023614587262272835,
      "val_kl": 0.046060238033533096,
      "best_val_kl": 0.040763068944215775,
      "best_epoch": 12,
      "epoch_sec": 68.47871088981628,
      "ms_per_step": 46.14468388801637,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03873101994395256,
      "mem_rss_mb": 428.9,
      "mem_peak_rss_mb": 825.4,
      "mem_mps_driver_mb": 172.7
    },
    {
      "epoch": 17,
      "train_kl": 0.027690604329109192,
      "train_loss": 0.030069290766210302,
      "train_aux": 0.023786932229995728,
      "val_kl": 0.04578361660242081,
      "best_val_kl": 0.040763068944215775,
      "best_epoch": 12,
      "epoch_sec": 65.67609882354736,
      "ms_per_step": 44.25613128271386,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03859495744109154,
      "mem_rss_mb": 465.6,
      "mem_peak_rss_mb": 825.4,
      "mem_mps_driver_mb": 172.7
    },
    {
      "epoch": 18,
      "train_kl": 0.02565644308924675,
      "train_loss": 0.02793934887201654,
      "train_aux": 0.02282886952161789,
      "val_kl": 0.0465528778731823,
      "best_val_kl": 0.040763068944215775,
      "best_epoch": 12,
      "epoch_sec": 54.40308880805969,
      "ms_per_step": 36.65976334774912,
      "steps": 1484,
      "ema0.9999_val_kl": 0.038505252450704575,
      "mem_rss_mb": 511.7,
      "mem_peak_rss_mb": 825.4,
      "mem_mps_driver_mb": 172.7
    },
    {
      "epoch": 19,
      "train_kl": 0.0246730949729681,
      "train_loss": 0.02689924361734884,
      "train_aux": 0.022261209785938263,
      "val_kl": 0.046447452157735825,
      "best_val_kl": 0.040763068944215775,
      "best_epoch": 12,
      "epoch_sec": 53.1988890171051,
      "ms_per_step": 35.84830796300883,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03852029889822006,
      "mem_rss_mb": 573.6,
      "mem_peak_rss_mb": 825.4,
      "mem_mps_driver_mb": 172.7
    },
    {
      "epoch": 20,
      "train_kl": 0.023377737030386925,
      "train_loss": 0.025536872281481778,
      "train_aux": 0.021591169759631157,
      "val_kl": 0.05223897099494934,
      "best_val_kl": 0.040763068944215775,
      "best_epoch": 12,
      "epoch_sec": 45.38735318183899,
      "ms_per_step": 30.58446979908288,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03854425251483917,
      "mem_rss_mb": 596.8,
      "mem_peak_rss_mb": 825.4,
      "mem_mps_driver_mb": 172.7
    },
    {
      "epoch": 21,
      "train_kl": 0.022782962769269943,
      "train_loss": 0.024918017884968283,
      "train_aux": 0.02135055884718895,
      "val_kl": 0.04256810247898102,
      "best_val_kl": 0.040763068944215775,
      "best_epoch": 12,
      "epoch_sec": 44.440845012664795,
      "ms_per_step": 29.946661059747168,
      "steps": 1484,
      "ema0.9999_val_kl": 0.038740675896406174,
      "mem_rss_mb": 621.5,
      "mem_peak_rss_mb": 825.4,
      "mem_mps_driver_mb": 172.7
    },
    {
      "epoch": 22,
      "train_kl": 0.021647365763783455,
      "train_loss": 0.02370229150054958,
      "train_aux": 0.020549293607473373,
      "val_kl": 0.045169539749622345,
      "best_val_kl": 0.040763068944215775,
      "best_epoch": 12,
      "epoch_sec": 44.18860387802124,
      "ms_per_step": 29.77668724934046,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03886973485350609,
      "mem_rss_mb": 645.2,
      "mem_peak_rss_mb": 825.4,
      "mem_mps_driver_mb": 172.7
    },
    {
      "epoch": 23,
      "train_kl": 0.020430883392691612,
      "train_loss": 0.022425646238074127,
      "train_aux": 0.019947679713368416,
      "val_kl": 0.047849416732788086,
      "best_val_kl": 0.040763068944215775,
      "best_epoch": 12,
      "epoch_sec": 44.574058055877686,
      "ms_per_step": 30.036427261373102,
      "steps": 1484,
      "ema0.9999_val_kl": 0.039089351892471313,
      "mem_rss_mb": 669.1,
      "mem_peak_rss_mb": 825.4,
      "mem_mps_driver_mb": 172.7
    },
    {
      "epoch": 24,
      "train_kl": 0.019984852522611618,
      "train_loss": 0.021959420680026424,
      "train_aux": 0.0197457242757082,
      "val_kl": 0.048768650740385056,
      "best_val_kl": 0.040763068944215775,
      "best_epoch": 12,
      "epoch_sec": 44.490824937820435,
      "ms_per_step": 29.98034025459598,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03932548686861992,
      "mem_rss_mb": 693.6,
      "mem_peak_rss_mb": 825.4,
      "mem_mps_driver_mb": 172.7
    },
    {
      "epoch": 25,
      "train_kl": 0.018775956705212593,
      "train_loss": 0.020662149585076478,
      "train_aux": 0.018862005323171616,
      "val_kl": 0.057297561317682266,
      "best_val_kl": 0.040763068944215775,
      "best_epoch": 12,
      "epoch_sec": 44.46764516830444,
      "ms_per_step": 29.96472046381701,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03959959000349045,
      "mem_rss_mb": 718.4,
      "mem_peak_rss_mb": 825.4,
      "mem_mps_driver_mb": 172.7
    },
    {
      "epoch": 26,
      "train_kl": 0.018211716786026955,
      "train_loss": 0.020077644962156183,
      "train_aux": 0.018659278750419617,
      "val_kl": 0.05081482604146004,
      "best_val_kl": 0.040763068944215775,
      "best_epoch": 12,
      "epoch_sec": 44.983392000198364,
      "ms_per_step": 30.312258760241484,
      "steps": 1484,
      "ema0.9999_val_kl": 0.03995904326438904,
      "mem_rss_mb": 742.0,
      "mem_peak_rss_mb": 825.4,
      "mem_mps_driver_mb": 172.7
    },
    {
      "epoch": 27,
      "train_kl": 0.01767483353614807,
      "train_loss": 0.01949824491134486,
      "train_aux": 0.01823412999510765,
      "val_kl": 0.05248146876692772,
      "best_val_kl": 0.040763068944215775,
      "best_epoch": 12,
      "epoch_sec": 44.957639932632446,
      "ms_per_step": 30.29490561498143,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04026620090007782,
      "mem_rss_mb": 765.6,
      "mem_peak_rss_mb": 825.4,
      "mem_mps_driver_mb": 172.7
    },
    {
      "epoch": 28,
      "train_kl": 0.017166798934340477,
      "train_loss": 0.018958676163820548,
      "train_aux": 0.017918625846505165,
      "val_kl": 0.046579476445913315,
      "best_val_kl": 0.040763068944215775,
      "best_epoch": 12,
      "epoch_sec": 45.44030213356018,
      "ms_per_step": 30.620149685687455,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04057670757174492,
      "mem_rss_mb": 790.3,
      "mem_peak_rss_mb": 825.4,
      "mem_mps_driver_mb": 172.7
    },
    {
      "epoch": 29,
      "train_kl": 0.016514040529727936,
      "train_loss": 0.018263712202554475,
      "train_aux": 0.017496617510914803,
      "val_kl": 0.04625556245446205,
      "best_val_kl": 0.040763068944215775,
      "best_epoch": 12,
      "epoch_sec": 45.694737911224365,
      "ms_per_step": 30.791602366054153,
      "steps": 1484,
      "ema0.9999_val_kl": 0.040799085050821304,
      "mem_rss_mb": 814.0,
      "mem_peak_rss_mb": 825.4,
      "mem_mps_driver_mb": 172.7
    },
    {
      "epoch": 30,
      "train_kl": 0.01629585027694702,
      "train_loss": 0.01803965861940844,
      "train_aux": 0.017437968403100967,
      "val_kl": 0.0465332493185997,
      "best_val_kl": 0.040763068944215775,
      "best_epoch": 12,
      "epoch_sec": 45.668641090393066,
      "ms_per_step": 30.774016907272955,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04094906523823738,
      "mem_rss_mb": 837.8,
      "mem_peak_rss_mb": 837.8,
      "mem_mps_driver_mb": 172.7
    },
    {
      "epoch": 31,
      "train_kl": 0.015592306852340698,
      "train_loss": 0.01726632817724045,
      "train_aux": 0.016740236431360245,
      "val_kl": 0.04560546204447746,
      "best_val_kl": 0.040763068944215775,
      "best_epoch": 12,
      "epoch_sec": 44.722328901290894,
      "ms_per_step": 30.136340229980387,
      "steps": 1484,
      "ema0.9999_val_kl": 0.041140567511320114,
      "mem_rss_mb": 861.1,
      "mem_peak_rss_mb": 861.1,
      "mem_mps_driver_mb": 172.7
    },
    {
      "epoch": 32,
      "train_kl": 0.014690742827951908,
      "train_loss": 0.016331402399275018,
      "train_aux": 0.01640664041042328,
      "val_kl": 0.049370016902685165,
      "best_val_kl": 0.040763068944215775,
      "best_epoch": 12,
      "epoch_sec": 44.63790583610535,
      "ms_per_step": 30.079451372038644,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04134455323219299,
      "mem_rss_mb": 884.2,
      "mem_peak_rss_mb": 884.2,
      "mem_mps_driver_mb": 172.7
    },
    {
      "epoch": 33,
      "train_kl": 0.014399570412933826,
      "train_loss": 0.016007766062325547,
      "train_aux": 0.01608199253678322,
      "val_kl": 0.053116749972105026,
      "best_val_kl": 0.040763068944215775,
      "best_epoch": 12,
      "epoch_sec": 44.84097218513489,
      "ms_per_step": 30.216288534457473,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04168305918574333,
      "mem_rss_mb": 872.6,
      "mem_peak_rss_mb": 884.4,
      "mem_mps_driver_mb": 172.7
    },
    {
      "epoch": 34,
      "train_kl": 0.01365983672440052,
      "train_loss": 0.01521487422777364,
      "train_aux": 0.015550321899354458,
      "val_kl": 0.04460247978568077,
      "best_val_kl": 0.040763068944215775,
      "best_epoch": 12,
      "epoch_sec": 45.06552004814148,
      "ms_per_step": 30.367601110607467,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04193134978413582,
      "mem_rss_mb": 849.7,
      "mem_peak_rss_mb": 884.4,
      "mem_mps_driver_mb": 172.7
    },
    {
      "epoch": 35,
      "train_kl": 0.013983079232275486,
      "train_loss": 0.015572036690778066,
      "train_aux": 0.015889499336481094,
      "val_kl": 0.04633515328168869,
      "best_val_kl": 0.040763068944215775,
      "best_epoch": 12,
      "epoch_sec": 45.1027557849884,
      "ms_per_step": 30.392692577485448,
      "steps": 1484,
      "ema0.9999_val_kl": 0.042114824056625366,
      "mem_rss_mb": 832.0,
      "mem_peak_rss_mb": 884.4,
      "mem_mps_driver_mb": 172.7
    },
    {
      "epoch": 36,
      "train_kl": 0.013645519502460957,
      "train_loss": 0.015203244330890908,
      "train_aux": 0.015577008947730064,
      "val_kl": 0.046169448643922806,
      "best_val_kl": 0.040763068944215775,
      "best_epoch": 12,
      "epoch_sec": 45.36495590209961,
      "ms_per_step": 30.569377292519953,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04228093475103378,
      "mem_rss_mb": 769.2,
      "mem_peak_rss_mb": 884.4,
      "mem_mps_driver_mb": 172.7
    },
    {
      "epoch": 37,
      "train_kl": 0.013197075575590134,
      "train_loss": 0.014727827644301111,
      "train_aux": 0.015307378955185413,
      "val_kl": 0.04637783393263817,
      "best_val_kl": 0.040763068944215775,
      "best_epoch": 12,
      "epoch_sec": 45.28912115097046,
      "ms_per_step": 30.518275708201116,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04248221218585968,
      "mem_rss_mb": 770.9,
      "mem_peak_rss_mb": 884.4,
      "mem_mps_driver_mb": 172.7
    },
    {
      "epoch": 38,
      "train_kl": 0.012352601625025272,
      "train_loss": 0.013811588472929725,
      "train_aux": 0.014589899219572544,
      "val_kl": 0.049026425927877426,
      "best_val_kl": 0.040763068944215775,
      "best_epoch": 12,
      "epoch_sec": 45.69234108924866,
      "ms_per_step": 30.7899872569061,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04257478937506676,
      "mem_rss_mb": 783.6,
      "mem_peak_rss_mb": 884.4,
      "mem_mps_driver_mb": 172.7
    },
    {
      "epoch": 39,
      "train_kl": 0.013266799040138721,
      "train_loss": 0.014803875544916311,
      "train_aux": 0.015370688401162624,
      "val_kl": 0.04614493250846863,
      "best_val_kl": 0.040763068944215775,
      "best_epoch": 12,
      "epoch_sec": 45.78747010231018,
      "ms_per_step": 30.85409036543813,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04268072172999382,
      "mem_rss_mb": 796.4,
      "mem_peak_rss_mb": 884.4,
      "mem_mps_driver_mb": 172.7
    },
    {
      "epoch": 40,
      "train_kl": 0.012054210528731346,
      "train_loss": 0.013503614424630706,
      "train_aux": 0.01449409406632185,
      "val_kl": 0.04629557579755783,
      "best_val_kl": 0.040763068944215775,
      "best_epoch": 12,
      "epoch_sec": 45.91585087776184,
      "ms_per_step": 30.94060032194194,
      "steps": 1484,
      "ema0.9999_val_kl": 0.042818333953619,
      "mem_rss_mb": 795.0,
      "mem_peak_rss_mb": 884.4,
      "mem_mps_driver_mb": 172.7
    },
    {
      "epoch": 41,
      "train_kl": 0.012005763128399849,
      "train_loss": 0.013451493451523492,
      "train_aux": 0.014457390643656254,
      "val_kl": 0.04879370704293251,
      "best_val_kl": 0.040763068944215775,
      "best_epoch": 12,
      "epoch_sec": 46.17230486869812,
      "ms_per_step": 31.113412984297923,
      "steps": 1484,
      "ema0.9999_val_kl": 0.042909953743219376,
      "mem_rss_mb": 788.2,
      "mem_peak_rss_mb": 884.4,
      "mem_mps_driver_mb": 172.7
    },
    {
      "epoch": 42,
      "train_kl": 0.012052883394062519,
      "train_loss": 0.013503118789082714,
      "train_aux": 0.01450242567807436,
      "val_kl": 0.04900912940502167,
      "best_val_kl": 0.040763068944215775,
      "best_epoch": 12,
      "epoch_sec": 46.327500104904175,
      "ms_per_step": 31.217991984436775,
      "steps": 1484,
      "ema0.9999_val_kl": 0.04293108358979225,
      "mem_rss_mb": 765.0,
      "mem_peak_rss_mb": 884.4,
      "mem_mps_driver_mb": 172.7
    }
  ],
  "duration_seconds": 2181.1307990550995,
  "hardware": {
    "device": "mps",
    "gpu_count": 1,
    "peak_memory": "peak RSS 884 MB; peak mps_driver_allocated 173 MB",
    "system_memory": {
      "total_gb": 16.0,
      "available_gb": 4.32,
      "used_gb": 6.1,
      "percent": 73.0
    },
    "epoch_sec_median": 45.91585087776184,
    "steps_per_epoch": 1484
  },
  "model": {
    "name": "SoffrittoBiLSTM(enc_in=9)",
    "params_total": 338448,
    "params_trainable": 338448,
    "params_graph": 0,
    "arch_hparams": {
      "hidden_dim": 64,
      "num_layers": 4
    },
    "loss": {
      "variant": "wasserstein",
      "eps": 0.0,
      "lam": 0.1,
      "sinkhorn_tau": 0.1,
      "sinkhorn_iters": 40
    },
    "graph": {
      "mode": "none",
      "K": 8,
      "kernel": "gauss",
      "tau": 0.5,
      "gate": 0.5,
      "layers": 1,
      "learn_gate": false,
      "topo_hic_col": null
    },
    "ema": {
      "decay": 0.9999,
      "warmup_epochs": 1.0
    },
    "topology_stats": null
  },
  "run_id": "az_opt7_w1_0.1_9f_s44",
  "arch": "soffritto_ext",
  "n_features": 9,
  "hic_col": null,
  "seed": 44,
  "cell": "H1",
  "data_csv": "/Users/ozgun/ivmeX/Default Project/transofritto/data/H1_genomic_hic.csv",
  "csv_sha256": "5caffa8f691bb129b04ca7b7a821901e25c4fcf3ffdd1ac4fb3a332f8fdcf4ab",
  "tag": "wasserstein_l0.1",
  "loss": {
    "variant": "wasserstein",
    "eps": 0.0,
    "lam": 0.1,
    "sinkhorn_tau": 0.1,
    "sinkhorn_iters": 40
  },
  "graph": {
    "mode": "none",
    "K": 8,
    "kernel": "gauss",
    "tau": 0.5,
    "gate": 0.5,
    "layers": 1,
    "learn_gate": false,
    "topo_hic_col": null
  },
  "primary_arm": "raw",
  "val_only": false
}
```

## Artifacts

```json
{
  "checkpoints": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_opt7_w1_0.1_9f_s44/best_model.pt",
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_opt7_w1_0.1_9f_s44/ema_0.9999_best_model.pt"
  ],
  "predictions": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_opt7_w1_0.1_9f_s44/test_predictions.npz",
  "reports": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_opt7_w1_0.1_9f_s44/metrics.json"
  ],
  "log": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_opt7_w1_0.1_9f_s44/train.log"
}
```

## Notes / caveats

Option 7 HPO (val chr6 only) winner on 9f: {'variant': 'wasserstein', 'lam': 0.1}; final honest run 200 ep / patience 30, test chr9 once. Raw arm = primary; EMA arm (0.9999) tracked orthogonally.

## Conclusion

soffritto_ext[wasserstein_l0.1] 9f seed 44: raw best val 0.04076@ep12; ema0.9999 val 0.03851@ep18 test 0.03581

