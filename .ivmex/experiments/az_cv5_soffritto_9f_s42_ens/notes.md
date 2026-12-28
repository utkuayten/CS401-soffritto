# Run az_cv5_soffritto_9f_s42_ens

- **created_at:** 2026-12-27T18:56:49+03:00
- **owner:** ml-trainer
- **status:** completed
- **objective:** 5-fold chromosome CV ensemble (5 fold models) by probability averaging (protocol chosen on val chr6)

## What was run

- model: `{"name": "soffritto_cv5_ensemble(5 members)", "members": ["az_cv5_soffritto_9f_s42_fold0", "az_cv5_soffritto_9f_s42_fold1", "az_cv5_soffritto_9f_s42_fold2", "az_cv5_soffritto_9f_s42_fold3", "az_cv5_soffritto_9f_s42_fold4"], "protocol_by_val": "logp_avg"}`
- dataset: `{"name": "H1_genomic_hic.csv", "split": "val=chr6 test=chr9"}`
- hyperparameters: `{"protocols": ["prob_avg", "logp_avg"], "selected_protocol_by_val": "logp_avg"}`
- seed: 42
- code: commit 38034af564006ca2e93f88c0e8bf05f1a4c0d3cd branch hic-integration dirty=True
- command: `repo/transofritto/archzoo_hic/cv5_soffritto.py --n_features 9 --seed 42 --epochs 200 --patience 30 --device mps --tags h1 soffritto cv5 option2 --notes '5-fold chromosome CV: fold scaler fit on fold-train chroms only; early stop/select on global val chr6; test chr9 once per fold; fold ensemble by prob-avg (protocol chosen on val chr6).'`
- duration: None s
- hardware: `{"device": "mps"}`

## Eval protocol

fold scalers; select on val chr6; test chr9 once

## Metrics

```json
{
  "run_id": "az_cv5_soffritto_9f_s42_ens",
  "arch": "soffritto_cv5_ensemble",
  "ensemble": {
    "members": [
      "az_cv5_soffritto_9f_s42_fold0",
      "az_cv5_soffritto_9f_s42_fold1",
      "az_cv5_soffritto_9f_s42_fold2",
      "az_cv5_soffritto_9f_s42_fold3",
      "az_cv5_soffritto_9f_s42_fold4"
    ],
    "n_members": 5,
    "val": {
      "n_rows": 3342,
      "singles_kl": [
        0.04193538208806088,
        0.04210807441569274,
        0.040720674926936234,
        0.043114073855733945,
        0.040821227855501324
      ],
      "single_mean_kl": 0.04173988662838502,
      "single_sd_kl": 0.0009930883257107171,
      "prob_avg": {
        "KL": 0.03640607636434316,
        "MAE": 0.009498033356404817,
        "MSE": 0.0002303563518539241,
        "RMSE": 0.015177494913651729,
        "SpearmanR": 0.9416384585326784,
        "Wasserstein": 0.41132549372574956,
        "KSstat": 0.28867444643925794,
        "KL_batchmean_rows": 0.03640607636434316
      },
      "logp_avg": {
        "KL": 0.03620952132547224,
        "MAE": 0.009452698540525929,
        "MSE": 0.0002298298632051955,
        "RMSE": 0.015160140606379463,
        "SpearmanR": 0.9421515431757874,
        "Wasserstein": 0.40975766577253286,
        "KSstat": 0.28706612806702575,
        "KL_batchmean_rows": 0.03620952132547224
      }
    },
    "test": {
      "n_rows": 2204,
      "singles_kl": [
        0.04281694237642316,
        0.043608981683532465,
        0.040628980048742894,
        0.0434964046101549,
        0.03998921490135299
      ],
      "single_mean_kl": 0.042108104724041286,
      "single_sd_kl": 0.0016852272046016105,
      "prob_avg": {
        "KL": 0.036306334631581276,
        "MAE": 0.009401840551897805,
        "MSE": 0.00022967009341529337,
        "RMSE": 0.015154870286983434,
        "SpearmanR": 0.9329954645707755,
        "Wasserstein": 0.4181324813669243,
        "KSstat": 0.2798321234119782,
        "KL_batchmean_rows": 0.036306334631581276
      },
      "logp_avg": {
        "KL": 0.03656021478833025,
        "MAE": 0.009386754149465102,
        "MSE": 0.00023091078925959978,
        "RMSE": 0.015195749052271158,
        "SpearmanR": 0.9330539207228082,
        "Wasserstein": 0.41705760962952537,
        "KSstat": 0.2790948275862069,
        "KL_batchmean_rows": 0.03656021478833025
      }
    },
    "selected_protocol_by_val": "logp_avg",
    "val_selected": {
      "KL": 0.03620952132547224,
      "MAE": 0.009452698540525929,
      "MSE": 0.0002298298632051955,
      "RMSE": 0.015160140606379463,
      "SpearmanR": 0.9421515431757874,
      "Wasserstein": 0.40975766577253286,
      "KSstat": 0.28706612806702575,
      "KL_batchmean_rows": 0.03620952132547224
    },
    "test_selected": {
      "KL": 0.03656021478833025,
      "MAE": 0.009386754149465102,
      "MSE": 0.00023091078925959978,
      "RMSE": 0.015195749052271158,
      "SpearmanR": 0.9330539207228082,
      "Wasserstein": 0.41705760962952537,
      "KSstat": 0.2790948275862069,
      "KL_batchmean_rows": 0.03656021478833025
    }
  },
  "n_features": 9,
  "seed": 42,
  "members": [
    "az_cv5_soffritto_9f_s42_fold0",
    "az_cv5_soffritto_9f_s42_fold1",
    "az_cv5_soffritto_9f_s42_fold2",
    "az_cv5_soffritto_9f_s42_fold3",
    "az_cv5_soffritto_9f_s42_fold4"
  ],
  "created_at": "2026-12-27T18:56:49+03:00"
}
```

## Artifacts

```json
{
  "reports": [
    "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_cv5_soffritto_9f_s42_ens/metrics.json"
  ],
  "predictions": "/Users/ozgun/ivmeX/Default Project/transofritto/runs/archzoo/az_cv5_soffritto_9f_s42_ens/predictions_all_protocols.npz"
}
```

## Notes / caveats

(none)

## Conclusion

val chr6 0.03621 (selected logp_avg); test chr9 0.03656

