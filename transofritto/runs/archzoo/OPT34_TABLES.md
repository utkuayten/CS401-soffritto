# Option 3/4 — auto-generated tables

## Option 3 — xLSTM (mLSTM) full-chromosome backbone

Reports: `OPT3_XLSTM_REPORT.md` / `OPT4_TIMEMIXER_REPORT.md`; HPO & run details there.

- HPO `xlstm_9f` (val chr6 only, test never built): 20 trials; best val chr6 0.04663 @ep28 `{"arch_config": {"d_model": 96, "num_blocks": 2, "num_heads": 4, "ffn_factor": 2.0, "dropout": 0.1, "chunk_len": 128}, "lr": 0.00022520977086178083, "weight_decay": 0.0005194624532466301}`
- HPO `xlstm_9f_confirm` (val chr6 only, test never built): 4 trials; best val chr6 0.04140 @ep18 `{"arch_config": {"d_model": 96, "num_blocks": 2, "num_heads": 4, "ffn_factor": 2.0, "dropout": 0.1, "chunk_len": 128, "bidirectional": true}, "lr": 0.00022520977086178083, "weight_decay": 0.0005194624532466301}`

| config (tag) | nf | n | val chr6 KL (mean ± sd) | test chr9 KL (mean ± sd) | Δ val vs teacher | Δ test vs teacher | paired Δ val vs raw Soffritto | paired Δ test vs raw Soffritto | paired Δ val vs EMA0.9999 | paired Δ test vs EMA0.9999 | paired Δ val vs stack | paired Δ test vs stack |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| d96_L2_h4_ffn2_bi1_ck128_dr0.1 | 10f | 3 | 0.04274 ± 0.00124 | 0.04383 ± 0.00351 | +0.00587 | +0.00500 | +0.00387 ± 0.00150 (0/3) | +0.00310 ± 0.00492 (1/3) | +0.00576 ± 0.00101 (0/3) | +0.00847 ± 0.00398 (0/3) | +0.00700 ± 0.00144 (0/3) | +0.00657 ± 0.00347 (0/3) |
| d96_L2_h4_ffn2_bi1_ck128_dr0.1 | 9f | 3 | 0.04189 ± 0.00061 | 0.04212 ± 0.00109 | +0.00502 | +0.00329 | +0.00257 ± 0.00054 (0/3) | +0.00117 ± 0.00310 (1/3) | +0.00449 ± 0.00012 (0/3) | +0.00627 ± 0.00108 (0/3) | +0.00579 ± 0.00060 (0/3) | +0.00429 ± 0.00093 (0/3) |


## Option 4 — TimeMixer full-chromosome multi-scale backbone

Reports: `OPT3_XLSTM_REPORT.md` / `OPT4_TIMEMIXER_REPORT.md`; HPO & run details there.

- HPO `timemixer_9f` (val chr6 only, test never built): 21 trials; best val chr6 0.04003 @ep115 `{"arch_config": {"d_model": 64, "e_layers": 4, "n_scales": 2, "moving_avg": 7, "seg_len": 512, "d_ff_factor": 4.0, "head_mode": "finest", "residual": true, "dropout": 0.1}, "lr": 0.0017223593899425252, "weight_decay": 0.019082043649223147}`
- HPO `timemixer_9f_confirm` (val chr6 only, test never built): 4 trials; best val chr6 0.03762 @ep278 `{"arch_config": {"d_model": 64, "e_layers": 4, "n_scales": 3, "moving_avg": 7, "seg_len": 512, "d_ff_factor": 4.0, "head_mode": "finest", "residual": true, "dropout": 0.1}, "lr": 0.001799428504645618, "weight_decay": 0.09390203547622014}`

| config (tag) | nf | n | val chr6 KL (mean ± sd) | test chr9 KL (mean ± sd) | Δ val vs teacher | Δ test vs teacher | paired Δ val vs raw Soffritto | paired Δ test vs raw Soffritto | paired Δ val vs EMA0.9999 | paired Δ test vs EMA0.9999 | paired Δ val vs stack | paired Δ test vs stack |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| d64_e4_sc3_ma7_S512_ff4_res1_hdfinest_dr0.1 | 10f | 3 | 0.03734 ± 0.00066 | 0.03829 ± 0.00056 | +0.00047 | -0.00054 | -0.00153 ± 0.00046 (3/3) | -0.00244 ± 0.00182 (3/3) | +0.00036 ± 0.00040 (1/3) | +0.00293 ± 0.00081 (0/3) | +0.00159 ± 0.00086 (0/3) | +0.00103 ± 0.00084 (0/3) |
| d64_e4_sc3_ma7_S512_ff4_res1_hdfinest_dr0.1 | 9f | 3 | 0.03766 ± 0.00106 | 0.03848 ± 0.00091 | +0.00079 | -0.00035 | -0.00165 ± 0.00015 (3/3) | -0.00248 ± 0.00157 (3/3) | +0.00027 ± 0.00047 (1/3) | +0.00263 ± 0.00102 (0/3) | +0.00156 ± 0.00102 (0/3) | +0.00065 ± 0.00107 (1/3) |

