# xlstm HPO trials (val chr6 only — test split never built) 

Updated 2026-12-28 04:25:58 by `tune_opt34.py`.

| run_id | d_model | L | h | ffn | drop | chunk | lr | wd | val KL | best ep | epochs | cap | ep s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| t13_d96_L2_h4_ffn2_bi0_ck128_dr0.1 | 96 | 2 | 4 | 2.0 | 0.1 | 128 | 2.3e-04 | 5.2e-04 | 0.04663 | 28 | 40 | True | 10.7 |
| t14_d96_L2_h4_ffn2_bi0_ck128_dr0.1 | 96 | 2 | 4 | 2.0 | 0.1 | 128 | 2.6e-04 | 8.8e-04 | 0.04679 | 28 | 40 | True | 10.8 |
| t03_d96_L2_h4_ffn2_bi0_ck128_dr0.1 | 96 | 2 | 4 | 2.0 | 0.1 | 128 | 3.3e-04 | 1.0e-03 | 0.04703 | 28 | 40 | True | 7.7 |
| t19_d96_L2_h2_ffn2_bi0_ck256_dr0.1 | 96 | 2 | 2 | 2.0 | 0.1 | 256 | 2.4e-04 | 2.4e-03 | 0.04717 | 33 | 40 | True | 4.3 |
| t08_d64_L4_h4_ffn1.3_bi0_ck256_dr0.1 | 64 | 4 | 4 | 1.3 | 0.1 | 256 | 2.1e-03 | 0.02 | 0.04720 | 16 | 28 | False | 8.9 |
| t16_d64_L2_h4_ffn2_bi0_ck128_dr0.1 | 64 | 2 | 4 | 2.0 | 0.1 | 128 | 5.0e-04 | 3.5e-04 | 0.04732 | 28 | 40 | True | 5.8 |
| t02_d64_L3_h2_ffn1.3_bi0_ck256_dr0.1 | 64 | 3 | 2 | 1.3 | 0.1 | 256 | 3.7e-04 | 6.0e-04 | 0.04754 | 20 | 32 | False | 5.8 |
| t07_d96_L4_h4_ffn1.3_bi0_ck64_dr0 | 96 | 4 | 4 | 1.3 | 0.0 | 64 | 4.5e-04 | 8.0e-04 | 0.04776 | 13 | 25 | False | 26.8 |
| t12_d96_L3_h2_ffn2_bi0_ck256_dr0.1 | 96 | 3 | 2 | 2.0 | 0.1 | 256 | 2.7e-03 | 0.02 | 0.04830 | 20 | 32 | False | 11.3 |
| t01_d64_L2_h4_ffn1.3_bi0_ck256_dr0.1 | 64 | 2 | 4 | 1.3 | 0.1 | 256 | 3.1e-04 | 0.09 | 0.04852 | 28 | 40 | True | 4.8 |
| t15_d96_L2_h4_ffn2_bi0_ck128_dr0.1 | 96 | 2 | 4 | 2.0 | 0.1 | 128 | 8.1e-04 | 3.2e-04 | 0.04859 | 28 | 40 | True | 7.8 |
| t18_d96_L3_h2_ffn2_bi0_ck128_dr0 | 96 | 3 | 2 | 2.0 | 0.0 | 128 | 2.2e-04 | 6.2e-04 | 0.04859 | 26 | 38 | False | 9.2 |
| t11_d96_L6_h2_ffn1.3_bi0_ck256_dr0.1 | 96 | 6 | 2 | 1.3 | 0.1 | 256 | 9.1e-04 | 1.8e-03 | 0.04880 | 12 | 24 | False | 22.9 |
| t17_d96_L4_h4_ffn2_bi0_ck64_dr0.1 | 96 | 4 | 4 | 2.0 | 0.1 | 64 | 2.2e-04 | 4.2e-04 | 0.04930 | 13 | 25 | False | 20.6 |

## Failed trials

- t00_d128_L3_h2_ffn0_bi0_ck256_dr0: /transofritto/repo/transofritto/archzoo_hic/train_fullchrom_seq.py", line 255, in train_epoch_xlstm
    raise TrainingDiverged(f"non-finite loss ({lv}) epoch {epoch+1} chrom {chrom} chunk {s}")
transofritto.multiarch_hic.run_common.TrainingDiverged: non-finite loss (nan) epoch 27 chrom 15 chunk 256

- t04_d128_L4_h4_ffn1.3_bi0_ck128_dr0: transofritto/repo/transofritto/archzoo_hic/train_fullchrom_seq.py", line 255, in train_epoch_xlstm
    raise TrainingDiverged(f"non-finite loss ({lv}) epoch {epoch+1} chrom {chrom} chunk {s}")
transofritto.multiarch_hic.run_common.TrainingDiverged: non-finite loss (nan) epoch 11 chrom 15 chunk 1408

- t05_d128_L6_h4_ffn1.3_bi0_ck256_dr0.1: /transofritto/repo/transofritto/archzoo_hic/train_fullchrom_seq.py", line 255, in train_epoch_xlstm
    raise TrainingDiverged(f"non-finite loss ({lv}) epoch {epoch+1} chrom {chrom} chunk {s}")
transofritto.multiarch_hic.run_common.TrainingDiverged: non-finite loss (nan) epoch 26 chrom 1 chunk 1536

- t06_d128_L3_h2_ffn2_bi0_ck128_dr0: /transofritto/repo/transofritto/archzoo_hic/train_fullchrom_seq.py", line 255, in train_epoch_xlstm
    raise TrainingDiverged(f"non-finite loss ({lv}) epoch {epoch+1} chrom {chrom} chunk {s}")
transofritto.multiarch_hic.run_common.TrainingDiverged: non-finite loss (nan) epoch 14 chrom 14 chunk 128

- t09_d64_L3_h4_ffn2_bi0_ck64_dr0: transofritto/repo/transofritto/archzoo_hic/train_fullchrom_seq.py", line 255, in train_epoch_xlstm
    raise TrainingDiverged(f"non-finite loss ({lv}) epoch {epoch+1} chrom {chrom} chunk {s}")
transofritto.multiarch_hic.run_common.TrainingDiverged: non-finite loss (nan) epoch 21 chrom 16 chunk 1408

- t10_d64_L2_h2_ffn0_bi0_ck64_dr0: transofritto/repo/transofritto/archzoo_hic/train_fullchrom_seq.py", line 255, in train_epoch_xlstm
    raise TrainingDiverged(f"non-finite loss ({lv}) epoch {epoch+1} chrom {chrom} chunk {s}")
transofritto.multiarch_hic.run_common.TrainingDiverged: non-finite loss (nan) epoch 12 chrom 11 chunk 1600


Completed 14/20 trials.
