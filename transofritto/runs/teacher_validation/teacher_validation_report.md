# Teacher validation report (chr9 test, 2026-12-21 23:51:54)

Inputs: 9 Soffritto features in fixed order. `standard` = z-scored with train-chrom
(1-22 except 6/9) mean/std; `raw` = unscaled CSV values. Full-chromosome forward (batch=1).

| teacher | cell | hidden/layers | input | KL | MAE | MSE | Spearman | Wasserstein | KS |
|---|---|---|---|---|---|---|---|---|---|
| H1_intra | H1 | 64/4 | standard | 0.0388 | 0.00977 | 0.000250 | 0.9308 | 0.4300 | 0.2803 |
| H1_intra | H1 | 64/4 | raw | 0.2745 | 0.02334 | 0.001271 | 0.8498 | 1.0553 | 0.3003 |
| H9_intra | H9 | 128/4 | standard | 0.0608 | 0.01319 | 0.000476 | 0.9182 | 0.5179 | 0.3567 |
| H9_intra | H9 | 128/4 | raw | 0.3799 | 0.02860 | 0.002186 | 0.8322 | 1.1999 | 0.3714 |
| HCT116_intra | HCT116 | 64/4 | standard | 0.0504 | 0.01079 | 0.000441 | 0.9104 | 0.3818 | 0.4432 |
| HCT116_intra | HCT116 | 64/4 | raw | 0.9137 | 0.03666 | 0.003432 | 0.6711 | 1.4778 | 0.4551 |
| mESC_intra | mESC | 32/4 | standard | 0.0388 | 0.01000 | 0.000285 | 0.9407 | 0.3965 | 0.3516 |
| mESC_intra | mESC | 32/4 | raw | 0.7331 | 0.04318 | 0.004999 | 0.7532 | 1.7593 | 0.3850 |
| mNPC_intra | mNPC | 16/4 | standard | 0.0511 | 0.01155 | 0.000349 | 0.9270 | 0.4950 | 0.3264 |
| mNPC_intra | mNPC | 16/4 | raw | 0.3580 | 0.03479 | 0.002669 | 0.7345 | 1.4867 | 0.3777 |
| H1_left_out_ref | H1 | 32/3 | standard | 0.1915 | 0.02210 | 0.001206 | 0.8196 | 0.9072 | 0.2955 |
| H1_left_out_ref | H1 | 32/3 | raw | 0.2982 | 0.02459 | 0.001345 | 0.8016 | 1.0613 | 0.3146 |
| H9_left_out_ref | H9 | 64/4 | standard | 0.1339 | 0.02071 | 0.001091 | 0.8764 | 0.8087 | 0.3595 |
| H9_left_out_ref | H9 | 64/4 | raw | 0.5739 | 0.03691 | 0.003348 | 0.7690 | 1.4642 | 0.3682 |
| H1_intra_git_provenance_copy | H1 | 64/4 | standard | 0.0388 | 0.00977 | 0.000250 | 0.9308 | 0.4300 | 0.2803 |
| H1_intra_git_provenance_copy | H1 | 64/4 | raw | 0.2745 | 0.02334 | 0.001271 | 0.8498 | 1.0553 | 0.3003 |

Reproduce: `python -m transofritto.hic_hybrid.validate_teachers --device cpu`

