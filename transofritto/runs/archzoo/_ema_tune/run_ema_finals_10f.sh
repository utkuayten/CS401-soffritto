#!/bin/sh
# EMA/SWA finals (10f + HiC, seeds 42/43/44): same val-selected EMA decay 0.9999 + SWA W=5 as 9f (not re-tuned)
set -u
cd "/Users/ozgun/ivmeX/Default Project/transofritto"
export PYTHONPATH=repo
PY=/opt/anaconda3/envs/sago/bin/python
for S in 42 43 44; do
  caffeinate -dimsu $PY -u repo/transofritto/archzoo_hic/train_ema_soffritto.py \
    --n_features 10 --seed $S --epochs 200 --patience 30 \
    --fixed_ema 0.9999 --fixed_swa 5 \
    --run_id az_soffritto_ema_10f_s$S --device mps \
    --tags h1 soffritto ema swa option2 final \
    --objective "Soffritto full-chrom BiLSTM + EMA(0.9999)/SWA(W=5) weight averaging (10f incl. HiC, seed $S)" \
    --notes "EMA decay 0.9999 and SWA window 5 transferred from the val-chr6-only 9f tuning run (not re-tuned on 10f). Raw arm reproduces the multiarch Soffritto 10f baseline for the same seed." \
    > runs/archzoo/_ema_tune/ema_final_10f_s$S.out 2>&1
  echo "seed $S rc=$? $(grep '^\[result\]' runs/archzoo/_ema_tune/ema_final_10f_s$S.out)" >> runs/archzoo/_ema_tune/ema_finals_10f_driver.log
done
echo DONE >> runs/archzoo/_ema_tune/ema_finals_10f_driver.log
