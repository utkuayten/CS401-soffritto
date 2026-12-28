#!/bin/sh
# EMA/SWA finals (9f, seeds 42/43/44): fixed EMA decay 0.9999 + SWA W=5 chosen on val chr6 (seed 42 tuning)
set -u
cd "/Users/ozgun/ivmeX/Default Project/transofritto"
export PYTHONPATH=repo
PY=/opt/anaconda3/envs/sago/bin/python
for S in 42 43 44; do
  caffeinate -dimsu $PY -u repo/transofritto/archzoo_hic/train_ema_soffritto.py \
    --n_features 9 --seed $S --epochs 200 --patience 30 \
    --fixed_ema 0.9999 --fixed_swa 5 \
    --run_id az_soffritto_ema_9f_s$S --device mps \
    --tags h1 soffritto ema swa option2 final \
    --objective "Soffritto full-chrom BiLSTM + EMA(0.9999)/SWA(W=5) weight averaging (9f, seed $S)" \
    --notes "EMA decay 0.9999 and SWA window 5 chosen on val chr6 only (seed-42 val-only tuning run az_ema_tune_9f_s42: raw 0.03821, ema0.9999 0.03682, swa5 0.03759). Raw arm reproduces the multiarch Soffritto baseline for the same seed." \
    > runs/archzoo/_ema_tune/ema_final_9f_s$S.out 2>&1
  echo "seed $S rc=$? $(grep '^\[result\]' runs/archzoo/_ema_tune/ema_final_9f_s$S.out)" >> runs/archzoo/_ema_tune/ema_finals_driver.log
done
echo DONE >> runs/archzoo/_ema_tune/ema_finals_driver.log
