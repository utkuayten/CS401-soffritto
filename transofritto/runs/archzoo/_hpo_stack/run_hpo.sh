#!/bin/sh
# Val-chr6-only HPO for the teacher-stacked residual corrector: 9f then 10f.
set -u
cd "/Users/ozgun/ivmeX/Default Project/transofritto"
export PYTHONPATH=repo
PY=/opt/anaconda3/envs/sago/bin/python
caffeinate -dimsu $PY -u repo/transofritto/archzoo_hic/tune_stack.py --n_features 9 --trials 45 --timeout 1500 --epochs 120 --patience 40 --seed 42 > runs/archzoo/_hpo_stack/hpo_9f.out 2>&1
echo "9f rc=$?" >> runs/archzoo/_hpo_stack/hpo_driver.log
caffeinate -dimsu $PY -u repo/transofritto/archzoo_hic/tune_stack.py --n_features 10 --trials 45 --timeout 1500 --epochs 120 --patience 40 --seed 42 > runs/archzoo/_hpo_stack/hpo_10f.out 2>&1
echo "10f rc=$?" >> runs/archzoo/_hpo_stack/hpo_driver.log
echo DONE >> runs/archzoo/_hpo_stack/hpo_driver.log
