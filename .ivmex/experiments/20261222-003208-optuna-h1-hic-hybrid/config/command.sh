# Final launch command (run from /Users/ozgun/ivmeX/Default Project/transofritto)
# NOTE: --storage MUST be quoted: the sqlite URL contains "Default Project" (a space).
nohup caffeinate -dimsu /opt/anaconda3/envs/sago/bin/python repo/transofritto/hic_hybrid/optuna_search.py \
  --study_name hic_hybrid \
  --storage "sqlite:////Users/ozgun/ivmeX/Default Project/transofritto/runs/optuna_hic_hybrid.db" \
  --out_dir "/Users/ozgun/ivmeX/Default Project/transofritto/runs/optuna_hic_hybrid" \
  --cell H1 \
  --data_csv "/Users/ozgun/ivmeX/Default Project/transofritto/data/H1_genomic_hic.csv" \
  --n_trials 30 --epochs 6 --patience 3 --batch_size 128 \
  --pruner median --pruner_startup_trials 5 --pruner_warmup_epochs 1 \
  --num_workers 0 --device mps --seed 42 \
  > "/Users/ozgun/ivmeX/Default Project/transofritto/runs/optuna_hic_hybrid.nohup.log" 2>&1 &
