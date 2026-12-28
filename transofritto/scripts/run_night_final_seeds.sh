#!/bin/bash
# Night Phase-2 driver: sequential final runs with the Optuna best config (trial 15).
# Usage: nohup caffeinate -dimsu bash scripts/run_night_final.sh [tsv] > runs/night_final_driver.log 2>&1 &
# Resumable: a run whose runs/<run_id>/metrics.json already exists is skipped.
# NOTE: the project path contains a space ("Default Project"): every path is passed as a
#       properly quoted array element (never via unquoted $var expansion).
set -u
PROJ="/Users/ozgun/ivmeX/Default Project/transofritto"
cd "$PROJ" || exit 1
PY=/opt/anaconda3/envs/sago/bin/python
TSV="${1:-scripts/night_final_runs_seeds.tsv}"
LOG="$PROJ/runs/night_final_runs.log"

# Optuna best trial 15 (runs/optuna_hic_hybrid/best_config.json), constant LR schedule
COMMON=(--seq_len 32 --label_len 16 --pred_len 1 --d_model 256 --n_heads 2 --e_layers 1 --d_layers 1
        --d_ff 2048 --dropout 0.027276656148897557 --factor 5 --activation relu --attn full
        --lr 5.353079234673615e-05 --weight_decay 0.0004399859474086945
        --epochs 15 --patience 3 --batch_size 128 --num_workers 0 --device mps
        --decoding_mode lstm-teacher --teacher_scaling standard --log_every 50)
HIC_COLS=(H3K27ac H3K27me3 H3K36me3 H3K4me1 H3K4me3 H3K9me3 GC_content gene_density 2-stage HiC)
NOHIC_COLS=(H3K27ac H3K27me3 H3K36me3 H3K4me1 H3K4me3 H3K9me3 GC_content gene_density 2-stage)

echo "=== driver start $(date '+%F %T') tsv=$TSV ===" >> "$LOG"
while IFS="|" read -r run_id cell data_csv mode train_chroms seed; do
  case "$run_id" in ""|\#*) continue;; esac
  if [ -f "$PROJ/runs/$run_id/metrics.json" ]; then
    echo "$(date '+%F %T') SKIP $run_id (metrics.json already exists)" >> "$LOG"
    continue
  fi
  if [ "$mode" = "hic" ]; then cols=("${HIC_COLS[@]}"); else cols=("${NOHIC_COLS[@]}"); fi
  chroms_flag=(); [ "$train_chroms" != "-" ] && chroms_flag=(--train_chroms $train_chroms)
  cmd=("$PY" repo/transofritto/hic_hybrid/train_hic_hybrid.py --run_id "$run_id" --cell "$cell"
       --data_csv "$PROJ/$data_csv" --selected_cols "${cols[@]}" ${chroms_flag[@]+"${chroms_flag[@]}"} "${COMMON[@]}"
       --seed "${seed:-42}" --tags final best_trial15 "mode=$mode" "seed=${seed:-42}")
  echo "$(date '+%F %T') START $run_id cell=$cell mode=$mode data=$data_csv" >> "$LOG"
  { printf '%q ' "${cmd[@]}"; echo; } > "$PROJ/runs/${run_id}.command.txt"
  start=$(date +%s)
  "${cmd[@]}" > "$PROJ/runs/${run_id}.log" 2>&1
  rc=$?
  end=$(date +%s)
  if [ $rc -eq 0 ] && [ -f "$PROJ/runs/$run_id/metrics.json" ]; then
    best=$($PY -c "import json;m=json.load(open('$PROJ/runs/$run_id/metrics.json'));print(round(m['final']['best_val_kl'],5), round(m['final']['test']['KL'],5))" 2>/dev/null)
    echo "$(date '+%F %T') END $run_id rc=0 wall=$((end-start))s val_kl/test_kl=$best" >> "$LOG"
  else
    echo "$(date '+%F %T') END $run_id rc=$rc FAILED wall=$((end-start))s (see runs/${run_id}.log)" >> "$LOG"
  fi
done < "$TSV"
echo "=== driver done $(date '+%F %T') ===" >> "$LOG"
