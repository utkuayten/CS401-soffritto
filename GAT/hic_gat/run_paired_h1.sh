#!/usr/bin/env bash
# Paired H1 experiment for GATxSoffritto (GATv2 + BiLSTM) with/without the Hi-C 10th channel.
# Honest protocol: train chroms 1-22 except 6,9; best checkpoint + early stopping on VAL chr6;
# TEST chr9 evaluated once after training. Same hyperparameters for every run.
#
# Usage:
#   bash run_paired_h1.sh [max_jobs] [conditions...]
#     max_jobs   : number of concurrent processes (default 3; each ~1.7 GB RSS, MPS)
#     conditions : any of 9f 10f 10f_eig50 10f_eig250 10f_locoe50 10f_insul50 9f_legacy 10f_legacy (default: 9f 10f)
#                  (*_legacy = old repo selection on test chr9, chr6 in training; reference only — not honest)
# Environment overrides: SEEDS="42 43 44" EPOCHS=100 PATIENCE=20 DEVICE=mps
#
# Each run writes:
#   <project>/runs/gat_hic/<run_id>/            (checkpoint, preds, metrics.json, run_meta.json, train.log)
#   <project>/../.ivmex/experiments/<run_id>/   (run.json, notes.md, config/, logs/)
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
PROJECT="${TRANSOFRITTO_PROJECT_DIR:-$(cd "$HERE/../../.." && pwd)}"
PY="${PY:-/opt/anaconda3/envs/sago/bin/python}"
TRAIN="$PROJECT/repo/GAT/hic_gat/train_gat_hic.py"
OUTBASE="$PROJECT/runs/gat_hic"
LOGDIR="$OUTBASE/_logs"
MAXJOBS="${1:-3}"
shift || true
CONDS=("$@")
if [ ${#CONDS[@]} -eq 0 ]; then CONDS=(9f 10f); fi
SEEDS="${SEEDS:-42 43 44}"
EPOCHS="${EPOCHS:-100}"
PATIENCE="${PATIENCE:-20}"
DEVICE="${DEVICE:-mps}"
mkdir -p "$OUTBASE" "$LOGDIR"

launch() {
  local cond="$1" seed="$2"
  local run_id="gat_hic_h1_${cond}_seed${seed}"
  local out="$OUTBASE/$run_id"
  local log="$LOGDIR/$run_id.log"
  local extra=()
  case "$cond" in
    9f|baseline|nohic)
      extra=(--n_features 9) ;;
    10f|hic)
      extra=(--n_features 10) ;;
    10f_eig50)
      extra=(--n_features 10 --features_file "$PROJECT/data/gat_hic/H1_features_hic_eig50.npz" --hic_col_name HiC_eig50) ;;
    10f_eig250)
      extra=(--n_features 10 --features_file "$PROJECT/data/gat_hic/H1_features_hic_eig250.npz" --hic_col_name HiC_eig250) ;;
    10f_locoe50)
      extra=(--n_features 10 --features_file "$PROJECT/data/gat_hic/H1_features_hic_locoe50.npz" --hic_col_name HiC_locoe50) ;;
    10f_insul50)
      extra=(--n_features 10 --features_file "$PROJECT/data/gat_hic/H1_features_hic_insul50.npz" --hic_col_name HiC_insul50) ;;
    9f_legacy)
      extra=(--n_features 9 --protocol legacy) ;;
    10f_legacy)
      extra=(--n_features 10 --protocol legacy) ;;
    *) echo "unknown condition $cond" >&2; return 1 ;;
  esac
  if [ -f "$out/metrics.json" ]; then
    echo "[skip] $run_id already complete ($out/metrics.json)"
    return 0
  fi
  echo "[launch] $run_id -> $out"
  "$PY" "$TRAIN" --cell H1 --device "$DEVICE" --epochs "$EPOCHS" --patience "$PATIENCE" \
    --seed "$seed" "${extra[@]}" \
    --run_id "$run_id" --out_dir "$out" \
    --objective "Paired H1 honest-protocol GATxSoffritto: condition=${cond} seed=${seed}; val chr6 selection, test chr9 held out" \
    --tags gat_hic h1 paired "$cond" \
    > "$log" 2>&1
  local rc=$?
  echo "[done] $run_id exit=$rc log=$log"
  return $rc
}

n=0
pids=()
for cond in "${CONDS[@]}"; do
  for seed in $SEEDS; do
    launch "$cond" "$seed" &
    pids+=($!)
    n=$((n + 1))
    if [ $((n % MAXJOBS)) -eq 0 ]; then
      for p in ${pids[@]+"${pids[@]}"}; do wait "$p"; done
      pids=()
    fi
  done
done
# bash 3.2 + `set -u`: guard against empty array expansion
for p in ${pids[@]+"${pids[@]}"}; do wait "$p"; done
echo "[all done] $(date)"
