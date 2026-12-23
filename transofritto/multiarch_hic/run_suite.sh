#!/bin/bash
# Full multiarch_hic suite launcher: 14 conditions x 3 seeds = 42 runs, resumable.
#
#   soffritto    : 9f, 10f                      (mode=plain; full-chromosome BiLSTM)      2 x 3 =  6 runs
#   autoformer   : 9f/10f x plain/teacher_history                                           4 x 3 = 12 runs
#   itransformer : 9f/10f x plain/teacher_history                                           4 x 3 = 12 runs
#   patchtst     : 9f/10f x plain/teacher_history                                           4 x 3 = 12 runs
#
# Usage (auto re-execs itself under `caffeinate -dimsu`; run in background with nohup):
#   nohup bash repo/transofritto/multiarch_hic/run_suite.sh > runs/multiarch_hic/_suite_logs/nohup.log 2>&1 &
#   bash repo/transofritto/multiarch_hic/run_suite.sh --dry_run
#   bash repo/transofritto/multiarch_hic/run_suite.sh --archs "itransformer autoformer"     # staged subset
#   bash repo/transofritto/multiarch_hic/run_suite.sh --run_id mh_patchtst_10f_teacher_s42 # one run
#   bash repo/transofritto/multiarch_hic/run_suite.sh --epochs 150 --patience 30          # override budgets
#   bash repo/transofritto/multiarch_hic/run_suite.sh --seeds "43 44" --skip_teacher_9f  # reduced set (22 runs:
#       seeds 43/44 for Soffritto 9f/10f, and each transformer's 9f plain, 10f plain, 10f teacher;
#       the 9f teacher_history conditions stay seed-42 only). Default (no flag) = full 42-run suite.
#
# Resumable: a run whose <RUNS_ROOT>/<run_id>/metrics.json exists is skipped. Each run writes
# its own train.log under <RUNS_ROOT>/<run_id>/ and its stdout to <SUITE_LOG_DIR>/<run_id>.out;
# driver log: <SUITE_LOG_DIR>/suite_driver.log. One run at a time (16 GB unified memory).
set -u

# keep the original CLI arguments: the option-parsing loop below shifts "$@" to empty, and
# the caffeinate re-exec further down must receive the ORIGINAL arguments (bug fixed:
# re-exec without them silently fell back to the default seeds 42 43 44).
ORIG_ARGS=("$@")

HERE="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$HERE/../.." && pwd)"            # repo clone
PROJ="$(cd "$REPO_ROOT/.." && pwd)"               # <project>/transofritto
PY="${PY:-/opt/anaconda3/envs/sago/bin/python}"
RUNS_ROOT="${RUNS_ROOT:-$PROJ/runs/multiarch_hic}"
EXP_ROOT="${EXP_ROOT:-$(cd "$PROJ/.." && pwd)/.ivmex/experiments}"
SUITE_LOG_DIR="$RUNS_ROOT/_suite_logs"

ARCHS="soffritto autoformer itransformer patchtst"
SEEDS="42 43 44"
CELL="H1"
HIC_COL="HiC"
DEVICE="mps"
EPOCH_OPT=""
PATIENCE_OPT=""
ONLY_RUN_ID=""
DRY_RUN=0
SKIP_TEACHER_9F=0

while [ $# -gt 0 ]; do
  case "$1" in
    --archs) ARCHS="$2"; shift 2;;
    --seeds) SEEDS="$2"; shift 2;;
    --cell) CELL="$2"; shift 2;;
    --hic_col) HIC_COL="$2"; shift 2;;
    --device) DEVICE="$2"; shift 2;;
    --epochs) EPOCH_OPT="--epochs $2"; shift 2;;
    --patience) PATIENCE_OPT="--patience $2"; shift 2;;
    --run_id) ONLY_RUN_ID="$2"; shift 2;;
    --runs_root) RUNS_ROOT="$2"; SUITE_LOG_DIR="$RUNS_ROOT/_suite_logs"; shift 2;;
    --exp_root) EXP_ROOT="$2"; shift 2;;
    --dry_run) DRY_RUN=1; shift;;
    --skip_teacher_9f) SKIP_TEACHER_9F=1; shift;;
    -h|--help) sed -n '2,22p' "$0"; exit 0;;
    *) echo "unknown argument: $1" >&2; exit 2;;
  esac
done

# keep the Mac awake for the whole suite (re-exec once under caffeinate, with the ORIGINAL args)
if [ "$DRY_RUN" != "1" ] && [ "${MH_CAFFEINATED:-0}" != "1" ] && command -v caffeinate >/dev/null 2>&1; then
  export MH_CAFFEINATED=1
  exec caffeinate -dimsu bash "$0" ${ORIG_ARGS[@]+"${ORIG_ARGS[@]}"}
fi

mkdir -p "$RUNS_ROOT" "$EXP_ROOT" "$SUITE_LOG_DIR"
DRIVER_LOG="$SUITE_LOG_DIR/suite_driver.log"
say() { echo "$(date '+%F %T') $*" | tee -a "$DRIVER_LOG"; }

say "=== multiarch_hic suite driver start: archs=[$ARCHS] seeds=[$SEEDS] cell=$CELL hic_col=$HIC_COL device=$DEVICE epochs='${EPOCH_OPT:-default}' patience='${PATIENCE_OPT:-default}' dry_run=$DRY_RUN ==="

n_done=0; n_skip=0; n_fail=0; n_planned=0
for arch in $ARCHS; do
  if [ "$arch" = "soffritto" ]; then modes="plain"; else modes="plain teacher_history"; fi
  for nf in 9 10; do
    for mode in $modes; do
      if [ "$mode" = "plain" ]; then mshort="plain"; else mshort="teacher"; fi
      # optional reduced-condition set (e.g. --seeds "43 44" --skip_teacher_9f): skip the
      # 9f teacher_history conditions (kept seed-42 only) for the transformer architectures
      if [ "$SKIP_TEACHER_9F" = "1" ] && [ "$arch" != "soffritto" ] && [ "$mode" = "teacher_history" ] && [ "$nf" = "9" ]; then
        continue
      fi
      for seed in $SEEDS; do
        run_id="mh_${arch}_${nf}f_${mshort}_s${seed}"
        if [ -n "$ONLY_RUN_ID" ] && [ "$run_id" != "$ONLY_RUN_ID" ]; then continue; fi
        n_planned=$((n_planned + 1))
        if [ -f "$RUNS_ROOT/$run_id/metrics.json" ]; then
          say "SKIP $run_id (metrics.json exists)"
          n_skip=$((n_skip + 1)); continue
        fi
        cmd=("$PY" "$HERE/train_multiarch.py" --arch "$arch" --cell "$CELL" --n_features "$nf"
             --hic_col "$HIC_COL" --mode "$mode" --seed "$seed" --device "$DEVICE"
             --run_id "$run_id" --runs_root "$RUNS_ROOT" --exp_root "$EXP_ROOT"
             --tags multiarch suite seed${seed})
        if [ -n "$EPOCH_OPT" ]; then cmd+=($EPOCH_OPT); fi
        if [ -n "$PATIENCE_OPT" ]; then cmd+=($PATIENCE_OPT); fi
        if [ "$DRY_RUN" = "1" ]; then
          printf 'DRY_RUN %s  PYTHONPATH=%s %q' "$run_id" "$REPO_ROOT" "${cmd[0]}"
          printf ' %q' "${cmd[@]:1}"; echo
          continue
        fi
        { printf 'PYTHONPATH=%q ' "$REPO_ROOT"; printf '%q ' "${cmd[@]}"; echo; } > "$SUITE_LOG_DIR/${run_id}.command.txt"
        say "START $run_id"
        start=$(date +%s)
        PYTHONPATH="$REPO_ROOT" PYTHONUNBUFFERED=1 "${cmd[@]}" > "$SUITE_LOG_DIR/${run_id}.out" 2>&1
        rc=$?
        end=$(date +%s)
        if [ $rc -eq 0 ] && [ -f "$RUNS_ROOT/$run_id/metrics.json" ]; then
          summary=$("$PY" - "$RUNS_ROOT/$run_id/metrics.json" <<'PYEOF' 2>/dev/null
import json, sys
m = json.load(open(sys.argv[1])); f = m["final"]
line = f"val_kl={f['best_val_kl']:.5f}@ep{f['best_epoch']}/{f['epochs_run']} test_kl={f['test']['KL']:.5f}"
if "test_window_matched" in f:
    line += f" test_wm_kl={f['test_window_matched']['KL_batchmean_rows']:.5f}"
print(line)
PYEOF
)
          say "END $run_id rc=0 wall=$((end - start))s $summary"
          n_done=$((n_done + 1))
        else
          say "END $run_id rc=$rc FAILED wall=$((end - start))s (see $SUITE_LOG_DIR/${run_id}.out)"
          n_fail=$((n_fail + 1))
        fi
      done
    done
  done
done
say "=== driver done: planned=$n_planned completed=$n_done skipped=$n_skip failed=$n_fail ==="
[ "$DRY_RUN" = "1" ] || "$PY" "$HERE/summarize.py" --runs_root "$RUNS_ROOT" --cell "$CELL" >> "$DRIVER_LOG" 2>&1 || true
exit 0
