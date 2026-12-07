#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 2 ]]; then
  echo "Usage: $0 <config> <source_domain> [output_dir] [mode: train_eval|train|eval] [extra_args...]" >&2
  exit 2
fi

CONFIG=$1
SOURCE=$2
OUTPUT_DIR=${3:-outputs}
MODE=${4:-train_eval}
shift $(( $# >= 4 ? 4 : $# ))

case "$SOURCE" in
  natural|painting|cartoon) ;;
  *) echo "Invalid source domain: $SOURCE (expected natural|painting|cartoon)" >&2; exit 2 ;;
esac

DATASET=$(python - "$CONFIG" <<'PY'
import sys, yaml
with open(sys.argv[1]) as f:
    print(yaml.safe_load(f)["experiment"]["dataset"])
PY
)

RUN_NAME="${DATASET}-${SOURCE}"
RUN_DIR="${OUTPUT_DIR}/${RUN_NAME}"
CKPT="${CHECKPOINT:-${RUN_DIR}/ckpt_best_auc.pt}"

if [[ "$MODE" == "train" || "$MODE" == "train_eval" ]]; then
  python -u train.py \
    --config "$CONFIG" \
    --output_dir "$OUTPUT_DIR" \
    --name "$RUN_NAME" \
    --source_domain "$SOURCE" \
    "$@"
fi

if [[ "$MODE" == "eval" || "$MODE" == "train_eval" ]]; then
  if [[ ! -f "$CKPT" ]]; then
    echo "Checkpoint not found: $CKPT" >&2
    exit 1
  fi

  mkdir -p "${RUN_DIR}/results"
  for TARGET in natural painting cartoon; do
    # Closed-World evaluation
    python -u eval.py \
      --config "$CONFIG" \
      --output_dir "$OUTPUT_DIR" \
      --name "$RUN_NAME" \
      --source_domain "$SOURCE" \
      --target_domain "$TARGET" \
      --checkpoint "$CKPT" \
      --results_file "${RUN_DIR}/results/cw_${SOURCE}_to_${TARGET}.json" \
      "$@"

    # Open-World evaluation
    python -u eval.py \
      --config "$CONFIG" \
      --output_dir "$OUTPUT_DIR" \
      --name "$RUN_NAME" \
      --source_domain "$SOURCE" \
      --target_domain "$TARGET" \
      --checkpoint "$CKPT" \
      --open_world \
      --results_file "${RUN_DIR}/results/ow_${SOURCE}_to_${TARGET}.json" \
      "$@"
  done

  python -u tools/tabulate_results.py "${RUN_DIR}/results" --output "${RUN_DIR}/summary.csv"
fi
