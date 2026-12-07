#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 2 ]]; then
  echo "Usage: $0 <dataset: utzappos|mitstates> <data_root> [style: all|painting|cartoon] [extra_args...]" >&2
  exit 2
fi

DATASET=$1
DATA_ROOT=$2
STYLE=${3:-all}
shift $(( $# >= 3 ? 3 : $# ))

case "$DATASET" in
  utzappos)  DATA_DIR="ut-zap50k" ;;
  mitstates) DATA_DIR="mit-states" ;;
  *) echo "Invalid dataset: $DATASET (expected utzappos|mitstates)" >&2; exit 2 ;;
esac

INPUT_ROOT="${DATA_ROOT}/${DATA_DIR}/images"
if [[ ! -d "$INPUT_ROOT" ]]; then
  echo "Input images directory not found: $INPUT_ROOT" >&2
  exit 1
fi

case "$STYLE" in
  all)      STYLES=(painting cartoon) ;;
  painting) STYLES=(painting) ;;
  cartoon)  STYLES=(cartoon) ;;
  *) echo "Invalid style: $STYLE (expected all|painting|cartoon)" >&2; exit 2 ;;
esac

for S in "${STYLES[@]}"; do
  OUTPUT_ROOT="${DATA_ROOT}/${DATA_DIR}/images_${S}_new"
  echo "=========================================="
  echo "Dataset:     ${DATASET} (${DATA_DIR})"
  echo "Style:       ${S}"
  echo "Input Root:  ${INPUT_ROOT}"
  echo "Output Root: ${OUTPUT_ROOT}"
  echo "=========================================="
  python -u tools/generate_stylized_domains.py \
    --input_root "$INPUT_ROOT" \
    --output_root "$OUTPUT_ROOT" \
    --style "$S" \
    --skip_existing \
    "$@"
done
