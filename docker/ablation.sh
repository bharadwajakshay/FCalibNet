#!/usr/bin/env bash
# Fusion ablation on one Docker machine: trains the runs one after another, each on all GPUs.
#
#   cross-attention + matching supervision   (crossAttention:1)
#   cost volume     + matching supervision   (costVolume:1)
#   cross-attention, pose loss only          (crossAttention:0)
#
# Usage, from the repo root (survives an SSH disconnect):
#   DATASET_ROOT=/mnt/external_data nohup docker/ablation.sh > logs/ablation.out 2>&1 &
# Settings (environment):
#   DATASET_ROOT       host folder holding the datasets (required), mounted at /datasets
#   FCALIB_BATCH_SIZE  global batch (default 30: 10 per GPU on 3x 12 GB GPUs)
#   RUNS               which runs, in order (default "crossAttention:1 costVolume:1 crossAttention:0")
#
# Restartable: every run resumes from its own latest checkpoint (FCALIB_RESUME=latest; each run has its
# own name), and a run that already finished or stopped early exits straight away. A failed run is
# reported and the next one starts.
set -uo pipefail
cd "$(dirname "$0")/.."
: "${DATASET_ROOT:?set DATASET_ROOT to the host folder holding the datasets}"
export DATASET_ROOT="$(realpath "$DATASET_ROOT")" HOST_UID="$(id -u)" HOST_GID="$(id -g)"
BATCH="${FCALIB_BATCH_SIZE:-30}"
RUNS="${RUNS:-crossAttention:1 costVolume:1 crossAttention:0}"

for run in $RUNS; do
    fusion="${run%%:*}"; flowsup="${run##*:}"
    echo "$(date '+%F %T')  start   fusion=$fusion  supervision=$flowsup  batch=$BATCH  data=$DATASET_ROOT"
    if docker compose -f docker/docker-compose.yml run --rm -T \
            -e FCALIB_FUSION="$fusion" -e FCALIB_FLOWSUP="$flowsup" \
            -e FCALIB_BATCH_SIZE="$BATCH" -e FCALIB_RESUME=latest \
            fcalibnet python src/fcalibnet.py; then
        echo "$(date '+%F %T')  done    fusion=$fusion  supervision=$flowsup"
    else
        echo "$(date '+%F %T')  FAILED  fusion=$fusion  supervision=$flowsup (exit $?), see logs/Train/"
    fi
done
