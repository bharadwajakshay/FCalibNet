#!/usr/bin/env bash
# Build and run FCalibNet with Apptainer (or Singularity), e.g. on an HPC cluster.
#
#   apptainer/run.sh build                 build the image from apptainer/fcalibnet.def (no Docker needed)
#   apptainer/run.sh build docker          convert the local Docker image (Docker and Apptainer on one machine)
#   apptainer/run.sh export [file.tar]     save the Docker image to a tar (run where Docker is)...
#   apptainer/run.sh build archive file.tar  ...then convert it where Apptainer is
#
#   apptainer/run.sh train [args]          python src/fcalibnet.py
#   apptainer/run.sh index  -d kitti -p kitti ...      (-p is relative to DATASET_ROOT)
#   apptainer/run.sh verify -n 3 --decalib
#   apptainer/run.sh shell
#   apptainer/run.sh exec <command...>
#
# Settings (environment variables):
#   DATASET_ROOT   folder holding the datasets, mounted at /datasets (default /mnt/data;
#                  relative paths are from the current folder). dataIndex.json stores paths
#                  relative to it, so an index built elsewhere works if the layout matches.
#   FCALIB_SIF     image file (default apptainer/fcalibnet.sif)
#   FCALIB_IMAGE   Docker image for 'build docker' / 'export' (default bharadwajakshay/fcalibnet:latest)
#   FCALIB_BINDS   extra binds, comma separated, e.g. /scratch:/scratch
#   CUDA_VISIBLE_DEVICES is passed through, so Slurm's GPU allocation is respected.
#
# In a Slurm job:  srun apptainer/run.sh train
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SIF="${FCALIB_SIF:-$REPO/apptainer/fcalibnet.sif}"
IMAGE="${FCALIB_IMAGE:-bharadwajakshay/fcalibnet:latest}"
DATASET_ROOT="$(realpath -m "${DATASET_ROOT:-/mnt/data}")"

die() { echo "error: $*" >&2; exit 1; }

apptainer_bin() {
    command -v apptainer || command -v singularity || die "apptainer (or singularity) not found; on a cluster try 'module load apptainer'"
}

build() {
    local how="${1:-def}" bin
    bin="$(apptainer_bin)"
    mkdir -p "$(dirname "$SIF")"
    case "$how" in
        def)
            local fakeroot=()
            [[ $(id -u) -ne 0 ]] && fakeroot=(--fakeroot)
            cd "$REPO"      # %files paths in the definition are relative to the repo root
            "$bin" build "${fakeroot[@]}" "$SIF" apptainer/fcalibnet.def ;;
        docker)
            "$bin" build "$SIF" "docker-daemon://$IMAGE" ;;
        archive)
            [[ -f "${2:-}" ]] || die "usage: $0 build archive <file.tar> (create it with '$0 export')"
            "$bin" build "$SIF" "docker-archive://$(realpath "$2")" ;;
        *) die "unknown build source '$how' (def | docker | archive <file.tar>)" ;;
    esac
    echo "Built $SIF"
}

export_image() {
    local out="${1:-$REPO/apptainer/fcalibnet-docker.tar}"
    command -v docker >/dev/null || die "docker not found"
    docker image inspect "$IMAGE" >/dev/null 2>&1 || die "Docker image $IMAGE not found; run 'make build' first"
    docker save "$IMAGE" -o "$out"
    echo "Saved $IMAGE to $out; copy it to the cluster and run: $0 build archive $(basename "$out")"
}

run() {
    local mode="$1"; shift
    local bin
    bin="$(apptainer_bin)"
    [[ -f "$SIF" ]] || die "no image at $SIF; run '$0 build' first"

    local binds="$REPO:/workspace"
    if [[ -d "$DATASET_ROOT" ]]; then
        binds+=",$DATASET_ROOT:/datasets"
    else
        echo "warning: DATASET_ROOT=$DATASET_ROOT does not exist, not mounted" >&2
    fi
    [[ -n "${FCALIB_BINDS:-}" ]] && binds+=",$FCALIB_BINDS"

    mkdir -p "$REPO/.cache/torch"
    "$bin" "$mode" --nv \
        --bind "$binds" \
        --pwd /workspace \
        --env "TORCH_HOME=/workspace/.cache/torch,MPLCONFIGDIR=/tmp/matplotlib-$(id -u),PYTHONNOUSERSITE=1,FCALIB_DATA_ROOT=/datasets" \
        "$SIF" "$@"
}

cmd="${1:-}"
[[ $# -gt 0 ]] && shift
case "$cmd" in
    build)  build "$@" ;;
    export) export_image "$@" ;;
    train)  run exec python src/fcalibnet.py "$@" ;;
    index)  run exec python src/dataprep/src/dataindex.py "$@" ;;
    verify) run exec python src/dataprep/tests/verifyIndex.py "$@" ;;
    shell)  run shell "$@" ;;
    exec)   run exec "$@" ;;
    *)      sed -n '2,24p' "$0" | sed 's/^# \{0,1\}//'; [[ -z "$cmd" || "$cmd" == -h || "$cmd" == --help ]] || exit 1 ;;
esac
