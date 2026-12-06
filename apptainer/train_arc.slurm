#!/bin/bash
# Train FCalibNet on UCalgary ARC (gpu-l40: 2x L40 48 GB, 32 cores per node) with Apptainer.
#
#   mkdir -p logs && sbatch apptainer/train_arc.slurm          # submit from the repo root
#
# GPU jobs on ARC are limited to 24 h. Every job resumes from the newest *Progressive.pth in
# checkpoints/ (FCALIB_RESUME=latest), so a long run is a chain of jobs, each starting when the
# previous one ends:
#
#   jid=$(sbatch --parsable apptainer/train_arc.slurm)
#   for i in 1 2 3; do jid=$(sbatch --parsable --dependency=afterany:$jid apptainer/train_arc.slurm); done
#
# Fusion of LiDAR and camera features (src/config.py): cross-attention by default; for the cost-volume
# ablation submit with  FCALIB_FUSION=costVolume sbatch apptainer/train_arc.slurm  (its own run name, so
# its checkpoints and resume never mix with the cross-attention run). Apptainer passes it into the container.
# Both fusions are trained with the matching supervision by default; FCALIB_FLOWSUP=0 turns it off. The
# ablation runs (each with its own run name):
#   sbatch apptainer/train_arc.slurm                                 cross-attention + supervision
#   FCALIB_FUSION=costVolume sbatch apptainer/train_arc.slurm        cost volume + supervision
#   FCALIB_FLOWSUP=0 sbatch apptainer/train_arc.slurm                cross-attention, pose loss only
#
# Jobs that start after the last epoch exit straight away. To start a new run instead of
# continuing, move the old checkpoints/ folder away first (or set FCALIB_RESUME= below).
#
# Before the first job:
#   - build the image (apptainer/run.sh build) and the index (apptainer/run.sh index ...)
#   - fetch the pretrained ResNet50 weights once on the login node, in case compute nodes are offline:
#       apptainer/run.sh exec python -c "import torchvision; torchvision.models.resnet50(weights='DEFAULT')"
#
#SBATCH --job-name=fcalibnet
#SBATCH --partition=gpu-l40
#SBATCH --nodes=1
#SBATCH --ntasks=1                  # one launcher; it starts one DDP process per GPU
#SBATCH --gres=gpu:2                # both L40s of the node
#SBATCH --cpus-per-task=30          # data-loader workers: (30 / 2 GPUs) - 1 = 14 per GPU, capped by config.numWorkers
#SBATCH --mem=128G
#SBATCH --time=24:00:00             # ARC maximum for GPU partitions
#SBATCH --output=logs/slurm-%x-%j.out
# #SBATCH --account=<allocation>    # if your group has one
# #SBATCH --mail-type=END,FAIL --mail-user=<you>@ucalgary.ca

set -euo pipefail

# Repo root: the folder sbatch was run from (Slurm runs a copy of this script, so its own path is no help)
cd "${SLURM_SUBMIT_DIR}"

# Folder that holds the datasets (kitti_odometry/ ...), mounted at /datasets in the container.
# It must match the layout the index was built with.
export DATASET_ROOT="${DATASET_ROOT:-$HOME/datasets}"

# Continue the newest checkpoint in checkpoints/ if there is one
export FCALIB_RESUME="${FCALIB_RESUME-latest}"

echo "Job ${SLURM_JOB_ID} on $(hostname), $(date)"
echo "GPUs: ${CUDA_VISIBLE_DEVICES:-none}, CPUs: ${SLURM_CPUS_PER_TASK}, data root: ${DATASET_ROOT}, resume: ${FCALIB_RESUME:-off}, fusion: ${FCALIB_FUSION:-crossAttention}, matching supervision: ${FCALIB_FLOWSUP:-1}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

[[ -f data/dataIndex.json ]] || { echo "data/dataIndex.json not found: build it with apptainer/run.sh index"; exit 1; }

# run.sh passes CUDA_VISIBLE_DEVICES and the resume setting into the container; with 2 GPUs
# visible, src/fcalibnet.py starts Distributed Data Parallel training on both.
srun apptainer/run.sh train

echo "Finished $(date)"
