#!/bin/bash
#SBATCH --job-name=flowsdf-isic-e1cont
#SBATCH --partition=qTRDGPU
#SBATCH -A psy53c17
#SBATCH --gres=gpu:A40:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=05:00:00
#SBATCH --array=0-2
#SBATCH --output=/home/users/mnizam1/aip/FlowSDF/logs/%x-%A_%a.out

# ISIC E1-cont, seeds 0-2 (later 3-4: --array=3-4): original loss, 15 more epochs (~2.8 h) from each seed's E1 epoch-30 checkpoint.
# The control for E2/E3/E3b, which branch from the same checkpoints with the same budget. Needs no tuning, so
# it can start as soon as E1 has written models_sanity/checkpoint_epoch_0000030.pt.
set -e
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
source /data/users2/mnizam1/miniforge3/bin/activate flowsdf
cd /home/users/mnizam1/aip/FlowSDF

SEED=$SLURM_ARRAY_TASK_ID
INIT=$(ls runs/isic/*_isic_e1_seed${SEED}/models_sanity/*0000030.pt)
echo "seed $SEED, init $INIT"
python main.py --config cfg/isic_e1cont.yaml --seed $SEED --init-ckpt "$INIT" --name isic_e1cont
