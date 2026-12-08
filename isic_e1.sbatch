#!/bin/bash
#SBATCH --job-name=flowsdf-isic-e1
#SBATCH --partition=qTRDGPU
#SBATCH -A psy53c17
#SBATCH --gres=gpu:A40:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=14:00:00
#SBATCH --array=0-2
#SBATCH --output=/home/users/mnizam1/aip/FlowSDF/logs/%x-%A_%a.out

# ISIC 2018 E1 (FlowSDF base), seeds 0-2 (later 3-4: sbatch --array=3-4 isic_e1.sbatch): 45 epochs at batch 4, ~8.3 h each on an A40 (compute pilot).
# models_sanity/ keeps epochs 0, 15, 30; epoch 30 is the starting point for E1-cont, E2 and E3.
set -e
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
source /data/users2/mnizam1/miniforge3/bin/activate flowsdf
cd /home/users/mnizam1/aip/FlowSDF

nvidia-smi --query-gpu=name,memory.total --format=csv
python main.py --config cfg/isic_e1.yaml --seed $SLURM_ARRAY_TASK_ID --name isic_e1
