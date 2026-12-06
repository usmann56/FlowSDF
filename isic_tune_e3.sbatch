#!/bin/bash
#SBATCH --job-name=flowsdf-isic-tune-e3
#SBATCH --partition=qTRDGPU
#SBATCH -A psy53c17
#SBATCH --gres=gpu:A40:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --array=0-5
#SBATCH --output=/home/users/mnizam1/aip/FlowSDF/logs/%x-%A_%a.out

# ISIC tuning stage 2: E3 (variance) and E3b (entropy) over gamma, delta and lambda fixed from stage 1.
# 3 epochs from the E1 seed-0 epoch-30 checkpoint, then scored on the validation images (K=8).
set -e
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
source /data/users2/mnizam1/miniforge3/bin/activate flowsdf
cd /home/users/mnizam1/aip/FlowSDF
: "${DELTA:?submit with: sbatch --export=ALL,DELTA=<best delta>,LAM=<best lambda> isic_tune_e3.sbatch}"
: "${LAM:?submit with: sbatch --export=ALL,DELTA=<best delta>,LAM=<best lambda> isic_tune_e3.sbatch}"

WEIGHTINGS=(variance variance variance entropy entropy entropy)
CFGS=(cfg/isic_e3.yaml cfg/isic_e3.yaml cfg/isic_e3.yaml cfg/isic_e3b.yaml cfg/isic_e3b.yaml cfg/isic_e3b.yaml)
GAMMAS=(0.5 1 2 0.5 1 2)
i=$SLURM_ARRAY_TASK_ID
CFG=${CFGS[$i]}; NAME=isic_tune_${WEIGHTINGS[$i]}_g${GAMMAS[$i]}
SETS="boundary.delta=$DELTA boundary.lam=$LAM boundary.gamma=${GAMMAS[$i]}"
INIT=$(ls runs/isic/*_isic_e1_seed0/models_sanity/*0000030.pt)
echo "task $i: $NAME ($SETS)"

python main.py --config $CFG --seed 0 --init-ckpt "$INIT" --name $NAME --set learning.epochs=3 $SETS
python eval_isic.py --config $CFG --split val --ckpt runs/isic/*_${NAME}_seed0/models/*0000002.pt \
    --k 8 --amp --out runs/eval_isic/tune/${NAME}_val
