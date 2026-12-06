#!/bin/bash
#SBATCH --job-name=flowsdf-isic-tune-e2
#SBATCH --partition=qTRDGPU
#SBATCH -A psy53c17
#SBATCH --gres=gpu:A40:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --array=0-9
#SBATCH --output=/home/users/mnizam1/aip/FlowSDF/logs/%x-%A_%a.out

# ISIC tuning stage 1: E2 (uniform boundary BCE) over delta x lambda, plus an E1-cont reference (task 9).
# 3 epochs (~35 min) from the E1 seed-0 epoch-30 checkpoint, then scored on the 100 validation images (K=8,
# all thresholds). Pick delta/lambda on validation Dice/HD95 at each run's best threshold, against task 9.
set -e
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
source /data/users2/mnizam1/miniforge3/bin/activate flowsdf
cd /home/users/mnizam1/aip/FlowSDF

DELTAS=(4 4 4 8 8 8 16 16 16)
LAMS=(0.05 0.1 0.2 0.05 0.1 0.2 0.05 0.1 0.2)
i=$SLURM_ARRAY_TASK_ID
if [ $i -lt 9 ]; then
  CFG=cfg/isic_e2.yaml; NAME=isic_tune_e2_d${DELTAS[$i]}_l${LAMS[$i]}
  SETS="boundary.delta=${DELTAS[$i]} boundary.lam=${LAMS[$i]}"
else
  CFG=cfg/isic_e1cont.yaml; NAME=isic_tune_ref_e1cont; SETS=""
fi
INIT=$(ls runs/isic/*_isic_e1_seed0/models_sanity/*0000030.pt)
echo "task $i: $NAME ($SETS)"

python main.py --config $CFG --seed 0 --init-ckpt "$INIT" --name $NAME --set learning.epochs=3 $SETS
python eval_isic.py --config $CFG --split val --ckpt runs/isic/*_${NAME}_seed0/models/*0000002.pt \
    --k 8 --amp --out runs/eval_isic/tune/${NAME}_val
