#!/bin/bash
#SBATCH --job-name=flowsdf-isic-final
#SBATCH --partition=qTRDGPU
#SBATCH -A psy53c17
#SBATCH --gres=gpu:A40:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --array=0-14
#SBATCH --output=/home/users/mnizam1/aip/FlowSDF/logs/%x-%A_%a.out

# ISIC final runs: E2 (uniform), E3 (variance), E3b (entropy) x seeds 0-4 (task i: condition i/5, seed i%5).
# Seeds 0-2 ran first; for seeds 3-4 only submit with --array=3,4,8,9,13,14.
# Same budget as E1-cont: 15 epochs from
# each seed's E1 epoch-30 checkpoint. delta/lambda from tuning stage 1, gamma from stage 2 (variance and entropy
# separately). E2 ~2.8 h; E3 slower (4 extra no-grad passes per step for the variance).
set -e
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
source /data/users2/mnizam1/miniforge3/bin/activate flowsdf
cd /home/users/mnizam1/aip/FlowSDF
: "${DELTA:?submit with: sbatch --export=ALL,DELTA=..,LAM=..,GAMMA_VAR=..,GAMMA_ENT=.. isic_final.sbatch}"
: "${LAM:?missing LAM}"; : "${GAMMA_VAR:?missing GAMMA_VAR}"; : "${GAMMA_ENT:?missing GAMMA_ENT}"

CONDS=(e2 e3 e3b)
GAMMAS=(1 $GAMMA_VAR $GAMMA_ENT)  # gamma is unused by e2 (uniform weights)
i=$SLURM_ARRAY_TASK_ID
C=$((i / 5)); SEED=$((i % 5))
COND=${CONDS[$C]}; NAME=isic_final_$COND
SETS="boundary.delta=$DELTA boundary.lam=$LAM boundary.gamma=${GAMMAS[$C]}"
INIT=$(ls runs/isic/*_isic_e1_seed${SEED}/models_sanity/*0000030.pt)
echo "task $i: $NAME seed $SEED ($SETS), init $INIT"

python main.py --config cfg/isic_$COND.yaml --seed $SEED --init-ckpt "$INIT" --name $NAME --set $SETS
