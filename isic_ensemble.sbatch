#!/bin/bash
#SBATCH --job-name=flowsdf-isic-ens
#SBATCH --partition=qTRDGPU
#SBATCH -A psy53c17
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --array=0-4
#SBATCH --output=/home/users/mnizam1/aip/FlowSDF/logs/%x-%A_%a.out

# Seed ensembles (step (a)): one task per condition, ensembles the 5 seeds' saved maps on val, test and PH2.
# CPU only: no sampling, the maps come from isic_eval.sbatch. If the partition refuses a job without a GPU,
# add  #SBATCH --gres=gpu:A40:1  above. Then summarize (seconds):
#     python ensemble_isic.py summarize
set -e
source /data/users2/mnizam1/miniforge3/bin/activate flowsdf
cd /home/users/mnizam1/aip/FlowSDF

CONDS=(e1 e1cont e2 e3 e3b)
COND=${CONDS[$SLURM_ARRAY_TASK_ID]}
for SPLIT in val test ph2; do
  echo "ensemble $COND on $SPLIT"
  python ensemble_isic.py score --config cfg/isic_$COND.yaml --split $SPLIT --eval-dir runs/eval_isic/${COND}_${SPLIT}
done
