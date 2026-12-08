#!/bin/bash
#SBATCH --job-name=flowsdf-isic-eval
#SBATCH --partition=qTRDGPU
#SBATCH -A psy53c17
#SBATCH --gres=gpu:A40:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --array=0-4
#SBATCH --output=/home/users/mnizam1/aip/FlowSDF/logs/%x-%A_%a.out

# ISIC evaluation of all conditions (E1, E1-cont, E2, E3, E3b; all seeds of a condition in one task), K=25,
# all thresholds, maps saved (re-score later with --rescore). Run SPLIT=val first and choose every threshold
# there; then SPLIT=test and SPLIT=ph2 once. Rough time per task: val ~0.5 h, test ~5 h, ph2 ~1 h per 3 seeds;
# checkpoints whose maps are already saved are only re-scored, not sampled again.
set -e
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
source /data/users2/mnizam1/miniforge3/bin/activate flowsdf
cd /home/users/mnizam1/aip/FlowSDF
: "${SPLIT:?submit with: sbatch --export=ALL,SPLIT=val|test|ph2 isic_eval.sbatch}"

CONDS=(e1 e1cont e2 e3 e3b)
COND=${CONDS[$SLURM_ARRAY_TASK_ID]}
case $COND in
  e1)     CFG=cfg/isic_e1.yaml;     CK="runs/isic/*_isic_e1_seed*/models/*0000044.pt" ;;
  e1cont) CFG=cfg/isic_e1cont.yaml; CK="runs/isic/*_isic_e1cont_seed*/models/*0000014.pt" ;;
  *)      CFG=cfg/isic_$COND.yaml;  CK="runs/isic/*_isic_final_${COND}_seed*/models/*0000014.pt" ;;
esac
echo "eval $COND on $SPLIT"; ls $CK
python eval_isic.py --config $CFG --split $SPLIT --ckpt $CK --k 25 --amp --out runs/eval_isic/${COND}_${SPLIT}
