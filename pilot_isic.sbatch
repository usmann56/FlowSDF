#!/bin/bash
#SBATCH --job-name=flowsdf-pilot-isic
#SBATCH --partition=qTRDGPU
#SBATCH -A psy53c17
#SBATCH --gres=gpu:A40:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=/home/users/mnizam1/aip/FlowSDF/logs/%x-%j.out

# Compute pilot for ISIC 2018 at 256x256 (professor's request): a few epochs per setting, then s/epoch,
# iterations/s and peak GPU memory. Total cost = s/epoch x epochs x (conditions x seeds).
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
source /data/users2/mnizam1/miniforge3/bin/activate flowsdf
cd /home/users/mnizam1/aip/FlowSDF
nvidia-smi --query-gpu=name,memory.total --format=csv
N_TRAIN=$(($(wc -l < /data/users2/mnizam1/datasets/isic2018_rgb/train.csv) - 1))
EPOCHS=3

run() {  # name, extra overrides
  local name=$1; shift
  nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 1000 > logs/mem_$name.txt &
  local smi=$!
  python main.py --config cfg/isic_e1.yaml --seed 0 --name $name --set learning.epochs=$EPOCHS "$@" || echo "$name failed"
  kill $smi
}

# Without checkpointing even batch 8 runs out of the A40's 44 GB at 256x256 (the full-resolution RRDB encoder).
# use_checkpoint now covers the RRDB trunk too: ~30% more compute, several times less activation memory.
run pilot_bs4                                  general.batch_size=4  model.use_checkpoint=False   # speed reference
run pilot_bs8_ckpt                             general.batch_size=8  model.use_checkpoint=True
run pilot_bs16_ckpt                            general.batch_size=16 model.use_checkpoint=True
run pilot_bs32_ckpt                            general.batch_size=32 model.use_checkpoint=True    # may run out of memory

for name in pilot_bs4 pilot_bs8_ckpt pilot_bs16_ckpt pilot_bs32_ckpt; do
  f=$(ls -d runs/isic/*_${name}_seed0 2>/dev/null | tail -1)
  [ -z "$f" ] && { echo "$name: no run folder"; continue; }
  bs=$(echo $name | grep -o 'bs[0-9]*' | tr -d bs)
  if grep -q OutOfMemoryError $f/simulate.log; then echo "$name: out of memory"; continue; fi
  # skip the first epoch (warm-up, cudnn autotune, worker start) when more than one epoch line was logged
  skip=$(( $(grep -c 'Loss:' $f/simulate.log) > 1 ? 2 : 1 ))
  t=$(grep 'Loss:' $f/simulate.log | tail -n +$skip | awk -F'Time: ' '{gsub("s","",$2); s+=$2; n++} END {if (n) printf "%.1f", s/n}')
  mem=$(sort -n logs/mem_$name.txt | tail -1)
  echo "$name: ${t} s/epoch, $((N_TRAIN / bs)) it/epoch, $(awk -v t=$t -v n=$((N_TRAIN / bs)) 'BEGIN {printf "%.2f", n/t}') it/s, peak ${mem} MiB"
done
echo "delete the pilot runs afterwards: rm -r runs/isic/*_pilot_*"
