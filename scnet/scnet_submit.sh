#!/bin/bash
#SBATCH -J ts2sc_v14_native
#SBATCH -o scnet_v14_%j.out
#SBATCH -e scnet_v14_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
# 分区名在真实集群上由 sinfo 自动探测；本文件不含虚构分区。
set -euo pipefail
PART=$(sinfo -h -o "%P" 2>/dev/null | head -1 | tr -d '*' || true)
[ -n "$PART" ] && sbatch_extra="--partition=$PART" || sbatch_extra=""
echo "[submit] partition=${PART:-default} gpu=$(nvidia-smi -L | wc -l)"
module load cuda/12.1 2>/dev/null || true
python3 -c 'import torch;print("TORCH",torch.__version__,torch.cuda.is_available())'
python3 scnet_gpu_train.py \
  --targets teacher_targets.npz \
  --steps "${STEPS:-20000}" --bs "${BS:-16}" --lr 2e-4 \
  --out ./scnet_out
echo "[submit] verdict: $(cat ./scnet_out/scnet_gpu_verdict.json | head -c 400)"
