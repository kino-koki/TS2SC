#!/bin/bash
#SBATCH -J ts2sc_v14_native
#SBATCH -o scnet_v14_%j.out
#SBATCH -e scnet_v14_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
# 分区请在提交时用：sbatch -p <你的分区> scnet_submit.sh
# （脚本内部再算 partition 是无效的，作业已经提交了 —— 已修正）
set -euo pipefail
echo "[job] node=$(hostname) partition=${SLURM_JOB_PARTITION:-n/a}"
nvidia-smi -L || true
module load cuda/12.1 2>/dev/null || true
python3 -c 'import torch;print("TORCH",torch.__version__,"CUDA",torch.cuda.is_available(),torch.cuda.get_device_name(0))'
python3 scnet_gpu_train.py \
  --teacher-dir ./teacher_hf \
  --targets teacher_targets.npz \
  --steps "${STEPS:-20000}" --bs "${BS:-16}" --lr 2e-4 \
  --out ./scnet_out
echo "[verdict] $(head -c 600 ./scnet_out/scnet_gpu_verdict.json)"
