#!/bin/bash
#SBATCH -J ts2sc_v15_weightonly
#SBATCH -o v15_%j.out
#SBATCH -e v15_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00
# 提交时指定分区：sbatch -p <分区> v15_submit.sh
set -euo pipefail
echo "[v15] node=$(hostname) partition=${SLURM_JOB_PARTITION:-n/a}"
nvidia-smi -L || true
module load cuda/12.1 2>/dev/null || true
python3 -c 'import torch;print("TORCH",torch.__version__,"CUDA",torch.cuda.is_available(),torch.cuda.get_device_name(0))'
python3 assemble_teacher.py --repo ~/model_repo --out ./teacher_hf
# 零语料：不生成 teacher_targets.npz、不读任何语料文件、不读 tokenizer.json
python3 v15_gpu_train.py \
  --teacher-dir ./teacher_hf \
  --n-probes "${NPROBES:-256}" \
  --hours 24 --max-steps 200000 \
  --out ./v15_out
echo "[verdict]"; cat ./v15_out/v15_verdict.json
