#!/bin/bash
# GPU environment check + short timing run (writes only to the node's /tmp):
#   sbatch slurm/gpu_check.sbatch configs/cesm2/sindy.yaml
#SBATCH --job-name=climlaw-gpucheck
#SBATCH --partition=gpunodes
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
source slurm/env.sh
CONFIG="${1:-configs/cesm2/sindy.yaml}"; shift $(( $# < 1 ? $# : 1 ))
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
python - <<'EOF'
import time, torch
print("torch", torch.__version__, "cuda available:", torch.cuda.is_available())
x = torch.randn(4096, 4096, device="cuda")
t = time.time()
for _ in range(50):
    y = x @ x
torch.cuda.synchronize()
print(f"50 matmuls 4096^2: {time.time() - t:.2f} s on {torch.cuda.get_device_name(0)}")
EOF
/usr/bin/time -v python scripts/train.py --config "$CONFIG" --seed 0 --run-dir "/tmp/climlaw_gpucheck_${SLURM_JOB_ID}" \
  --override train.max_epochs=1 train.steps_per_epoch=200 train.val_batches=2 "$@" 2>&1 \
  | grep -E "device|Loaded|Fitting|Trainable|epoch|Maximum resident|Elapsed|Error|Traceback|memory"
