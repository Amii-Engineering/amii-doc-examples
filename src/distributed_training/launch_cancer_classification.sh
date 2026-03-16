#!/bin/bash
#SBATCH --ntasks=2
#SBATCH --tasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=1:00:00
#SBATCH --gpus-per-node=1


# --- FAIL FAST SETTINGS ---
set -euo pipefail

target="${1:?Usage: $0 <target> (e.g. ddp, fsdp)}"

: "${SLURM_JOB_ID:?Error: this script must run within slurm environment. Please run with sbatch.}"

if [ ! -f "cancer-classification-${target}.py" ]; then
  echo "Error: cancer-classification-${target}.py does not exist. Please check the working directory." >&2
  exit 1
fi

rdzv_addr=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
rdzv_ip=$(getent hosts "$rdzv_addr" | awk '{print $1}')
echo "rdzv IP: $rdzv_ip"

# if the app is containerized, we do not need to activate a venv, otherwise, it is necessary on slurm
ACTIVATE_VENV_CMD="source ${SLURM_SUBMIT_DIR}/../../.venv/bin/activate"
srun --output=cancer-classification-"${target}"_%t.txt \
    bash -s <<EOF
        set -euo pipefail
        ${ACTIVATE_VENV_CMD}

        # Count the number of gpus
        if command -v python3 &> /dev/null; then
            num_gpus=\$(python3 -c "import torch; print(torch.cuda.device_count())")
        else
            echo "Error: python3 not found. Cannot determine GPU count." >&2
            exit 1
        fi
        if [[ "\${num_gpus:-0}" -eq 0 ]]; then
            echo "Error: No GPUs detected by PyTorch." >&2
            exit 1
        fi

        torchrun \
            --nnodes="${SLURM_JOB_NUM_NODES}" \
            --nproc_per_node=\${num_gpus} \
            --rdzv_id=123 \
            --rdzv_backend=c10d \
            --rdzv_endpoint=${rdzv_ip}:29500 \
            cancer-classification-${target}.py
EOF

if [ $? -ne 0 ]; then
    echo "Oops, job failed, exiting..." >&2
    exit 1
fi

echo "Job done."