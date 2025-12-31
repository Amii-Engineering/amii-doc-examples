#!/bin/bash
#SBATCH --job-name=test-2-gpus-per-node-2-nodes
#SBATCH --ntasks=4
#SBATCH --tasks-per-node=2
#SBATCH --mem=500M
#SBATCH --time=1:00
#SBATCH --gpus-per-node=2

srun --output=test-2-gpus-per-node-2-nodes_%t.txt \
    bash -c '
        echo "=== Host ==="
        hostname

        # print GPU allocation
        # SLURM_GPUS: Number of GPUs requested. Only set if the -G, --gpus option is specified.
        # SLURM_GPUS_ON_NODE: Number of GPUs allocated on this node.
        # SLURM_JOB_GPUS: The global GPU IDs (NOT the number) of the GPUs allocated to this job. 
        echo -e "\n=== Slurm GPU env vars ==="
        echo "SLURM_GPUS         = $SLURM_GPUS"
        echo "SLURM_GPUS_ON_NODE = $SLURM_GPUS_ON_NODE"
        echo "SLURM_JOB_GPUS     = $SLURM_JOB_GPUS"

        echo -e "\n=== nvidia-smi ==="
        nvidia-smi --query-gpu=index,name,memory.total --format=csv 2>/dev/null || echo "nvidia-smi not available"
    '
