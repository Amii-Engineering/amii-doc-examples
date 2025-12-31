#!/bin/bash
#SBATCH --job-name=no-nodes
#SBATCH --ntasks=4
#SBATCH --cpus-per-task=18
#SBATCH --time=1:00

srun --output=no-nodes_%N_%t.txt \
    bash -c '
        echo "hello"
    '
