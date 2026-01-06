#!/bin/bash
#SBATCH --job-name=test-parallel-step-gpu-contention
#SBATCH --nodes=1
#SBATCH --ntasks=2
#SBATCH --cpus-per-task=1
#SBATCH --mem=500M
#SBATCH --gpus=2
#SBATCH --time=1:30
#SBATCH --output=test-parallel-step-gpu-contention_batch.txt


# step 0
srun --mem=100M --gpus=2 -n1 --output=test-parallel-step-gpu-contention_%s_%t.txt say-hello.sh &
# step 1
srun --mem=100M --gpus=2 -n1 --output=test-parallel-step-gpu-contention_%s_%t.txt say-hello.sh &

wait

echo Done