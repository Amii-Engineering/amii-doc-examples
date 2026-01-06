#!/bin/bash
#SBATCH --job-name=test-parallel-step-mem-contention
#SBATCH --nodes=1
#SBATCH --ntasks=2
#SBATCH --cpus-per-task=1
#SBATCH --mem=500M
#SBATCH --time=1:30
#SBATCH --output=test-parallel-step-mem-contention_batch.txt


# step 0
srun --mem=400M -n1 --output=test-parallel-step-mem-contention_%s_%t.txt say_hello.sh &
# step 1
srun --mem=400M -n1 --output=test-parallel-step-mem-contention_%s_%t.txt say_hello.sh &

wait # wait for all background processes to finish

echo Done