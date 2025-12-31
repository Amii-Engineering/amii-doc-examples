#!/bin/bash
#SBATCH --job-name=print-hello-srun
#SBATCH --ntasks=2
#SBATCH --nodes=2
#SBATCH --time=1:00 # request for 1 min to minimize waiting time

srun --output=print-hello-srun_%N_%t.txt \
    bash -c '
        echo "--- Task Execution Details ---"
        # SLURM_PROCID is the global task ID (from 0 up to N-1 total tasks)
        echo "Global Task ID (SLURM_PROCID): $SLURM_PROCID"

        # SLURM_JOB_NODELIST is the list of nodes allocated to the job
        echo "Allocated nodes: $SLURM_JOB_NODELIST"

        # SLURMD_NODENAME holds the name of the physical node where the task is running
        echo "Hello from $SLURMD_NODENAME"

        echo "------------------------------"
    '