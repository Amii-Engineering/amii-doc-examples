#!/bin/bash
#SBATCH --job-name=print-hello-single
#SBATCH --ntasks=8
#SBATCH --ntasks-per-node=8
#SBATCH --cpus-per-task=16
#SBATCH --time=1:00 # request for 1 min to minimize waiting time

bash -c '
    echo "--- Task Execution Details ---"
    # SLURM_PROCID is the global task ID (from 0 up to N-1 total tasks)
    echo "Global Task ID (SLURM_PROCID): $SLURM_PROCID"

    # SLURM_JOB_NODELIST is the list of nodes allocated to the job
    echo "Allocated nodes: $SLURM_JOB_NODELIST"

    # SLURMD_NODENAME holds the name of the physical node where the task is running
    echo "Hello from $SLURMD_NODENAME"

    echo "------------------------------"
' > print-hello-single_${SLURMD_NODENAME}_$SLURM_PROCID.txt