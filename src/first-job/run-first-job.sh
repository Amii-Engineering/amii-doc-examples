#!/bin/bash

# Directives to request cluster resources for this job
#SBATCH --job-name=your-first-job
#SBATCH --ntasks=4 # this job will spawn 4 tasks (processes) in total
#SBATCH --nodes=2 # tasks will be launched on 2 nodes
#SBATCH --mem=500m # 500MB memory per node
#SBATCH --time=1:00 # the wall-clock time of this job (1 minute)
#SBATCH --tasks-per-node=2
#SBATCH --cpus-per-task=2 
#SBATCH --outpu=your-first-job-sbatch.txt

# In summary, this job requests 4 cores and 500 MB of memory per node, with tasks distributed across two nodes.
# In total, this job consumes 8 cores and 1GB memory, even if it is a single process program.

# srun launches tasks based on the task-level resource allocations defined by #SBATCH directives.
# Here, two tasks are started per node, each with 2 cores and 250 MB of memory.
# srun may override these allocations if specified.
# See the Slurm chapter for details.
echo "Launching your first job..."
srun --output=your-first-job_%t.txt \
    python first-job.py

echo Done