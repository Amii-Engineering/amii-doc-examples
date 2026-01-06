#!/bin/bash
#SBATCH --job-name=test-cpu-binding
#SBATCH --nodes=1
#SBATCH --ntasks=2
#SBATCH --cpus-per-task=2
#SBATCH --mem=500M
#SBATCH --time=1:00
#SBATCH --output=test-cpu-binding_batch.txt

echo "===== Job Info ====="
echo "JobID: $SLURM_JOB_ID"
scontrol show job $SLURM_JOB_ID | grep -E "ReqMem|TRES|NumTasks|Mem|Nodes"
echo ""

# Display current script memory usage before memory write
grep Cpus_allowed_list /proc/self/status
echo ""

echo "Launching srun tasks..."
echo ""

srun --mem=100M --cpus-per-task=2 --output=test-cpu-binding_%s_%t.txt print-allowed-cpus.sh &
srun --mem=100M --cpus-per-task=2 --output=test-cpu-binding_%s_%t.txt print-allowed-cpus.sh &

wait

echo Done