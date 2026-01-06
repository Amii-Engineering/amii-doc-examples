#!/bin/bash
#SBATCH --job-name=test-script-memory-usage
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=500M
#SBATCH --time=1:00
#SBATCH --output=test-script-memory-usage_batch.txt

echo "===== Job Info ====="
echo "JobID: $SLURM_JOB_ID"
scontrol show job $SLURM_JOB_ID | grep -E "ReqMem|TRES|NumTasks|Mem|Nodes"
echo ""

# Display current script memory usage before memory write
CG=$(cut -d: -f3 /proc/self/cgroup | head -n1)
CGP="/sys/fs/cgroup${CG}"
echo -n "memory.current: "
cat "$CGP/memory.current"
echo ""

echo "Allocating 400MB MB using tmpfs (/dev/shm) in job script...(should be ok)"
dd if=/dev/zero of=/dev/shm/testmem_batch bs=1M count=400 status=none

# Display current script memory usage after memory write
echo -n "After write, memory.current: "
cat "$CGP/memory.current"
echo ""

echo "Launching srun tasks..."
echo ""

srun --output=test-script-memory-usage_%t.txt \
    bash -c '
        echo "---- Task $SLURM_PROCID on $(hostname) ----"

        # Display current memory usage before memory write
        CG=$(cut -d: -f3 /proc/self/cgroup | head -n1)
        CGP="/sys/fs/cgroup${CG}"
        echo -n "memory.current: "
        cat "$CGP/memory.current"

        echo ""
        echo "Allocating 200MB MB using tmpfs (/dev/shm)...(should be ok)"
        dd if=/dev/zero of=/dev/shm/testmem_${SLURM_PROCID} bs=1M count=200 status=none

        # Display current memory usage after memory write
        echo -n "After write, memory.current: "
        cat "$CGP/memory.current"

        echo Done
    '
