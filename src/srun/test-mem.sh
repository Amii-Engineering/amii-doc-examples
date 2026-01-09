#!/bin/bash
#SBATCH --job-name=test-mem
#SBATCH --nodes=1
#SBATCH --ntasks=2
#SBATCH --ntasks-per-node=2
#SBATCH --mem=500M
#SBATCH --time=1:00
#SBATCH --output=test-mem_sbatch.txt

echo "===== Job Info ====="
echo "JobID: $SLURM_JOB_ID"
scontrol show job $SLURM_JOB_ID | grep -E "ReqMem|TRES|NumTasks|Mem|Nodes"
echo ""

echo "Launching srun tasks..."
echo ""

srun --mem=500M --output=test-mem_%t.txt \
    bash -c '
        echo "---- Task $SLURM_PROCID on $(hostname) ----"

        # Display current memory usage before memory write
        CG=$(cut -d: -f3 /proc/self/cgroup | head -n1)
        CGP="/sys/fs/cgroup${CG}"
        echo -n "memory.current: "
        cat "$CGP/memory.current"

        echo ""
        echo "Allocating 400MB MB using tmpfs (/dev/shm)...(should be oom for 1 node and ok for 2)"
        dd if=/dev/zero of=/dev/shm/testmem_${SLURM_PROCID} bs=1M count=400 status=none

        # Display current memory usage after memory write
        echo -n "After write, memory.current: "
        cat "$CGP/memory.current"

        echo Done
    '

echo Done
