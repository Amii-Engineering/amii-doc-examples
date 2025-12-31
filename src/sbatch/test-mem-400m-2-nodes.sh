#!/bin/bash
#SBATCH --job-name=test-mem-400m-2-nodes
#SBATCH --ntasks=2
#SBATCH --tasks-per-node=1
#SBATCH --mem=500M
#SBATCH --time=1:00

srun --output=test-mem-400m-2-nodes_%t.txt \
    bash -c '
        echo "===== Job Info ====="
        echo "JobID: $SLURM_JOB_ID"
        scontrol show job $SLURM_JOB_ID | grep -E "ReqMem|TRES|NumTasks|Mem|Nodes"
        echo ""

        echo "---- Task $SLURM_PROCID on $(hostname) ----"

        # Display current memory usage before memory write
        CG=$(cut -d: -f3 /proc/self/cgroup | head -n1)
        CGP="/sys/fs/cgroup${CG}"
        echo "Cgroup path: $CGP"
        echo -n "memory.current: "
        cat "$CGP/memory.current"

        echo ""
        echo "Allocating 400MB MB using tmpfs (/dev/shm)...(should be ok with 2 nodes)"
        dd if=/dev/zero of=/dev/shm/testmem_${SLURM_PROCID} bs=1M count=400 status=none

        # Display current memory usage after memory write
        echo -n "After write, memory.current: "
        cat "$CGP/memory.current"

        echo Done
    '
