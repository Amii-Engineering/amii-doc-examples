#!/bin/bash
#SBATCH --job-name=test-mem-300m
#SBATCH --nodes=1
#SBATCH --ntasks=2
#SBATCH --mem=500M
#SBATCH --time=1:00

srun --output=test-mem-300m_%t.txt \
    bash -c '
        echo "===== Job Info ====="
        echo "JobID: $SLURM_JOB_ID"
        scontrol show job $SLURM_JOB_ID | grep -E "ReqMem|TRES|NumTasks|Mem|Nodes"
        echo ""

        echo "---- Task $SLURM_PROCID on $(hostname) ----"

        # Display current memory usage before memory write
        CG=$(cut -d: -f3 /proc/self/cgroup | head -n1)
        CGP="/sys/fs/cgroup${CG}"
        echo -n "memory.current: "
        cat "$CGP/memory.current"

        echo ""
        echo "Allocating 300MB MB using tmpfs (/dev/shm)...(should fail)"
        dd if=/dev/zero of=/dev/shm/testmem_${SLURM_PROCID} bs=1M count=300 status=none

        # Display current memory usage after memory write
        echo -n "After write, memory.current: "
        cat "$CGP/memory.current"

        echo Done
    '
