#!/bin/bash
#SBATCH --job-name=verify-shell-resources-2-nodes
#SBATCH --output=check-job-script-resources.txt
#SBATCH --ntasks=1              # Request 1 task (just the shell, for simplicity)
#SBATCH --cpus-per-task=4       # Request 4 CPUs in total
#SBATCH --gpus-per-task=2       # Request 2 GPUs in total
#SBATCH --time=1:00

# -----------------------------------------------------------------------------
# Purpose: Verifies the number of CPU cores and GPUs assigned to the primary shell process
# that executes this batch script using environment variables and Cgroup v2 files.
# -----------------------------------------------------------------------------

# --- 1. Cgroup Verification (The most reliable source in Cgroup v2) ---
echo "--- 1. Verification via Cgroup File (Kernel Truth - Cgroup v2) ---"

# In a Slurm Cgroup v2 environment, the path is unified.
# We find the relative path from /proc/$$/cgroup (format: 0::/slurm/uid_.../job_...)
# The relevant file for assigned CPUs is 'cpuset.cpus.effective'
CGROUP_REL_PATH=$(awk -F: '/^0::/ {print $3}' /proc/$$/cgroup)
CGROUP_FILE="/sys/fs/cgroup/$CGROUP_REL_PATH/cpuset.cpus.effective"

echo "Attempting to read Cgroup v2 path for assigned cores..."

if [ -f "$CGROUP_FILE" ]; then
    echo "Cgroup cpuset path:          $CGROUP_FILE"
    echo "Actual Cores Assigned (IDs): $(cat "$CGROUP_FILE")"
    
    # Calculate the number of assigned cores from the cgroup file content
    CORE_LIST=$(cat "$CGROUP_FILE")
    
    # This calculation logic works for comma-separated lists and ranges (e.g., 0-7,16,20-23)
    ASSIGNED_COUNT=0
    
    IFS=',' read -ra RANGES <<< "$CORE_LIST"
    for RANGE in "${RANGES[@]}"; do
        # Check if the entry is a range (e.g., 0-7)
        if [[ $RANGE == *'-'* ]]; then
            # Use bash arithmetic to find the number of cores in the range
            START=$(echo "$RANGE" | awk -F'-' '{print $1}')
            END=$(echo "$RANGE" | awk -F'-' '{print $2}')
            # Calculate (End - Start) + 1
            ASSIGNED_COUNT=$((ASSIGNED_COUNT + END - START + 1))
        else
            # Single core ID
            ASSIGNED_COUNT=$((ASSIGNED_COUNT + 1))
        fi
    done
    
    echo "Number of Cores Assigned (Cgroup): $ASSIGNED_COUNT"
else
    echo "Warning: Cgroup v2 file not found at expected path: $CGROUP_FILE"
    echo "Please verify your Slurm cgroup mount point or use 'taskset' below for verification."
    # Fallback to the v1 path for systems with mixed configuration
    CGROUP_PATH=$(grep 'cpuset' /proc/$$/cgroup | awk -F: '{print $3}')
    V1_FALLBACK_FILE="/sys/fs/cgroup/$CGROUP_PATH/cpuset.cpus"
    if [ -f "$V1_FALLBACK_FILE" ]; then
        echo "Found Cgroup v1 path fallback: $V1_FALLBACK_FILE"
        echo "Actual Cores Assigned (IDs): $(cat "$V1_FALLBACK_FILE")"
    fi
fi

# --- 2. Linux Utility Verification ---
echo ""
echo "--- 2. Verification via 'taskset' Utility ---"

# The 'taskset -c' command reports the CPU affinity list for a given PID.
# This output is reliable regardless of Cgroup version.
echo "Running: taskset -cp $$"
taskset -cp $$

echo "--------------------------------------------------------"

echo -e "\n=== Slurm GPU env vars ==="
        echo "SLURM_GPUS_ON_NODE = $SLURM_GPUS_ON_NODE"
        echo "SLURM_JOB_GPUS     = $SLURM_JOB_GPUS"

echo -e "\n=== nvidia-smi ==="
nvidia-smi --query-gpu=index,name,memory.total --format=csv 2>/dev/null || echo "nvidia-smi not available"

echo "Verification complete. The Cgroup file shows the resource pool allocated by the kernel."