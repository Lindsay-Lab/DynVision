#!/usr/bin/env bash

# Load project paths from project_paths.py
slurm_logdir=$(python3 -c "
import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join('..')))
from project_paths import project_paths
print(project_paths.logs / 'slurm')
")
echo "slurm log directory: $slurm_logdir"

# Ensure the log directory exists
mkdir -p "$slurm_logdir"

# The log file is named after the command, without slashes. A file name may
# hold at most 255 bytes, so a long command keeps its first 120 characters
# plus a hash of the whole command; the log's first lines hold it in full.
id=$(printf '%s' "$*" | tr '/' '-')
if (( ${#id} > 200 )); then
    id="${id:0:120}_$(printf '%s' "$*" | md5sum | cut -c1-8)"
fi

# Use nohup to run the script in the background and redirect both stdout and stderr to the log file
echo "snakecharm DEBUG: $# args"; printf 'sc arg: [%s]\n' "$@"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
nohup bash "$SCRIPT_DIR/_snakecharm.sh" "$@" > "$slurm_logdir/snakecharm_$id.log" 2>&1 &

pid=$!  # Process ID of the last background command (stop with `kill $pid`)
echo "PID: $pid" >> "$slurm_logdir/snakecharm_$id.log"

echo "Workflow is running in the background (PID: $pid). Check $slurm_logdir/snakecharm_$id.log for details."