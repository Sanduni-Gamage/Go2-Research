#!/usr/bin/env bash
# Train Go2 with outdoor obs space (height_scan + lidar) on flat terrain.
# Run 9: Resume from run 8, wider velocity range (1.5 forward), longer strides (threshold 0.2).
set -euo pipefail

echo "[$(date)] Starting Go2 outdoor-flat training (run 9 — wider velocity, longer strides)"
source /home/anyone/projects/isaac/env_isaaclab/bin/activate
cd /home/anyone/projects/isaac/IsaacLab

exec python scripts/reinforcement_learning/rsl_rl/train.py \
    --task Isaac-Velocity-OutdoorFlat-Unitree-Go2-v0 \
    --headless \
    --num_envs 128 \
    --max_iterations 30000 \
    --resume \
    --load_run 2026-03-26_20-57-29 \
    --checkpoint model_29999.pt
