#!/usr/bin/env bash
# Sleeps 5 hours then starts Go2 outdoor terrain training.
set -euo pipefail

echo "[$(date)] Sleeping 5 hours before starting training..."
sleep 5h

echo "[$(date)] Starting Go2 outdoor terrain training"
source /home/anyone/projects/isaac/env_isaaclab/bin/activate
cd /home/anyone/projects/isaac/IsaacLab

exec python scripts/reinforcement_learning/rsl_rl/train.py \
    --task Isaac-Velocity-Outdoor-Unitree-Go2-v0 \
    --headless \
    --num_envs 8 \
    agent.algorithm.num_mini_batches=1
