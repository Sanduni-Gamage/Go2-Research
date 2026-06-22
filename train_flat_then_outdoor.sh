#!/usr/bin/env bash
# Fine-tune the flat-trained Go2 policy on outdoor terrain.
set -euo pipefail

CHECKPOINT="/home/anyone/projects/isaac/IsaacLab/logs/rsl_rl/unitree_go2_outdoor/2026-03-23_21-47-27/model_400.pt"

echo "[$(date)] Starting Go2 outdoor terrain fine-tuning from flat checkpoint: $CHECKPOINT"
source /home/anyone/projects/isaac/env_isaaclab/bin/activate
cd /home/anyone/projects/isaac/IsaacLab

exec python scripts/reinforcement_learning/rsl_rl/train.py \
    --task Isaac-Velocity-Outdoor-Unitree-Go2-v0 \
    --headless \
    --num_envs 128 \
    --max_iterations 13000 \
    --resume \
    --load_run 2026-03-23_21-47-27 \
    --checkpoint model_400.pt
