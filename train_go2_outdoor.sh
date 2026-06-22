#!/usr/bin/env bash
# Go2 Outdoor Terrain Training (Isaac Lab)
# Height scan + LiDAR + magnetometer, bush/forest/rocks/slopes terrain
# Curriculum auto-increases difficulty as robot improves
#
# Usage:
#   ./train_go2_outdoor.sh           # full outdoor (bush, rocks, slopes, etc.)
#   ./train_go2_outdoor.sh mixed     # 28% standard + 72% outdoor (easier start)
#
# Monitor:
#   tail -30 /mnt/data/go2_outdoor_training/train.log
#   nvidia-smi

set -euo pipefail

TASK="Isaac-Velocity-Outdoor-Unitree-Go2-v0"
if [[ "${1:-}" == "mixed" ]]; then
    TASK="Isaac-Velocity-MixedOutdoor-Unitree-Go2-v0"
fi

LOG_DIR="/mnt/data/go2_outdoor_training"
mkdir -p "$LOG_DIR"

source /home/anyone/projects/isaac/env_isaaclab/bin/activate
cd /home/anyone/projects/isaac/IsaacLab

exec python scripts/reinforcement_learning/rsl_rl/train.py \
    --task "$TASK" \
    --headless \
    --num_envs 8
