#!/usr/bin/env bash
# Resume run 12 (MixedOutdoor) as it was — same algo settings, same task,
# from the last checkpoint before it was killed (model_100150.pt).
#
# Settings match the original run 12 process exactly:
#   - Task: Isaac-Velocity-MixedOutdoor-Unitree-Go2-v0
#   - num_envs: 2048 (default)
#   - Algo: 48 / 10 / 8 / 0.005 entropy (UnitreeGo2OutdoorPPORunnerCfg defaults)
#   - max_init_terrain_level: 0
#   - LR: 1e-4 (resume protection)
#
# max_iterations bumped to 250000 (~6-9 days at this pace, can stop anytime).
set -euo pipefail

echo "[$(date)] Resuming run 12 (MixedOutdoor) from model_100150.pt — original algo settings"
source /home/anyone/projects/isaac/env_isaaclab/bin/activate
cd /home/anyone/projects/isaac/IsaacLab

exec python scripts/reinforcement_learning/rsl_rl/train.py \
    --task Isaac-Velocity-MixedOutdoor-Unitree-Go2-v0 \
    --headless \
    --num_envs 2048 \
    --max_iterations 250000 \
    --resume \
    --load_run 2026-04-26_18-49-26 \
    --checkpoint model_100150.pt \
    env.scene.terrain.max_init_terrain_level=0 \
    agent.algorithm.learning_rate=1e-4
