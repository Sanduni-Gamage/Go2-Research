#!/usr/bin/env bash
# Resume run 12 (MixedOutdoor) from best checkpoint with the terrain fix applied.
#
# Changes from prior run 12 continuation:
#   - MIXED_OUTDOOR_TERRAINS_CFG (in IsaacLab/.../terrains/config/outdoor.py) edited:
#       directional_trenches.trench_depth_range: (0.3, 0.6) -> (0.05, 0.6)
#       bush.obstacle_height_range:               (0.3, 0.5) -> (0.05, 0.5)
#       steep_washout.slope_range:                (0.436, 0.524) -> (0.05, 0.524)
#       steep_trench_combined.slope_range:        (0.436, 0.524) -> (0.05, 0.524)
#   These give the four impossible-at-row-0 sub-terrains real easy modes,
#   unlocking the curriculum past its previous 1.96 plateau.
#
# Everything else identical to original run 12 (no DR, no LiDAR change):
#   - Task: Isaac-Velocity-MixedOutdoor-Unitree-Go2-v0
#   - num_envs: 2048
#   - Algo: 48/10/8/entropy 0.005 (UnitreeGo2OutdoorPPORunnerCfg defaults)
#   - max_init_terrain_level: 0
#   - LR: 1e-4 (resume protection)
#
# Resume from model_115500.pt (best run 12 lineage checkpoint by lowest falls).
set -euo pipefail

echo "[$(date)] Resuming run 12 from model_115500.pt with terrain fix"
source /home/anyone/projects/isaac/env_isaaclab/bin/activate
cd /home/anyone/projects/isaac/IsaacLab

exec python scripts/reinforcement_learning/rsl_rl/train.py \
    --task Isaac-Velocity-MixedOutdoor-Unitree-Go2-v0 \
    --headless \
    --num_envs 2048 \
    --max_iterations 250000 \
    --resume \
    --load_run 2026-04-27_21-51-23 \
    --checkpoint model_115500.pt \
    env.scene.terrain.max_init_terrain_level=0 \
    agent.algorithm.learning_rate=1e-4
