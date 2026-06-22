#!/usr/bin/env bash
# Run 12 resume from model_127250.pt with REWARD-SHAPE FIX targeting the
# terrain-level 2.27 plateau.
#
# CHANGES to outdoor_env_cfg.py (backed up at outdoor_env_cfg.py.pre-reward-fix):
#   track_lin_vel_xy_exp std:  sqrt(0.05) -> sqrt(0.25)   (5x wider tolerance)
#   foot_clearance target_height:  0.06 -> 0.10           (above 10cm features)
#   foot_clearance std:        0.25 -> 0.05              (sharper discrimination)
#   flat_orientation_l2 weight:  -5.0 -> -2.5            (permits tilt on slopes)
#   base_height_l2 weight:     -5.0 -> -2.5             (permits crouch over rocks)
#
# Hypothesis: at terrain_level >= 2 the dog needs to slow down, tilt, and
# crouch to clear 10-17cm features. Old reward shape made those behaviors
# net-negative against is_alive, so the policy plateaued. New shape permits
# them while still rewarding gait quality.
#
# Carries forward: 3 rsl_rl patches (crash containment + debug instrumentation)
# in site-packages (originals at *.original; portable patches in rsl_rl_patches/).
#
# Resume from model_127250.pt (latest from run12_patched, 5d uptime, stable).
set -euo pipefail

echo "[$(date)] Resuming run 12 from model_127250.pt with reward-shape fix"
source /home/anyone/projects/isaac/env_isaaclab/bin/activate
cd /home/anyone/projects/isaac/IsaacLab

exec python scripts/reinforcement_learning/rsl_rl/train.py \
    --task Isaac-Velocity-MixedOutdoor-Unitree-Go2-v0 \
    --headless \
    --num_envs 2048 \
    --max_iterations 250000 \
    --resume \
    --load_run 2026-05-11_15-34-55 \
    --checkpoint model_127250.pt \
    env.scene.terrain.max_init_terrain_level=0 \
    agent.algorithm.learning_rate=1e-4
