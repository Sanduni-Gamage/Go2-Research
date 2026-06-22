#!/usr/bin/env bash
# Run 12 resume from model_123650.pt with RSL-RL crash patches applied.
#
# Patches applied to vendored rsl_rl (backups: *.original):
#   - actor_critic.py: NaN-safe sanitisation + clamp on mean/std before Normal()
#   - ppo.py: skip minibatch if loss non-finite (pre-backward) and if any grad
#     non-finite (post-backward, post-clip)
#
# These prevent the RuntimeError: normal expects all elements of std >= 0.0
# cascade (critic divergence -> Inf gradient -> Adam corruption -> std NaN/neg).
#
# Resume from model_123650.pt (latest, post-terrain-patch, 26.7% falls,
# terrain 2.28). Previous attempt crashed in 17 iters; patches should prevent.
set -euo pipefail

echo "[$(date)] Resuming run 12 from model_123650.pt with crash patches"
source /home/anyone/projects/isaac/env_isaaclab/bin/activate
cd /home/anyone/projects/isaac/IsaacLab

exec python scripts/reinforcement_learning/rsl_rl/train.py \
    --task Isaac-Velocity-MixedOutdoor-Unitree-Go2-v0 \
    --headless \
    --num_envs 2048 \
    --max_iterations 250000 \
    --resume \
    --load_run 2026-05-06_18-48-05 \
    --checkpoint model_123650.pt \
    env.scene.terrain.max_init_terrain_level=0 \
    agent.algorithm.learning_rate=1e-4
