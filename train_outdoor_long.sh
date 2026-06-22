#!/usr/bin/env bash
# Long gentle-extended training (resumes from gentle iter 69950).
# Same OutdoorGentle task, but its config now has 20 rows (vs 10) and wider
# difficulty ranges — random_rough up to 0.08m noise, loose_rocks up to 0.10m
# / 30 rocks, sloped_rough up to ~17 deg. Curriculum stays gradual: low levels
# match what the policy already handles, top half is genuinely new harder ground.
#
# Algo: Unitree-style (24-step rollouts, 5 epochs, 4 minibatches, entropy 0.01).
# LR 1e-4 to protect the resumed policy. max_iterations 250000 ≈ days of training
# at ~2.5s/iter; checkpoints every 50 iters, safe to stop anytime.
set -euo pipefail

echo "[$(date)] Starting Go2 long gentle-extended training (resume from iter 69950)"
source /home/anyone/projects/isaac/env_isaaclab/bin/activate
cd /home/anyone/projects/isaac/IsaacLab

exec python scripts/reinforcement_learning/rsl_rl/train.py \
    --task Isaac-Velocity-OutdoorGentle-Unitree-Go2-v0 \
    --headless \
    --num_envs 2048 \
    --max_iterations 250000 \
    --resume \
    --load_run 2026-04-26_20-12-10 \
    --checkpoint model_69950.pt \
    agent.num_steps_per_env=24 \
    agent.algorithm.num_learning_epochs=5 \
    agent.algorithm.num_mini_batches=4 \
    agent.algorithm.entropy_coef=0.01 \
    agent.algorithm.learning_rate=1e-4
