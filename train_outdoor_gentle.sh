#!/usr/bin/env bash
# Run 10 (resume @ 2048 envs): Continue gentle outdoor fine-tune from model_65600.pt.
# At 2048 envs we get ~98K samples/iter — matches Unitree's published batch size.
# Algo brought closer to Unitree defaults (24-step rollouts, 5 epochs, 4 minibatches,
# entropy 0.01). LR kept at 1e-4 to protect the checkpoint from catastrophic
# forgetting; env-level config (rewards, DR, terminations) untouched on resume.
set -euo pipefail

echo "[$(date)] Resuming Go2 gentle outdoor fine-tuning (run 10, 2048 envs)"
source /home/anyone/projects/isaac/env_isaaclab/bin/activate
cd /home/anyone/projects/isaac/IsaacLab

exec python scripts/reinforcement_learning/rsl_rl/train.py \
    --task Isaac-Velocity-OutdoorGentle-Unitree-Go2-v0 \
    --headless \
    --num_envs 2048 \
    --max_iterations 5000 \
    --resume \
    --load_run 2026-04-03_22-20-44 \
    --checkpoint model_65600.pt \
    agent.num_steps_per_env=24 \
    agent.algorithm.num_learning_epochs=5 \
    agent.algorithm.num_mini_batches=4 \
    agent.algorithm.entropy_coef=0.01 \
    agent.algorithm.learning_rate=1e-4
