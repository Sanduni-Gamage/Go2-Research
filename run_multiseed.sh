#!/usr/bin/env bash
# Multi-seed validation: 3 seeds x 450 iters (~3h each) sequentially
# Same Option C config as run 15, only seed varies
set -uo pipefail

source /home/anyone/projects/isaac/env_isaaclab/bin/activate
cd /home/anyone/projects/isaac/IsaacLab

for SEED in 7 13 99; do
    echo "=== Starting seed $SEED at $(date) ==="
    python -u scripts/reinforcement_learning/rsl_rl/train.py \
        --task Isaac-Velocity-MixedOutdoor-Unitree-Go2-v0 \
        --headless \
        --num_envs 2048 \
        --max_iterations 450 \
        --seed $SEED \
        --resume \
        --load_run 2026-05-12_15-22-27 \
        --checkpoint model_242100.pt \
        env.scene.terrain.max_init_terrain_level=0 \
        env.rewards.foot_clearance.params.target_height=0.10 \
        agent.algorithm.learning_rate=1e-4 \
        > /home/anyone/projects/sim_to_real/run16_seed${SEED}.log 2>&1
    echo "=== Finished seed $SEED at $(date) ==="
    sleep 10  # let GPU memory free between runs
done

echo "=== All seeds complete at $(date) ==="
