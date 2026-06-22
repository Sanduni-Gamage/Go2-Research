#!/usr/bin/env python3
"""PLAY-mode evaluation with metric tracking.

Loads a Go2 outdoor checkpoint, runs the deterministic PLAY config (no DR noise,
no curriculum, 5x5 terrain grid), and reports aggregated metrics across all envs
and per terrain level.

Usage:
    python eval_play_metrics.py <checkpoint_path> [--steps 1000] [--num-envs 50]
"""
import argparse
import json
import sys
import time
from collections import defaultdict

parser = argparse.ArgumentParser()
parser.add_argument("checkpoint", help="Absolute path to model checkpoint .pt file")
parser.add_argument("--steps", type=int, default=1000)
parser.add_argument("--num-envs", type=int, default=50)
parser.add_argument("--output", default="/home/anyone/projects/sim_to_real/eval_play_metrics.json")
args, _ = parser.parse_known_args()

from isaaclab.app import AppLauncher

app_launcher = AppLauncher(headless=True)
simulation_app = app_launcher.app

import os
import gymnasium as gym
import torch
import numpy as np

from rsl_rl.runners import OnPolicyRunner

from isaaclab.sensors import RayCasterCfg, patterns
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.manager_based.locomotion.velocity.config.go2.outdoor_env_cfg import (
    UnitreeGo2MixedOutdoorEnvCfg_PLAY,
)
from isaaclab_tasks.manager_based.locomotion.velocity.config.go2.agents.rsl_rl_ppo_cfg import (
    UnitreeGo2OutdoorPPORunnerCfg,
)

env_cfg = UnitreeGo2MixedOutdoorEnvCfg_PLAY()
env_cfg.scene.num_envs = args.num_envs

# Pin lidar to 72-beam single channel (matches 309-obs checkpoint)
env_cfg.scene.lidar = RayCasterCfg(
    prim_path="{ENV_REGEX_NS}/Robot/base",
    offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 0.0)),
    ray_alignment="yaw",
    pattern_cfg=patterns.LidarPatternCfg(
        channels=1,
        vertical_fov_range=(-2.0, 2.0),
        horizontal_fov_range=(-180.0, 180.0),
        horizontal_res=5.0,
    ),
    max_distance=10.0,
    debug_vis=False,
    mesh_prim_paths=["/World/ground"],
)

env = gym.make("Isaac-Velocity-MixedOutdoor-Unitree-Go2-Play-v0", cfg=env_cfg)

agent_cfg = UnitreeGo2OutdoorPPORunnerCfg()
agent_cfg.algorithm.num_mini_batches = 1
env_wrapped = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
runner = OnPolicyRunner(env_wrapped, agent_cfg.to_dict(), log_dir=None, device="cuda:0")
runner.load(args.checkpoint)

policy = runner.get_inference_policy(device="cuda:0")
obs = env_wrapped.get_observations()

# Per-env state tracking
ep_rewards = np.zeros(args.num_envs)
ep_lengths = np.zeros(args.num_envs)
ep_results = []  # list of dicts: {reward, length, terrain_level, terminated_by}

n_alive = np.ones(args.num_envs, dtype=bool)

# Per-step metrics
all_rewards_per_step = []  # list of np.array len=num_envs

print(f"Evaluating {args.checkpoint}")
print(f"PLAY config: {args.num_envs} envs x {args.steps} steps, deterministic, no DR noise, no curriculum")
print("=" * 80, flush=True)

t0 = time.perf_counter()

for step in range(args.steps):
    with torch.no_grad():
        actions = policy(obs)
    obs, rew, dones, info = env_wrapped.step(actions)

    rew_np = rew.detach().cpu().numpy()
    dones_np = dones.detach().cpu().numpy().astype(bool)
    all_rewards_per_step.append(rew_np.copy())

    ep_rewards += rew_np
    ep_lengths += 1

    # If an env terminated, record its episode and reset its trackers
    for i in np.where(dones_np)[0]:
        # Determine termination type by checking time_outs vs base_contact
        # info contains "time_outs" (truncation) from the wrapper
        time_outs = info.get("time_outs", None)
        if time_outs is not None:
            time_out_i = bool(time_outs[i].cpu().item() if torch.is_tensor(time_outs) else time_outs[i])
        else:
            time_out_i = ep_lengths[i] >= env_cfg.episode_length_s / (env_cfg.sim.dt * env_cfg.decimation) - 1
        ep_results.append({
            "reward": float(ep_rewards[i]),
            "length": int(ep_lengths[i]),
            "terminated_by": "time_out" if time_out_i else "fall",
        })
        ep_rewards[i] = 0.0
        ep_lengths[i] = 0

    if (step + 1) % 200 == 0:
        elapsed = time.perf_counter() - t0
        fps = (step + 1) / elapsed
        print(f"  step {step+1}/{args.steps}  ({fps:.1f} steps/s)  episodes_completed={len(ep_results)}", flush=True)

elapsed = time.perf_counter() - t0

# Aggregate stats from completed episodes
n_eps = len(ep_results)
n_falls = sum(1 for r in ep_results if r["terminated_by"] == "fall")
n_timeouts = sum(1 for r in ep_results if r["terminated_by"] == "time_out")

rewards_completed = [r["reward"] for r in ep_results]
lengths_completed = [r["length"] for r in ep_results]

# Per-step stats (over all envs)
all_step_rewards = np.array(all_rewards_per_step)  # shape (steps, num_envs)
mean_step_reward = float(all_step_rewards.mean())
sum_reward_per_env = float(all_step_rewards.sum(axis=0).mean())  # mean over envs of summed reward

result = {
    "checkpoint": args.checkpoint,
    "config": {
        "num_envs": args.num_envs,
        "steps": args.steps,
        "task": "Isaac-Velocity-MixedOutdoor-Unitree-Go2-Play-v0",
        "deterministic": True,
        "dr_noise": False,
        "curriculum": False,
    },
    "episodes_completed": n_eps,
    "falls": n_falls,
    "timeouts": n_timeouts,
    "fall_rate": n_falls / max(n_eps, 1),
    "timeout_rate": n_timeouts / max(n_eps, 1),
    "mean_episode_reward": float(np.mean(rewards_completed)) if rewards_completed else None,
    "std_episode_reward": float(np.std(rewards_completed)) if rewards_completed else None,
    "mean_episode_length": float(np.mean(lengths_completed)) if lengths_completed else None,
    "max_episode_length": int(max(lengths_completed)) if lengths_completed else None,
    "min_episode_length": int(min(lengths_completed)) if lengths_completed else None,
    "mean_step_reward_overall": mean_step_reward,
    "summed_reward_per_env_mean": sum_reward_per_env,
    "wall_time_s": elapsed,
}

print("=" * 80)
print(json.dumps(result, indent=2))

with open(args.output, "w") as f:
    json.dump(result, f, indent=2)
print(f"\nSaved to {args.output}", flush=True)

env.close()
simulation_app.close()
