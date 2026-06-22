#!/usr/bin/env python3
"""Record Go2 policy on gentle outdoor terrain with FORCED BACKWARD command.

Tests whether the policy handles backward locomotion well.

Usage:
    python record_outdoor_gentle_backward.py <checkpoint_path> [--steps 600]
"""
import argparse
import sys
import time

parser = argparse.ArgumentParser()
parser.add_argument("checkpoint", help="Path to model checkpoint .pt file")
parser.add_argument("--steps", type=int, default=600, help="Number of steps to record")
parser.add_argument("--output-dir", default="/tmp/go2_video_backward", help="Output directory for video")
args, _ = parser.parse_known_args()

from isaaclab.app import AppLauncher

app_launcher = AppLauncher(headless=True, enable_cameras=True)
simulation_app = app_launcher.app

import os
import gymnasium as gym
import torch

from rsl_rl.runners import OnPolicyRunner

from isaaclab.sensors import RayCasterCfg, patterns
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.manager_based.locomotion.velocity.config.go2.outdoor_env_cfg import (
    UnitreeGo2OutdoorGentleEnvCfg_PLAY,
)
from isaaclab_tasks.manager_based.locomotion.velocity.config.go2.agents.rsl_rl_ppo_cfg import (
    UnitreeGo2OutdoorPPORunnerCfg,
)

# Build env config
env_cfg = UnitreeGo2OutdoorGentleEnvCfg_PLAY()
env_cfg.scene.num_envs = 1

# Shrink terrain grid so robot spawns near origin where camera can see it
env_cfg.scene.terrain.terrain_generator.num_rows = 1
env_cfg.scene.terrain.terrain_generator.num_cols = 1

# Force backward command — pin lin_vel_x to -0.8, others to 0
env_cfg.commands.base_velocity.ranges.lin_vel_x = (-0.8, -0.8)
env_cfg.commands.base_velocity.ranges.lin_vel_y = (0.0, 0.0)
env_cfg.commands.base_velocity.ranges.ang_vel_z = (0.0, 0.0)
# Disable random "stand still" envs
env_cfg.commands.base_velocity.rel_standing_envs = 0.0
# Long resampling so command stays fixed
env_cfg.commands.base_velocity.resampling_time_range = (1000.0, 1000.0)

# Set viewer camera to follow robot
env_cfg.viewer.eye = (4.0, 4.0, 3.0)
env_cfg.viewer.lookat = (0.0, 0.0, 0.0)
env_cfg.viewer.origin_type = "env"
env_cfg.viewer.env_index = 0

# Override lidar to 72-beam single channel (matches 309-obs training checkpoints)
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

# Create environment with rgb_array render mode
env = gym.make(
    "Isaac-Velocity-OutdoorGentle-Unitree-Go2-Play-v0",
    cfg=env_cfg,
    render_mode="rgb_array",
)

# Wrap with video recorder
os.makedirs(args.output_dir, exist_ok=True)
env = gym.wrappers.RecordVideo(
    env,
    video_folder=args.output_dir,
    step_trigger=lambda step: step == 0,
    video_length=args.steps,
    disable_logger=True,
)

# Load agent config and checkpoint
agent_cfg = UnitreeGo2OutdoorPPORunnerCfg()
agent_cfg.algorithm.num_mini_batches = 1
env_wrapped = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
runner = OnPolicyRunner(env_wrapped, agent_cfg.to_dict(), log_dir=None, device="cuda:0")
runner.load(args.checkpoint)

# Run policy and record
policy = runner.get_inference_policy(device="cuda:0")
obs = env_wrapped.get_observations()

print(f"Recording {args.steps} steps (BACKWARD: lin_vel_x=-0.8) to {args.output_dir}...", flush=True)
t0 = time.perf_counter()

for step in range(args.steps):
    with torch.no_grad():
        actions = policy(obs)
    obs, _, _, _ = env_wrapped.step(actions)
    if (step + 1) % 50 == 0:
        elapsed = time.perf_counter() - t0
        fps = (step + 1) / elapsed
        print(f"  step {step+1}/{args.steps} ({fps:.1f} steps/s)", flush=True)

elapsed = time.perf_counter() - t0
print(f"Done. {args.steps} steps in {elapsed:.1f}s ({args.steps/elapsed:.1f} steps/s)", flush=True)
print(f"Video saved to {args.output_dir}/", flush=True)

env.close()
simulation_app.close()
