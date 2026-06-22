#!/usr/bin/env python3
"""Record a video of the Go2 policy running on flat terrain (headless).

Runs headless with offscreen rendering, records frames via gymnasium's
RecordVideo wrapper, outputs an mp4. Much faster than the live viewer.

Usage:
    python record_outdoor_flat.py <checkpoint_path>
    python record_outdoor_flat.py <checkpoint_path> --steps 500
"""
import argparse
import sys
import time

parser = argparse.ArgumentParser()
parser.add_argument("checkpoint", help="Path to model checkpoint .pt file")
parser.add_argument("--steps", type=int, default=300, help="Number of steps to record")
parser.add_argument("--output-dir", default="/tmp/go2_video", help="Output directory for video")
args, _ = parser.parse_known_args()

from isaaclab.app import AppLauncher

app_launcher = AppLauncher(headless=True, enable_cameras=True)
simulation_app = app_launcher.app

import os
import gymnasium as gym
import torch

from rsl_rl.runners import OnPolicyRunner

import isaaclab.terrains as terrain_gen
from isaaclab.terrains import TerrainGeneratorCfg
from isaaclab.sensors import RayCasterCfg, patterns
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.manager_based.locomotion.velocity.config.go2.outdoor_env_cfg import (
    UnitreeGo2OutdoorFlatEnvCfg_PLAY,
)
from isaaclab_tasks.manager_based.locomotion.velocity.config.go2.agents.rsl_rl_ppo_cfg import (
    UnitreeGo2OutdoorPPORunnerCfg,
)

# Build env config
env_cfg = UnitreeGo2OutdoorFlatEnvCfg_PLAY()
env_cfg.scene.num_envs = 1
env_cfg.scene.terrain.terrain_type = "generator"
env_cfg.scene.terrain.terrain_generator = TerrainGeneratorCfg(
    size=(8.0, 8.0),
    border_width=20.0,
    num_rows=1,
    num_cols=1,
    horizontal_scale=0.1,
    vertical_scale=0.005,
    slope_threshold=0.75,
    use_cache=False,
    sub_terrains={"flat": terrain_gen.MeshPlaneTerrainCfg(proportion=1.0)},
)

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

# Create environment with rgb_array render mode for recording
env = gym.make(
    "Isaac-Velocity-OutdoorFlat-Unitree-Go2-Play-v0",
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

print(f"Recording {args.steps} steps to {args.output_dir}...", flush=True)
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
