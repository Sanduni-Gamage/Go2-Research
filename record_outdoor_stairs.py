#!/usr/bin/env python3
"""Record Go2 climbing 0.2m-per-step pyramid stairs.

Robot spawns at outer edge, walks toward center platform — climbs ~5-6 steps
of 0.2m each. Tests step-up locomotion at the upper end of what a 0.34m-tall
quadruped can plausibly do without explicit jumping.

Usage:
    python record_outdoor_stairs.py <checkpoint_path> [--steps 3000]
"""
import argparse
import time

parser = argparse.ArgumentParser()
parser.add_argument("checkpoint", help="Path to model checkpoint .pt file")
parser.add_argument("--steps", type=int, default=3000, help="Number of steps to record")
parser.add_argument("--output-dir", default="/tmp/go2_video_stairs", help="Output directory for video")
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
    UnitreeGo2OutdoorEnvCfg_PLAY,
)
from isaaclab_tasks.manager_based.locomotion.velocity.config.go2.agents.rsl_rl_ppo_cfg import (
    UnitreeGo2OutdoorPPORunnerCfg,
)

env_cfg = UnitreeGo2OutdoorEnvCfg_PLAY()
env_cfg.scene.num_envs = 1

# Single tile of pyramid stairs, 0.2m per step.
env_cfg.scene.terrain.terrain_generator = TerrainGeneratorCfg(
    size=(8.0, 8.0),
    border_width=20.0,
    num_rows=1,
    num_cols=1,
    horizontal_scale=0.1,
    vertical_scale=0.005,
    slope_threshold=0.75,
    use_cache=False,
    curriculum=False,
    sub_terrains={
        "stairs": terrain_gen.MeshPyramidStairsTerrainCfg(
            proportion=1.0,
            step_height_range=(0.2, 0.2),  # exact 0.2m steps
            step_width=0.3,
            platform_width=3.0,
            border_width=1.0,
            holes=False,
        ),
    },
)
env_cfg.scene.terrain.max_init_terrain_level = None

# Camera set further back to see the whole pyramid from a side angle
env_cfg.viewer.eye = (5.0, 5.0, 4.0)
env_cfg.viewer.lookat = (0.0, 0.0, 0.5)
env_cfg.viewer.origin_type = "env"
env_cfg.viewer.env_index = 0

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

# Force forward command so the robot tries to walk toward (and up) the center
env_cfg.commands.base_velocity.ranges.lin_vel_x = (1.0, 1.0)
env_cfg.commands.base_velocity.ranges.lin_vel_y = (0.0, 0.0)
env_cfg.commands.base_velocity.ranges.ang_vel_z = (0.0, 0.0)
env_cfg.commands.base_velocity.rel_standing_envs = 0.0
env_cfg.commands.base_velocity.resampling_time_range = (1000.0, 1000.0)

env = gym.make(
    "Isaac-Velocity-Outdoor-Unitree-Go2-Play-v0",
    cfg=env_cfg,
    render_mode="rgb_array",
)

os.makedirs(args.output_dir, exist_ok=True)
env = gym.wrappers.RecordVideo(
    env,
    video_folder=args.output_dir,
    step_trigger=lambda step: step == 0,
    video_length=args.steps,
    disable_logger=True,
)

agent_cfg = UnitreeGo2OutdoorPPORunnerCfg()
agent_cfg.algorithm.num_mini_batches = 1
env_wrapped = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
runner = OnPolicyRunner(env_wrapped, agent_cfg.to_dict(), log_dir=None, device="cuda:0")
runner.load(args.checkpoint)

policy = runner.get_inference_policy(device="cuda:0")
obs = env_wrapped.get_observations()

print(f"Recording {args.steps} steps on 0.2m PYRAMID STAIRS (forward command)...", flush=True)
t0 = time.perf_counter()

for step in range(args.steps):
    with torch.no_grad():
        actions = policy(obs)
    obs, _, _, _ = env_wrapped.step(actions)
    if (step + 1) % 100 == 0:
        elapsed = time.perf_counter() - t0
        fps = (step + 1) / elapsed
        print(f"  step {step+1}/{args.steps} ({fps:.1f} steps/s)", flush=True)

elapsed = time.perf_counter() - t0
print(f"Done. {args.steps} steps in {elapsed:.1f}s ({args.steps/elapsed:.1f} steps/s)", flush=True)
print(f"Video saved to {args.output_dir}/", flush=True)

env.close()
simulation_app.close()
