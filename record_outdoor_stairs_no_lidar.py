#!/usr/bin/env python3
"""LiDAR-ablation version of stair recording.

Identical setup to record_outdoor_stairs.py, except: the last 72 dims of the
observation (the lidar_scan) are overwritten with 10.0 (= max_distance, meaning
'no obstacle in range') before each policy forward pass.

If the policy was relying on LiDAR for stair perception, behavior should
visibly degrade. If the robot climbs identically, the policy isn't using
LiDAR for this task.

Usage:
    python record_outdoor_stairs_no_lidar.py <checkpoint_path> [--steps 3000]
"""
import argparse
import time

parser = argparse.ArgumentParser()
parser.add_argument("checkpoint", help="Path to model checkpoint .pt file")
parser.add_argument("--steps", type=int, default=3000, help="Number of steps to record")
parser.add_argument("--output-dir", default="/tmp/go2_video_stairs_no_lidar", help="Output dir")
parser.add_argument(
    "--lidar-mode",
    choices=["max", "zero", "noise"],
    default="max",
    help="How to ablate LiDAR: max=10.0 (no obstacles), zero=0 (point-blank), noise=random",
)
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

# Same stair config as record_outdoor_stairs.py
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
            step_height_range=(0.2, 0.2),
            step_width=0.3,
            platform_width=3.0,
            border_width=1.0,
            holes=False,
        ),
    },
)
env_cfg.scene.terrain.max_init_terrain_level = None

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

# LiDAR is the last 72 dims of the 309-dim obs (indices 237-308).
LIDAR_START, LIDAR_END = 237, 309
LIDAR_DIM = LIDAR_END - LIDAR_START  # 72


def ablate_lidar(o: torch.Tensor) -> torch.Tensor:
    o = o.clone()
    if args.lidar_mode == "max":
        o[..., LIDAR_START:LIDAR_END] = 10.0  # max_distance, "no obstacle"
    elif args.lidar_mode == "zero":
        o[..., LIDAR_START:LIDAR_END] = 0.0  # could be misinterpreted as obstacle at point-blank
    elif args.lidar_mode == "noise":
        o[..., LIDAR_START:LIDAR_END] = torch.rand_like(o[..., LIDAR_START:LIDAR_END]) * 10.0
    return o


print(
    f"Recording {args.steps} steps on 0.2m stairs WITH LIDAR ABLATED (mode={args.lidar_mode}, "
    f"saturating dims {LIDAR_START}:{LIDAR_END})...",
    flush=True,
)
t0 = time.perf_counter()

for step in range(args.steps):
    with torch.no_grad():
        obs_ablated = ablate_lidar(obs)
        actions = policy(obs_ablated)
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
