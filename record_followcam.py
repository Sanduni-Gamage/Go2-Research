#!/usr/bin/env python3
"""Record a follow-camera video of the Go2 policy on a MixedOutdoor PLAY tile.

Differences from record_mixed_outdoor.py:
  - viewer.origin_type = "asset_root", asset_name = "robot"  -> follows the robot
  - eye / lookat tuned for a close trailing third-person framing

Usage:
    python record_followcam.py <checkpoint_path> [--steps 1500] [--output-dir <dir>]
"""
import argparse, sys, time, os

parser = argparse.ArgumentParser()
parser.add_argument("checkpoint")
parser.add_argument("--steps", type=int, default=1500)
parser.add_argument("--output-dir", default="/home/anyone/projects/sim_to_real/videos/play_followcam_run15")
args, _ = parser.parse_known_args()

from isaaclab.app import AppLauncher
app_launcher = AppLauncher(headless=True, enable_cameras=True)
simulation_app = app_launcher.app

import gymnasium as gym
import torch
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
env_cfg.scene.num_envs = 1

# Keep only one terrain tile so the robot has space to roam without leaving the
# rendered area
env_cfg.scene.terrain.terrain_generator.num_rows = 1
env_cfg.scene.terrain.terrain_generator.num_cols = 1

# Follow camera: positioned ~2m behind and 1.2m above the robot base
env_cfg.viewer.origin_type = "asset_root"
env_cfg.viewer.asset_name = "robot"
env_cfg.viewer.env_index = 0
env_cfg.viewer.eye = (-2.0, -2.0, 1.2)
env_cfg.viewer.lookat = (0.0, 0.0, 0.3)

# Pin lidar so we can load the 309-obs checkpoint
env_cfg.scene.lidar = RayCasterCfg(
    prim_path="{ENV_REGEX_NS}/Robot/base",
    offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 0.0)),
    ray_alignment="yaw",
    pattern_cfg=patterns.LidarPatternCfg(
        channels=1, vertical_fov_range=(-2.0, 2.0),
        horizontal_fov_range=(-180.0, 180.0), horizontal_res=5.0,
    ),
    max_distance=10.0, debug_vis=False, mesh_prim_paths=["/World/ground"],
)

env = gym.make(
    "Isaac-Velocity-MixedOutdoor-Unitree-Go2-Play-v0",
    cfg=env_cfg, render_mode="rgb_array",
)
os.makedirs(args.output_dir, exist_ok=True)
env = gym.wrappers.RecordVideo(
    env, video_folder=args.output_dir,
    step_trigger=lambda step: step == 0,
    video_length=args.steps, disable_logger=True,
)

agent_cfg = UnitreeGo2OutdoorPPORunnerCfg()
agent_cfg.algorithm.num_mini_batches = 1
env_wrapped = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
runner = OnPolicyRunner(env_wrapped, agent_cfg.to_dict(), log_dir=None, device="cuda:0")
runner.load(args.checkpoint)
policy = runner.get_inference_policy(device="cuda:0")
obs = env_wrapped.get_observations()

print(f"Recording {args.steps} steps to {args.output_dir} (follow camera)…", flush=True)
t0 = time.perf_counter()
for step in range(args.steps):
    with torch.no_grad():
        actions = policy(obs)
    obs, _, _, _ = env_wrapped.step(actions)
    if (step + 1) % 100 == 0:
        elapsed = time.perf_counter() - t0
        print(f"  step {step+1}/{args.steps} ({(step+1)/elapsed:.1f} steps/s)", flush=True)

elapsed = time.perf_counter() - t0
print(f"Done. {args.steps} steps in {elapsed:.1f} s", flush=True)
env.close(); simulation_app.close()
