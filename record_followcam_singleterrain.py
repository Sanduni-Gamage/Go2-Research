#!/usr/bin/env python3
"""Follow-cam recording forced to a single rough sub-terrain.

Same setup as record_followcam.py but the terrain generator is overridden so
the only tile in the spawn cell is the requested sub-terrain at maximum
difficulty.  Useful for producing one labelled image per terrain type.

Usage:
    python record_followcam_singleterrain.py <checkpoint> <terrain_name> [--steps 300]

terrain_name ∈ {forest_floor, loose_rocks, directional_trenches,
                sloped_rough, steep_washout, bush, stepping_stones,
                hf_pyramid_slope, random_rough}
"""
import argparse, sys, os, time

parser = argparse.ArgumentParser()
parser.add_argument("checkpoint")
parser.add_argument("terrain")
parser.add_argument("--steps", type=int, default=300)
parser.add_argument("--output-dir", default=None)
args, _ = parser.parse_known_args()

OUT = args.output_dir or f"/home/anyone/projects/sim_to_real/videos/followcam_terrain_{args.terrain}"
os.makedirs(OUT, exist_ok=True)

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

# 5-row column of the requested sub-terrain only, with the robot pinned to
# the HARDEST row (difficulty = 1.0) so the terrain looks distinctive in the
# snapshot.
env_cfg.scene.terrain.terrain_generator.num_rows = 5
env_cfg.scene.terrain.terrain_generator.num_cols = 1
env_cfg.scene.terrain.terrain_generator.curriculum = False
env_cfg.scene.terrain.max_init_terrain_level = 4  # 0-indexed -> last row

# Force exactly one sub-terrain at max difficulty by zeroing all others.
sub = env_cfg.scene.terrain.terrain_generator.sub_terrains
if args.terrain not in sub:
    print(f"ERROR: terrain '{args.terrain}' not in MIXED_OUTDOOR sub-terrains "
          f"({list(sub.keys())})", file=sys.stderr)
    sys.exit(2)
for name, cfg in sub.items():
    cfg.proportion = 1.0 if name == args.terrain else 0.0

# Follow camera
env_cfg.viewer.origin_type = "asset_root"
env_cfg.viewer.asset_name = "robot"
env_cfg.viewer.env_index = 0
env_cfg.viewer.eye = (-2.0, -2.0, 1.2)
env_cfg.viewer.lookat = (0.0, 0.0, 0.3)

# Lidar to keep 309-dim obs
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
env = gym.wrappers.RecordVideo(
    env, video_folder=OUT,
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

print(f"Recording {args.terrain} for {args.steps} steps → {OUT}", flush=True)
t0 = time.perf_counter()
for step in range(args.steps):
    with torch.no_grad():
        a = policy(obs)
    obs, _, _, _ = env_wrapped.step(a)
    if (step + 1) % 100 == 0:
        e = time.perf_counter() - t0
        print(f"  step {step+1}/{args.steps}  ({(step+1)/e:.1f} steps/s)", flush=True)

print(f"Done {args.terrain} in {time.perf_counter()-t0:.1f}s", flush=True)
env.close(); simulation_app.close()
