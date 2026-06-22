#!/usr/bin/env python3
"""Play an outdoor-trained Go2 policy on flat terrain.

Uses the outdoor task's observation space (height_scan + lidar) but replaces
the terrain generator with a flat plane so the robot is visible.

Usage:
    python play_outdoor_flat.py <checkpoint_path>
    python play_outdoor_flat.py <checkpoint_path> --low-quality
"""
import argparse
import sys
import time

parser = argparse.ArgumentParser()
parser.add_argument("checkpoint", help="Path to model checkpoint .pt file")
parser.add_argument("--low-quality", action="store_true", help="Minimal rendering for lower GPU usage")
args, _ = parser.parse_known_args()

# Isaac Sim must be launched before any other imports
from isaaclab.app import AppLauncher

# --- KEY INSIGHT ---
# AppLauncher passes width/height/anti_aliasing/renderer directly to SimulationApp,
# which sets them as carb settings BEFORE the app starts. These are the only reliable
# way to control the initial render resolution and AA mode.
#
# Then, when SimulationContext is created later, it calls _apply_render_settings_from_cfg()
# which loads a rendering_mode preset (default: "balanced") and OVERWRITES any carb
# settings you set manually after AppLauncher. The fix is to use --rendering_mode=performance
# AND set RenderCfg on the SimulationCfg before the env is created.
launch_args = {"headless": False}
if args.low_quality:
    # (A) Small viewport resolution: renders fewer pixels = less GPU work
    launch_args["width"] = 640
    launch_args["height"] = 480
    launch_args["window_width"] = 800
    launch_args["window_height"] = 600
    # (B) Disable DLSS AA (0=Off, 1=TAA, 2=FXAA, 3=DLSS, 4=RTXAA) -- DLSS itself uses GPU
    launch_args["anti_aliasing"] = 0
    # (C) Tell AppLauncher to use "performance" rendering preset
    #     This stores it in carb at /isaaclab/rendering/rendering_mode so that
    #     SimulationContext picks it up instead of defaulting to "balanced"
    launch_args["rendering_mode"] = "performance"

app_launcher = AppLauncher(**launch_args)
simulation_app = app_launcher.app

import gymnasium as gym
import torch
import subprocess

from rsl_rl.runners import OnPolicyRunner

import isaaclab.terrains as terrain_gen
from isaaclab.terrains import TerrainGeneratorCfg
from isaaclab.sensors import RayCasterCfg, patterns
from isaaclab.sim import RenderCfg
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

import isaaclab_tasks  # noqa: F401 — registers all tasks
from isaaclab_tasks.manager_based.locomotion.velocity.config.go2.outdoor_env_cfg import (
    UnitreeGo2OutdoorEnvCfg_PLAY,
)
from isaaclab_tasks.manager_based.locomotion.velocity.config.go2.agents.rsl_rl_ppo_cfg import (
    UnitreeGo2OutdoorPPORunnerCfg,
)

# Build env config and swap terrain to flat
env_cfg = UnitreeGo2OutdoorEnvCfg_PLAY()

# --- (D) Configure RenderCfg on the SimulationCfg ---
# This is applied when SimulationContext is created (via _apply_render_settings_from_cfg).
# Settings here override the "performance" preset values from step (C).
if args.low_quality:
    env_cfg.sim.render = RenderCfg(
        rendering_mode="performance",          # load performance.kit preset first
        enable_translucency=False,
        enable_reflections=False,
        enable_global_illumination=False,
        enable_shadows=False,                   # big GPU saver
        enable_ambient_occlusion=False,
        enable_direct_lighting=False,           # use simple ambient instead
        enable_dlssg=False,
        enable_dl_denoiser=False,
        antialiasing_mode="Off",                # no AA overhead
        dlss_mode=0,                            # performance mode if AA were on
        dome_light_upper_lower_strategy=3,      # cheapest dome light sampling
    )
    # render_interval left at default (= decimation = 4) for smooth playback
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

# Create environment
env = gym.make(
    "Isaac-Velocity-OutdoorFlat-Unitree-Go2-Play-v0",
    cfg=env_cfg,
)

# --- (F) Reduce viewport render resolution after env creation ---
# The viewport_api.resolution controls the actual RTX render target size,
# independent of the window size. Halving it quarters the pixel count.
if args.low_quality:
    try:
        from omni.kit.viewport.utility import get_active_viewport
        viewport_api = get_active_viewport()
        if viewport_api is not None:
            viewport_api.resolution = (640, 480)
            print(f"[viewer] Viewport render resolution set to {viewport_api.resolution}")
    except Exception as e:
        print(f"[viewer] Could not set viewport resolution: {e}")

    # Also reduce resolution multiplier via carb (global scaling factor for render resolution)
    import carb
    settings = carb.settings.get_settings()
    settings.set("/app/renderer/resolution/multiplier", 0.5)
    print("[viewer] Low-quality rendering enabled")

# Load agent config and checkpoint
agent_cfg = UnitreeGo2OutdoorPPORunnerCfg()
agent_cfg.algorithm.num_mini_batches = 1
env_wrapped = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
runner = OnPolicyRunner(env_wrapped, agent_cfg.to_dict(), log_dir=None, device="cuda:0")
runner.load(args.checkpoint)

# Run policy with FPS logging
policy = runner.get_inference_policy(device="cuda:0")
obs = env_wrapped.get_observations()

step_count = 0
fps_interval = 20
t_start = time.perf_counter()
gpu_logged = False

while simulation_app.is_running():
    with torch.no_grad():
        actions = policy(obs)
    obs, _, _, _ = env_wrapped.step(actions)
    step_count += 1

    if step_count % fps_interval == 0:
        t_now = time.perf_counter()
        fps = fps_interval / (t_now - t_start)
        print(f"[step {step_count}] {fps:.1f} FPS", flush=True)
        t_start = t_now

        # Log GPU usage once after warmup
        if not gpu_logged and step_count >= 40:
            try:
                result = subprocess.run(
                    ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total", "--format=csv,noheader"],
                    capture_output=True, text=True, timeout=5,
                )
                print(f"[GPU] {result.stdout.strip()}", flush=True)
            except Exception:
                pass
            gpu_logged = True

env.close()
simulation_app.close()
