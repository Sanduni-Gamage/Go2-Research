#!/usr/bin/env python3
"""Regenerate a transition-level dataset from a trained PPO checkpoint.

This is the companion script that converts the reproducibility-style PPO
release (checkpoints + tfevents + configs) into a true offline-RL /
imitation-learning dataset of (obs, action, reward, next_obs, done) tuples.

The script loads a checkpoint, plays it deterministically in either the
CONTROLLED (DR + curriculum on) or PLAY (DR + curriculum off) environment,
and writes every per-step transition to an HDF5 file with gzip compression.

Usage:
    python tools/generate_transitions.py <checkpoint_path> \
            [--regime controlled|play] \
            [--num-envs 50] [--steps 1000] [--output <path.h5>]

Output HDF5 schema:
    /obs           (T*N, 309)  float32   observation at step t
    /action        (T*N, 12)   float32   action issued at step t
    /reward        (T*N,)      float32   reward returned by step t
    /next_obs      (T*N, 309)  float32   observation at step t+1
    /done          (T*N,)      bool      episode termination at step t
    /time_out      (T*N,)      bool      timeout (True) vs fall (False) on done
    /episode_id    (T*N,)      int32     monotonically-increasing episode index
    /env_id        (T*N,)      int32     parallel-env index in [0, num_envs)
    /step_in_ep    (T*N,)      int32     0-indexed step within episode

    attributes:
        checkpoint, regime, num_envs, num_steps, total_transitions,
        observation_dim, action_dim, dt (s), control_hz,
        wall_time_s, dr_active, curriculum_active, deterministic_policy
"""
import argparse, os, sys, time, json

parser = argparse.ArgumentParser()
parser.add_argument("checkpoint", help="Absolute path to model_*.pt")
parser.add_argument("--regime", choices=["controlled", "play"], default="controlled",
                    help="controlled = DR on, curriculum on; play = DR off, curriculum off")
parser.add_argument("--num-envs", type=int, default=50)
parser.add_argument("--steps", type=int, default=1000)
parser.add_argument("--output", default=None,
                    help="Path for the HDF5 file (default derived from checkpoint name)")
args, _ = parser.parse_known_args()

if args.output is None:
    base = os.path.splitext(os.path.basename(args.checkpoint))[0]
    args.output = f"/home/anyone/projects/sim_to_real/datasets/{base}_{args.regime}.h5"

os.makedirs(os.path.dirname(args.output), exist_ok=True)

# ─── Boot Isaac Sim before any isaaclab imports ──────────────────────────────
from isaaclab.app import AppLauncher
app_launcher = AppLauncher(headless=True)
simulation_app = app_launcher.app

import numpy as np
import torch
import h5py
import gymnasium as gym
from rsl_rl.runners import OnPolicyRunner
from isaaclab.sensors import RayCasterCfg, patterns
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
import isaaclab_tasks  # noqa: F401

if args.regime == "play":
    from isaaclab_tasks.manager_based.locomotion.velocity.config.go2.outdoor_env_cfg import (
        UnitreeGo2MixedOutdoorEnvCfg_PLAY as EnvCfg,
    )
    TASK = "Isaac-Velocity-MixedOutdoor-Unitree-Go2-Play-v0"
    DR_ACTIVE, CURR_ACTIVE = False, False
else:  # controlled
    from isaaclab_tasks.manager_based.locomotion.velocity.config.go2.outdoor_env_cfg import (
        UnitreeGo2MixedOutdoorEnvCfg as EnvCfg,
    )
    TASK = "Isaac-Velocity-MixedOutdoor-Unitree-Go2-v0"
    DR_ACTIVE, CURR_ACTIVE = True, True

from isaaclab_tasks.manager_based.locomotion.velocity.config.go2.agents.rsl_rl_ppo_cfg import (
    UnitreeGo2OutdoorPPORunnerCfg,
)

# ─── Build env ───────────────────────────────────────────────────────────────
env_cfg = EnvCfg()
env_cfg.scene.num_envs = args.num_envs
if args.regime == "controlled":
    env_cfg.scene.terrain.max_init_terrain_level = 0
# Pin lidar to 72-beam single channel for 309-dim obs compatibility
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

env = gym.make(TASK, cfg=env_cfg)
agent_cfg = UnitreeGo2OutdoorPPORunnerCfg()
agent_cfg.algorithm.num_mini_batches = 1
env_wrapped = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
runner = OnPolicyRunner(env_wrapped, agent_cfg.to_dict(), log_dir=None, device="cuda:0")
runner.load(args.checkpoint)
policy = runner.get_inference_policy(device="cuda:0")

obs = env_wrapped.get_observations()
# rsl_rl returns a TensorDict; extract the 'policy' group tensor
def to_tensor(o):
    if hasattr(o, "keys") and "policy" in o.keys():
        return o["policy"]
    return o

N = args.num_envs
T = args.steps
obs_t = to_tensor(obs)
OBS_DIM = obs_t.shape[-1]
print(f"Loaded {args.checkpoint}")
print(f"Regime: {args.regime.upper()}  N={N}  T={T}  obs_dim={OBS_DIM}", flush=True)

# Detect action dim from one rollout step (without consuming the env)
with torch.no_grad():
    a0 = policy(obs)
ACT_DIM = a0.shape[-1]

# ─── Pre-allocate HDF5 file with chunked datasets ───────────────────────────
total = T * N
h5 = h5py.File(args.output, "w")
COMP = dict(compression="gzip", compression_opts=4)
ds_obs       = h5.create_dataset("obs",        (total, OBS_DIM), dtype="float32", **COMP)
ds_action    = h5.create_dataset("action",     (total, ACT_DIM), dtype="float32", **COMP)
ds_reward    = h5.create_dataset("reward",     (total,),         dtype="float32", **COMP)
ds_next_obs  = h5.create_dataset("next_obs",   (total, OBS_DIM), dtype="float32", **COMP)
ds_done      = h5.create_dataset("done",       (total,),         dtype="bool",    **COMP)
ds_timeout   = h5.create_dataset("time_out",   (total,),         dtype="bool",    **COMP)
ds_episode   = h5.create_dataset("episode_id", (total,),         dtype="int32",   **COMP)
ds_env       = h5.create_dataset("env_id",     (total,),         dtype="int32",   **COMP)
ds_step      = h5.create_dataset("step_in_ep", (total,),         dtype="int32",   **COMP)

ep_id_per_env = np.arange(N, dtype=np.int32)
step_in_ep    = np.zeros(N, dtype=np.int32)
next_ep_id    = N

t0 = time.perf_counter()
write_ptr = 0
for step in range(T):
    obs_np = to_tensor(obs).detach().cpu().numpy().astype(np.float32)
    with torch.no_grad():
        actions = policy(obs)
    act_np = actions.detach().cpu().numpy().astype(np.float32)
    obs_next, rew, dones, info = env_wrapped.step(actions)
    rew_np   = rew.detach().cpu().numpy().astype(np.float32)
    done_np  = dones.detach().cpu().numpy().astype(bool)
    obs_next_np = to_tensor(obs_next).detach().cpu().numpy().astype(np.float32)
    time_outs = info.get("time_outs", None)
    if time_outs is None:
        time_out_np = np.zeros(N, dtype=bool)
    else:
        if torch.is_tensor(time_outs):
            time_out_np = time_outs.detach().cpu().numpy().astype(bool)
        else:
            time_out_np = np.asarray(time_outs, dtype=bool)

    sl = slice(write_ptr, write_ptr + N)
    ds_obs[sl]      = obs_np
    ds_action[sl]   = act_np
    ds_reward[sl]   = rew_np
    ds_next_obs[sl] = obs_next_np
    ds_done[sl]     = done_np
    ds_timeout[sl]  = time_out_np
    ds_episode[sl]  = ep_id_per_env
    ds_env[sl]      = np.arange(N, dtype=np.int32)
    ds_step[sl]     = step_in_ep

    # advance bookkeeping
    step_in_ep += 1
    finished = np.where(done_np)[0]
    for i in finished:
        ep_id_per_env[i] = next_ep_id
        next_ep_id += 1
        step_in_ep[i] = 0

    obs = obs_next
    write_ptr += N

    if (step + 1) % 100 == 0:
        elapsed = time.perf_counter() - t0
        print(f"  step {step+1}/{T}  ({(step+1)/elapsed:.1f} steps/s, "
              f"{write_ptr} transitions, {next_ep_id} episodes started)",
              flush=True)

elapsed = time.perf_counter() - t0

# ─── Metadata attributes ────────────────────────────────────────────────────
h5.attrs["checkpoint"]            = args.checkpoint
h5.attrs["regime"]                = args.regime
h5.attrs["task"]                  = TASK
h5.attrs["num_envs"]              = N
h5.attrs["num_steps"]             = T
h5.attrs["total_transitions"]     = total
h5.attrs["observation_dim"]       = OBS_DIM
h5.attrs["action_dim"]            = ACT_DIM
h5.attrs["control_hz"]            = 50.0
h5.attrs["sim_dt_s"]              = 0.005
h5.attrs["decimation"]            = 4
h5.attrs["dr_active"]             = DR_ACTIVE
h5.attrs["curriculum_active"]     = CURR_ACTIVE
h5.attrs["deterministic_policy"]  = True
h5.attrs["wall_time_s"]           = float(elapsed)
h5.attrs["generated_by"]          = "tools/generate_transitions.py"
h5.close()

print()
print(f"=== summary ===")
print(f"  output:            {args.output}")
print(f"  size on disk:      {os.path.getsize(args.output)/1024/1024:.1f} MB")
print(f"  transitions:       {total:,}")
print(f"  episodes spawned:  {next_ep_id}")
print(f"  wall time:         {elapsed:.1f} s")

env.close()
simulation_app.close()
