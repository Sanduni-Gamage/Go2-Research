# Unitree Go2 Sim-to-Real Setup

## Overview

This project sets up a sim-to-real reinforcement learning pipeline for the Unitree Go2 quadruped
robot. The end goal is robust walking on rough bush terrain. Two simulation environments are
available:

1. **Isaac Lab** (`unitree_rl_lab` + built-in Isaac Lab tasks) — high-fidelity PhysX sim with
   outdoor terrain, height scan, LiDAR. For final training before real-world deployment.
2. **MuJoCo** (`unitree_rl_mjlab`) — lightweight MuJoCo sim via `mujoco_warp` GPU backend.
   For fast iteration on flat terrain.

Both use PPO (via RSL-RL) and deploy to the physical Go2 via `unitree_sdk2`.

---

## Directory Layout

```
/home/anyone/projects/
├── isaac/                                  # Isaac Lab installation (28 GB)
│   ├── IsaacLab/                           # Isaac Lab 0.50.5 source (7.3 GB)
│   └── env_isaaclab/                       # Python 3.11.14 venv (21 GB)
│                                           #   Isaac Sim 5.1.0, PyTorch 2.7.0+cu128
│
└── sim_to_real/                            # This project
    ├── unitree_rl_lab/                     # Unitree's Isaac Lab RL envs (Go2 flat terrain)
    │   └── source/unitree_rl_lab/          # Editable install into env_isaaclab
    ├── unitree_rl_mjlab/                   # Unitree's MuJoCo RL envs (Go2 flat terrain)
    │   ├── pretrained/go2_velocity_flat/   # HuggingFace pretrained (500 iters)
    │   └── logs/rsl_rl/go2_velocity/       # MuJoCo training runs
    ├── unitree_ros/                        # URDF + mesh files for all Unitree robots
    ├── env_mjlab/                          # Python 3.11.14 venv for MuJoCo pipeline (8.3 GB)
    │                                       #   mjlab 1.2.0, MuJoCo 3.6.0, PyTorch 2.10.0+cu128
    ├── train_outdoor_flat.sh               # Flat terrain training with outdoor obs space
    ├── train_flat_then_outdoor.sh          # Fine-tune flat checkpoint on outdoor terrain
    ├── train_go2_outdoor.sh                # Direct outdoor terrain training
    ├── queue_outdoor_training.sh           # Queued outdoor training (sleep then train)
    ├── play_outdoor_flat.py                # Viewer for outdoor-obs policy on flat terrain
    └── SETUP.md                            # This file

/mnt/data/
├── go2_training/                           # Completed MuJoCo flat-terrain training (50k iters)
│   ├── train.log
│   └── run -> .../logs/rsl_rl/go2_velocity/2026-03-21_23-00-10/
├── go2_outdoor_training/                   # Isaac Lab outdoor terrain training logs
│   └── train.log
├── go2_outdoor_flat_training/              # Isaac Lab flat terrain training logs (current)
│   └── train.log
├── go2_outdoor_finetune/                   # Outdoor fine-tuning logs
│   └── train.log
└── go2_research_dataset_v2/               # Data collection (770+ trajectories)
```

---

## Training History & Results

### 1. MuJoCo Flat Terrain (COMPLETE)

Trained Go2 velocity tracking on flat terrain for 50,000 iterations using MuJoCo.

- Mean reward: 44.29, zero falls, episode length ~max
- Runtime: ~8.5 hours, 512 envs, ~386 MiB GPU
- **Checkpoints:** `/mnt/data/go2_training/run/model_*.pt`
- **ONNX:** `/mnt/data/go2_training/run/policy.onnx`

### 2. Isaac Lab Outdoor from Scratch — 8 envs (FAILED)

First attempt at outdoor terrain with only 8 environments and default PPO config.

- **Result:** 62.5% falls, terrain level stuck at 0, tracking reward near zero
- **Why:** 8 envs × 48 steps = 384 samples/iteration. Far too little data for outdoor terrain.
- **Lesson:** Need more envs, and should train flat first.
- Checkpoints: `logs/rsl_rl/unitree_go2_outdoor/2026-03-23_02-58-11/`

### 3. Isaac Lab Flat Terrain — 128 envs, 400 iters (KILLED EARLY)

Quick flat terrain run with outdoor observation space (height_scan + lidar + magnetometer).

- 97% survival after 400 iterations, but killed early to start outdoor fine-tuning
- Checkpoints: `logs/rsl_rl/unitree_go2_outdoor/2026-03-23_21-47-27/`

### 4. Isaac Lab Outdoor Fine-tune from Flat Checkpoint (FAILED — catastrophic forgetting)

Resumed the 400-iter flat checkpoint on outdoor terrain for 13K iterations.

- Started well (10% falls at iter 1), then regressed to 44% falls
- Terrain level peaked at 2.35 then collapsed to 0
- **Why:** Learning rate too aggressive for transfer, destroyed flat locomotion faster than it learned rough terrain.
- Checkpoints: `logs/rsl_rl/unitree_go2_outdoor/2026-03-23_22-05-23/`

### 5. Isaac Lab Flat Terrain — 128 envs, 15K iters (COMPLETE)

Full flat terrain training with outdoor observation space. Original reward weights.

- **Result:** 99.2% survival, tracking reward 2.88/3.0
- **Problem:** Robot shuffles with small steps, body low to ground
- **Why:** is_alive reward (2.0) too dominant, feet_air_time (0.01) too weak
- Checkpoints: `logs/rsl_rl/unitree_go2_outdoor/2026-03-24_22-20-58/`

### 6. Isaac Lab Flat Terrain — Reward Tuning Round 1 (shuffling persisted)

Resumed from run 5 with adjusted rewards: is_alive 0.5, feet_air_time 1.0, base_height_l2 -1.0.

- Trained ~27K more iterations (41,700 total). Tracking reward reached 2.9/3.0.
- **Problem:** Still shuffling low. Gait rewards too weak vs tracking reward (3.0).
- Checkpoints: `logs/rsl_rl/unitree_go2_outdoor/2026-03-25_06-39-19/`

### 7. Isaac Lab Flat Terrain — Reward Tuning Round 2 (CURRENT — running)

Resumed from run 6 with much stronger gait rewards:

| Reward | Run 5 | Run 6 | Run 7 (current) |
|---|---|---|---|
| track_lin_vel_xy_exp | 3.0 | 3.0 | 3.0 |
| track_ang_vel_z_exp | 2.0 | 2.0 | 2.0 |
| is_alive | 2.0 | 0.5 | **0.2** |
| feet_air_time | 0.01 | 1.0 | **5.0** |
| base_height_l2 | — | -1.0 | **-10.0** |

- 128 envs, 45K max iterations, resumed from model_41700
- **Goal:** Force proper leg lift and upright posture before attempting outdoor terrain
- **Log:** `/mnt/data/go2_outdoor_flat_training/train.log`

---

## Custom Isaac Lab Tasks

We added these tasks to Isaac Lab's Go2 config:

| Task ID | Description |
|---|---|
| `Isaac-Velocity-OutdoorFlat-Unitree-Go2-v0` | Outdoor obs space (height_scan + lidar) on flat terrain |
| `Isaac-Velocity-OutdoorFlat-Unitree-Go2-Play-v0` | Play variant of above |

These are defined in:
- **Env config:** `IsaacLab/source/isaaclab_tasks/.../config/go2/outdoor_env_cfg.py`
- **Task registration:** `IsaacLab/source/isaaclab_tasks/.../config/go2/__init__.py`

The OutdoorFlat task inherits all sensors and observations from the Outdoor task but replaces
terrain with a flat plane. This allows pre-training locomotion before fine-tuning on rough terrain.

---

## How to Run Everything

### Isaac Lab Flat Terrain Training (current workflow)

```bash
# Launch training (128 envs, ~6 GB VRAM, survives logout)
chmod +x /home/anyone/projects/sim_to_real/train_outdoor_flat.sh
nohup /home/anyone/projects/sim_to_real/train_outdoor_flat.sh \
  > /mnt/data/go2_outdoor_flat_training/train.log 2>&1 & disown

# Monitor
tail -30 /mnt/data/go2_outdoor_flat_training/train.log

# Play a checkpoint (opens Isaac Sim GUI)
source /home/anyone/projects/isaac/env_isaaclab/bin/activate
cd /home/anyone/projects/isaac/IsaacLab
python scripts/reinforcement_learning/rsl_rl/play.py \
  --task Isaac-Velocity-OutdoorFlat-Unitree-Go2-Play-v0 \
  --num_envs 1 \
  --checkpoint /full/path/to/model_XXXX.pt
```

### Outdoor Fine-tuning (after flat converges)

```bash
# Edit train_flat_then_outdoor.sh to point to your best flat checkpoint
# Then launch:
nohup /home/anyone/projects/sim_to_real/train_flat_then_outdoor.sh \
  > /mnt/data/go2_outdoor_finetune/train.log 2>&1 & disown
```

**Important for fine-tuning:** Use a lower learning rate to avoid catastrophic forgetting.
The default 5e-4 is too aggressive. Override via Hydra:
```
agent.algorithm.learning_rate=1e-4
```

### MuJoCo Pipeline (lightweight, ~384 MiB GPU)

```bash
source /home/anyone/projects/sim_to_real/env_mjlab/bin/activate
cd /home/anyone/projects/sim_to_real/unitree_rl_mjlab

# Train
WANDB_MODE=disabled python scripts/train.py Unitree-Go2-Flat \
  --env.scene.num-envs=512 --agent.max-iterations=50000

# Play
WANDB_MODE=disabled python scripts/play.py Unitree-Go2-Flat \
  --checkpoint_file=/mnt/data/go2_training/run/model_49999.pt
```

---

## Key Configuration Files

| File | What it controls |
|---|---|
| `.../config/go2/outdoor_env_cfg.py` | Go2 outdoor/flat env configs, reward weights, terrain |
| `.../config/go2/agents/rsl_rl_ppo_cfg.py` | PPO hyperparameters (network size, LR, epochs) |
| `.../config/go2/__init__.py` | Gymnasium task registration |
| `.../velocity/velocity_env_cfg.py` | Base rough terrain config (sensors, observations) |

### Observation Space (309 dims for outdoor tasks)

- base_lin_vel (3), base_ang_vel (3), projected_gravity (3), velocity_commands (3)
- joint_pos (12), joint_vel (12), actions (12)
- height_scan (160 — 1.6m × 1.0m grid at 0.1m)
- lidar_scan (72 — single channel, 360°, 5° resolution)
- magnetometer (3)

**Warning:** The base `velocity_env_cfg.py` lidar config must match what the checkpoint was
trained with (72-beam single channel). A 16-channel 2880-beam lidar was added for data
collection — this produces 3102 obs which is incompatible with the 309-obs checkpoints.

---

## GPU Constraints

| Pipeline | VRAM Required | Safe alongside other work? |
|---|---|---|
| MuJoCo training (512 envs) | ~400 MiB | Yes |
| Isaac Lab training (128 envs) | ~6 GB | Yes (~10 GB free) |
| Isaac Lab training (32 envs) | ~9 GB | Tight |
| Isaac Lab any (base overhead) | ~7 GB minimum | Check nvidia-smi first |

**RTX 4060 Ti: 16 GB VRAM. Data collection uses ~3 GB. Leave 8 GB for other Isaac Sim users.**

---

## Monitoring

```bash
# GPU load
nvidia-smi

# Current flat training
tail -30 /mnt/data/go2_outdoor_flat_training/train.log

# Data collection
tail -20 /tmp/go2_collection_v7.log

# Check running processes
ps aux | grep -E 'train\.py|go2_research' | grep -v grep

# List checkpoints from latest run
ls -t /home/anyone/projects/isaac/IsaacLab/logs/rsl_rl/unitree_go2_outdoor/*/model_*.pt | head
```

---

## Lessons Learned

1. **Don't train outdoor from scratch with few envs.** 8 envs is not enough data for complex terrain. Use 128+ envs.
2. **Train flat first, then fine-tune on rough terrain.** The outdoor curriculum's "easy" level is still rough.
3. **Fine-tuning needs lower LR.** Default 5e-4 causes catastrophic forgetting when transferring from flat to outdoor.
4. **Reward shaping matters more than iterations.** A shuffling gait trained for 41K iterations won't improve — need to fix rewards.
5. **feet_air_time must be strong** (≥5.0) relative to tracking reward (3.0) to prevent shuffling.
6. **base_height_l2 penalty must be strong** (≥-10.0) to prevent crouching.
7. **is_alive should be minimal** (0.2) — high survival bonus encourages conservative/passive behavior.
8. **Check obs space compatibility** before loading checkpoints — the lidar config in velocity_env_cfg.py must match.

---

## Current State (2026-03-25)

- **Flat terrain training (run 7): RUNNING** — 128 envs, 45K iters, stronger gait rewards
  - Log: `/mnt/data/go2_outdoor_flat_training/train.log`
  - Resuming from: `logs/rsl_rl/unitree_go2_outdoor/2026-03-25_06-39-19/model_41700.pt`
- **Data collection: RUNNING** — PID 402205, collecting 462 trajectories from index 581
  - Log: `/tmp/go2_collection_v7.log`
  - Output: `/mnt/data/go2_research_dataset_v2/`
- **Next steps:**
  1. Check if gait improved (proper leg lift, upright posture)
  2. If good, fine-tune on outdoor terrain with lower LR
  3. If still shuffling, further increase feet_air_time / base_height_l2 weights

## Scripts Reference

| Script | Purpose |
|---|---|
| `train_outdoor_flat.sh` | Flat terrain training with outdoor obs space (current) |
| `train_flat_then_outdoor.sh` | Fine-tune flat checkpoint on outdoor terrain |
| `train_go2_outdoor.sh` | Direct outdoor terrain training |
| `queue_outdoor_training.sh` | Queued outdoor training (sleep then train) |
| `play_outdoor_flat.py` | Custom viewer for outdoor-obs policy on flat terrain |

## Hardware

- **GPU:** NVIDIA GeForce RTX 4060 Ti (16 GB VRAM)
- **CPU:** AMD Ryzen 5 5500 (6 cores / 12 threads)
- **RAM:** 32 GB
- **CUDA:** 13.0 (driver 580.126.09)
- **OS:** Ubuntu 24.04 (Linux 6.17.0-14-generic)
