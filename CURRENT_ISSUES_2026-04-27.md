# Go2 sim-to-real — current issues for deeper research

State as of 2026-04-27 evening. Verified observations only. Things I'm not sure about are explicitly flagged as "unverified hypothesis".

## What's running right now

- **Process**: PID 136888 (started 18:08, ongoing)
- **Run dir**: `/home/anyone/projects/isaac/IsaacLab/logs/rsl_rl/unitree_go2_outdoor/2026-04-27_18-08-31/`
- **Task**: `Isaac-Velocity-OutdoorGentle-Unitree-Go2-v0`
- **Resumed from**: `2026-04-26_20-12-10/model_69950.pt`
- **Log**: `/home/anyone/projects/sim_to_real/run10_long.log`
- **Script**: `/home/anyone/projects/sim_to_real/train_outdoor_long.sh`
- **Algo**: 2048 envs, Unitree-style PPO (24 steps/env, 5 epochs, 4 minibatches, entropy 0.01), LR initial 1e-4, adaptive KL, network `[1024, 512, 256]`
- **Latest checkpoint**: `model_71900.pt` (and saving every 50 iters)

## Performance summary

| Metric | Original run 10 end (iter 65,643) | Current run @ iter ~72,000 | Change |
|---|---|---|---|
| base_contact (falls) | 25.8% | 10.7–12.1% (oscillating) | ↓↓ |
| time_out | 74.2% | 88–89% | ↑ |
| Mean reward | 84.86 | 75–87 | similar |
| Episode length | 875 | 902–960 | ↑ |
| terrain_levels | 5.76 | **5.8 (plateau)** | similar |
| track_lin_vel_xy | 2.24 | 2.24–2.42 | similar |
| track_ang_vel_z | 1.39 | 1.30–1.47 | similar |
| error_vel_xy | 0.30 m/s | 0.25 m/s | ↓ |
| error_vel_yaw | 0.42 rad/s | 0.22 rad/s | ↓↓ |

**Headline issue: curriculum has plateaued at terrain level ~5.8 / 9 max.** Every prior gentle run plateaued at the same level. Adaptive curriculum (`terrain_levels_vel`) keeps difficulty pinned at the policy's competence edge. Falls have stabilized in the 10–12% band. Further improvement appears to require either more terrain headroom (taller curriculum, harder ranges, new terrain types) or different reward shaping.

## Issue 1 — `foot_clearance` reward target is barely above tallest terrain feature

**File**: `/home/anyone/projects/isaac/IsaacLab/source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/velocity/config/go2/outdoor_env_cfg.py:130-135`

```python
foot_clearance = RewTerm(
    func=vel_mdp.foot_clearance_reward,
    weight=1.0,
    params={"target_height": 0.06, "std": 0.25, "tanh_mult": 2.0, ...}
)
```

- `target_height = 0.06 m` — only **2 cm** above gentle's tallest feature (`loose_rocks.rock_height_range = (0.01, 0.04)`).
- `std = 0.25` is wide. Per-foot-per-step reward stays in 0.94–1.00 across foot heights from 0 m to 0.10 m. The reward signal **does not strongly discriminate** between dragging feet and lifting them properly.

**File**: `/home/anyone/projects/isaac/IsaacLab/source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/velocity/mdp/rewards.py` (function `foot_clearance_reward`):

```python
foot_z_target_error = (foot_z_world - target_height)**2
foot_velocity_tanh = tanh(tanh_mult * |horizontal_velocity|)  # ~0 in stance, ~1 in swing
reward = foot_z_target_error * foot_velocity_tanh
return exp(-sum_over_4_feet(reward) / std)
```

Recorded videos in `/home/anyone/projects/sim_to_real/videos/run10_2026-04-27_iter71900/` and `_backward/` may show whether the gait is actually dragging. **Unverified hypothesis**: the policy learned to satisfy the reward with low foot lift because the reward function tolerates it, and it occasionally trips on rocks ≥ 4 cm. Worth watching the videos to confirm.

## Issue 2 — LiDAR sim-to-real gap

**File**: `/home/anyone/projects/isaac/IsaacLab/source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/velocity/config/go2/outdoor_env_cfg.py:54-68`

LiDAR ray-cast is configured with `mesh_prim_paths=["/World/ground"]` — i.e. only the ground mesh is in the ray-cast set. **The robot's own body is not in `mesh_prim_paths`**, so in sim the LiDAR rays pass straight through the dog and produce a clean 360° readout that real hardware cannot.

On real hardware:
- Front: clear (some)
- Sides / rear: blocked by legs, body, batteries
- Effective FOV is much less than 360°

Additionally, the LiDAR is configured with 1 vertical channel at base height (~0.34 m) and `vertical_fov_range=(-2°, 2°)`. On gentle terrain (max obstacle 0.04 m), almost every ray returns max_distance (10 m) regardless of body occlusion — so the LiDAR observation is mostly **uninformative** to the policy on this terrain. The policy is presumably ignoring it. But for richer terrain (bushes, rocks > 0.34 m), the discrepancy between sim and real LiDAR could matter.

## Issue 3 — Step-like terrain absent from gentle mix

**File**: `outdoor_env_cfg.py:230-260` (gentle sub-terrains):

```
random_rough  40%  noise_range=(0.01, 0.03)         smooth bumps
loose_rocks   30%  rock_height=(0.01, 0.04)         small round rocks
sloped_rough  30%  slope=(0.02, 0.15), rough        smooth slopes
```

No `MeshRandomGridTerrainCfg` (boxes), no `MeshPyramidStairsTerrainCfg` (stairs), no `HfSteppingStonesTerrainCfg` (stepping stones). The policy has had no exposure to terrain with vertical step changes other than the small edges of `loose_rocks` (≤4 cm).

**Unverified hypothesis (raised by user)**: the policy struggles when it encounters step-like features. If a fresh terrain extension is attempted, adding boxes / stairs / stepping stones with proportions starting at ~10–15% and small heights matching existing rock scale (≤4 cm) is one path. Avoid extending in multiple ways at once (lesson from earlier this session).

## Issue 4 — Curriculum plateau is intrinsic to the gentle config

The gentle terrain cap is 10 rows × 20 cols = 200 tiles. With ranges `slope ≤ 9°`, `rocks ≤ 4 cm`, `noise ≤ 3 cm`, the hardest tile (level 9) is still mild. Once the policy is competent at level 9, further training only refines that competence — there's no harder ground to climb to.

**Things tried this session that did NOT work**:
- Increasing num_rows to 200 with widened ranges (slope up to 17°, rocks up to 10 cm) → physics blowup from iter 1, error_vel_xy ~150 m/s, base_height_l2 reward ~ -3.86M per episode (base ~28 m off target). 15h of training wasted. **Root cause unverified** — possibly PhysX edge case with 4000 tiles, possibly malformed spawn positions, possibly something else. The 20-row variant briefly looked OK before being killed for an unrelated reason.

**Things tried earlier and partially validated**:
- Switching to `Isaac-Velocity-Outdoor-Unitree-Go2-v0` (full outdoor task with steep slopes, deep trenches, bushes, stepping stones, etc.) — first iteration showed policy struggling immediately (mean reward -2.83 after iter 1). Not a fair test because we killed it before it could adapt, but the full Outdoor task has sub-terrains with HARD floors (e.g., `directional_trenches` are 0.3–0.6 m deep at level 0; the dog's base is 0.34 m off ground). These sub-terrains have no easy-mode in their parameter ranges.

## Issue 5 — Reward shaping was tuned for 128 envs / different exploration regime

Reward weights were tuned across runs 5–7 for the 128-env regime (per `my-backup.md`):
- `is_alive +0.2`, `feet_air_time +0.5` w/ threshold 0.2 s, `foot_clearance +1.0`, `base_height_l2 -5.0`, `flat_orientation_l2 -3.0` (gentle override) / -5.0 (parent), `feet_slide -0.25`

The current setup uses 2048 envs and Unitree-style algo (24/5/4/0.01 entropy). The reward weights were not retuned. **Unverified hypothesis**: in the higher-env regime with higher entropy, some reward terms may have different effective gradient signals. No direct evidence of misalignment in current logs, but reward weight relative magnitudes could be revisited.

## Issue 6 — Adaptive LR has dropped 4.4× already

From the TensorBoard event file (`Loss/learning_rate`):

| Iter | LR |
|---|---|
| 69,950 (initial) | 1.5e-4 |
| 70,403 | 5.06e-5 |
| 70,856 | 5.06e-5 |
| 71,309 | 5.06e-5 |
| 71,761 | 3.375e-5 |

The `desired_kl=0.01` adaptive scheduler is lowering LR. This is expected behavior (it stabilizes updates), but if LR keeps dropping (toward ~1e-5), the policy effectively freezes — learning stalls. Worth watching. Possibly correlated with `entropy_coef=0.01` (vs run 10's 0.005) — higher entropy raises per-update KL → triggers LR decreases.

## What would help (open questions for deeper research)

These are not recommendations — they are questions an agent with more time should investigate:

1. **Visual gait analysis**: open `videos/run10_2026-04-27_iter71900/rl-video-step-0.mp4` and `_backward/rl-video-step-0.mp4`. Determine whether falls are caused by foot dragging on rock edges (Issue 1 → maybe raise `target_height` to 0.10, tighten `std` to 0.05), balance loss on slopes (different fix), or something else.
2. **Per-failure-mode breakdown**: instrument the env to log *what triggered the base_contact* — was it a foot trip, a slip, an overshoot? `Episode_Termination/base_contact` is binary, doesn't tell us proximate cause.
3. **Direct foot-z measurement**: add an obs/log term for mean foot height during swing so we can verify Issue 1 rather than infer.
4. **Step-terrain extension experiment**: add `MeshRandomGridTerrainCfg` at 10–15% proportion to gentle sub-terrains, heights 0.01–0.04 m, `platform_width=2.0`. Observe whether falls rise on those tiles (would confirm step-handling weakness), and whether curriculum advances past level 5.8 once the new sub-terrain is present.
5. **Why did 200-row terrain break?** Diagnose the actual root cause before any future row-count expansion. Hypothesis space: PhysX limits, spawn positioning bugs, mesh corruption (note: lots of `Mesh ... has corrupted data in primvar` warnings appeared in the broken run's startup log). Worth correlating those primvar warnings with the breakage.
6. **Reward weight retuning for high-env regime**: would reverting `entropy_coef` to 0.005 restore tighter action distributions (as in original run 10) without sacrificing the falls improvement we've already gained?
7. **`lin_vel_cmd_levels` curriculum**: Unitree's repo (`unitree_rl_lab/.../tasks/locomotion/mdp/curriculums.py`) implements a velocity-command curriculum that gradually expands command range from (-0.1, 0.1) to (-1.0, 1.0). Currently unused. Probably regressive on a fine-tune resume but might help a from-scratch run on harder terrain.

## Existing approach implementations and documentation in this machine

Locally cloned references — start here, not at external papers. The next agent should read these directly rather than relying on my paper-citation summaries.

### `/home/anyone/projects/walk-these-ways-go2/`

A working fork of [Improbable-AI/walk-these-ways](https://github.com/Improbable-AI/walk-these-ways) adapted for Unitree Go2. README:
> *"This repository is forked from walk-these-ways, which is a Go1 Sim-to-Real Locomotion Starter Kit ... this project aims to train and deploy walk-these-ways on Unitree Go2 by modifying SDK interfaces."*

Has a pretrained checkpoint at `runs/gait-conditioned-agility/pretrain-go2/`. Uses Isaac Gym (not Isaac Lab) and legged_gym. Different RL stack from the current sim_to_real project, but same problem domain. Worth comparing reward weights, terrain config, and gait shaping techniques against the current setup.

### `/home/anyone/projects/unitree_rl_gym/`

Unitree's older legged_gym-based RL implementation. README documents the install/run flow. `legged_gym/envs/` contains the Go2 / G1 / H1 env configs.

### `/home/anyone/projects/go2_research/thesis/`

Six markdown files documenting a thesis-grade research effort on Go2 state estimation:
- `thesis_findings.md` — methodology rationale and results (the most relevant doc; see "Sensor Fusion Design Rationale" and "Architecture Choice Rationale")
- `architecture_details.md` — exact model architectures (R3D-18 CNN ~33.5M params, MViT_V2_S transformer)
- `data_collection.md`, `dataset_details.md` — how the ~627K-clip Go2 dataset was collected
- `results.md`, `results_all_models.md` — quantitative results across configurations

Plus top-level `EXPERIMENT_LOG_V2.md`, `RESULTS.md`, `CHANGES.md` in `go2_research/`.

This research is on a *separate* problem (6-DoF velocity estimation from camera + IMU + magnetometer + joints) — it's the **state estimation** model that consumes data collected from the policy this project is training. Their best result: **MViT + RAFT-Stereo disparity at Test RMSE 0.2090 (Lin RMSE 0.1384 m/s, Ang RMSE 0.2612 rad/s)** on mixed terrain. RQ3 (sim-to-real transfer) is documented as not yet completed.

The training problem (this project) and the state-estimation problem (go2_research) are connected via the dataset pipeline: trained policies generate trajectories → cameras + IMU recorded → state-estimation model trained → eventually deployed alongside policy on real Go2. A consistent gait from this training feeds directly into the quality of the state-estimation training data.

### What this means for the open issues here

For each issue in the previous section, the next agent should check the local references first:

- **Issue 1 (foot clearance)**: walk-these-ways-go2's reward config in `go2_gym/envs/go2/go2_config.py` may use a different gait-shaping approach worth comparing.
- **Issue 2 (LiDAR sim-to-real gap)**: not addressed in any of these — this project's outdoor task has unique perception requirements vs the basic flat / rough configs.
- **Issue 3 (no step terrain)**: walk-these-ways and Unitree's published `velocity_env_cfg.py` both have stepped terrain configs (commented out) that can be referenced for parameters.
- **Issue 4 (curriculum plateau)**: legged_gym's `terrain.py` and Unitree's `lin_vel_cmd_levels` have alternative curriculum mechanisms worth comparing.
- **Issue 5 (reward weights)**: directly diff this project's gentle config rewards vs walk-these-ways-go2's go2_config.py vs Unitree's velocity_env_cfg.py — three implementations of the same robot, three different reward-weight choices.
- **Issue 6 (adaptive LR)**: PPO config files in the same three places.

### Things I should NOT have done in the previous version of this section

I cited external papers (Rudin 2021, Lee 2020, Margolis 2022, Kumar 2021, Cheng 2024) from memory and labeled my uncertainty about them. The user correctly pointed out that **the relevant approach documentation is local on this machine**. The legged_gym lineage is checked out at `/home/anyone/projects/unitree_rl_gym/`, walk-these-ways is at `/home/anyone/projects/walk-these-ways-go2/`, and the in-house thesis research is at `/home/anyone/projects/go2_research/thesis/`. The next agent should read those files directly.

I have not exhaustively read these repositories. The next agent should.

## Files of interest for the next agent

- `/home/anyone/projects/sim_to_real/SETUP.md` — project doc (last updated 2026-03-25, predates runs 8–10)
- `/home/anyone/projects/sim_to_real/SESSION_2026-04-27.md` — full chronology of this session
- `/home/anyone/projects/sim_to_real/my-backup.md` — backup of a prior chat (covers runs 1–10 history)
- `/home/anyone/projects/sim_to_real/run10_long.log` — current training log
- `/home/anyone/projects/sim_to_real/run10_gentle_extended.log` — broken 200-row run (15h of bad data, useful as a negative example)
- `/home/anyone/projects/isaac/IsaacLab/source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/velocity/config/go2/outdoor_env_cfg.py` — task config (currently in original gentle state, post-revert)
- `/home/anyone/projects/isaac/IsaacLab/source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/velocity/mdp/rewards.py` — reward function definitions
- `/home/anyone/projects/isaac/IsaacLab/source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/velocity/mdp/curriculums.py` — `terrain_levels_vel` source
- `/home/anyone/projects/sim_to_real/unitree_rl_lab/source/unitree_rl_lab/unitree_rl_lab/tasks/locomotion/` — Unitree-published reference (clean upstream)
- `/home/anyone/projects/sim_to_real/videos/run10_2026-04-27_iter71900/` — forward-or-random video at iter 71,900
- `/home/anyone/projects/sim_to_real/videos/run10_2026-04-27_iter71900_backward/` — sustained backward (-0.8 m/s) video at iter 71,900
- `/home/anyone/projects/isaac/IsaacLab/logs/rsl_rl/unitree_go2_outdoor/2026-04-27_18-08-31/` — current run dir, contains `params/agent.yaml`, `params/env.yaml`, `events.out.tfevents.*`, all checkpoints
- `/home/anyone/projects/isaac/IsaacLab/logs/rsl_rl/unitree_go2_outdoor/2026-04-26_20-12-10/` — the prior good resume's run dir (where `model_69950.pt` came from)

**Local approach implementations and research docs** (read these instead of paper citations):

- `/home/anyone/projects/walk-these-ways-go2/` — walk-these-ways forked for Go2; pretrained checkpoint in `runs/gait-conditioned-agility/pretrain-go2/`; Go2 reward and env config in `go2_gym/envs/go2/go2_config.py`
- `/home/anyone/projects/unitree_rl_gym/` — Unitree's legged_gym implementation; Go2 envs in `legged_gym/envs/`
- `/home/anyone/projects/go2_research/thesis/` — six-file thesis directory on state estimation (separate but connected workstream)
- `/home/anyone/projects/go2_research/EXPERIMENT_LOG_V2.md`, `RESULTS.md`, `CHANGES.md` — top-level research notes
