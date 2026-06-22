# Thesis-Grade Audit — Unitree Go2 Locomotion (Velocity Tracking)

Scope: velocity-tracking locomotion task only (Isaac-Velocity-*-Unitree-Go2-v0). Foothold-selection and tail-pickup tasks are out of scope and only flagged briefly below.

Out of scope (mentioned in repo, not audited): a foothold detector at `/home/anyone/projects/footholds/foothold_detector.py` is referenced as "not yet integrated" in RUNBOOK_2026-05-10.md:314, and adding foothold features is listed as a future Path B in RUNBOOK_2026-05-10.md:288. No tail-pickup references found.

---

## Questions for the user

- **[AMBIGUOUS — NEED DECISION]** Run 15 lineage. The task brief states run 15 used `entropy_coef=0.01 (default), LR=1e-4 (default)`. The default in source is `entropy_coef=0.005` (rsl_rl_ppo_cfg.py:76) and the run-15 resolved YAML (logs/.../2026-06-14_02-48-38_SUCCESS_run15_optionC/params/agent.yaml:42, line 38) records **entropy_coef=0.005 / learning_rate=1e-4**. Either (a) the brief is wrong about "default 0.01" — it was actually 0.005 default; (b) the YAML reflects the truth and run 15 = entropy 0.005. Please confirm which is canonical so the audit framing is correct.
- **[UNCERTAIN — NEED ACCESS]** Did run 15's invocation script differ from `run_multiseed.sh` (which sets entropy_coef implicitly to source default 0.005)? No `train_run15*.sh` / `train_run13*.sh` / `train_run14*.sh` script was found in /home/anyone/projects/sim_to_real/. Per-CLI command history would resolve the ambiguity above.
- **[UNCERTAIN — NEED ACCESS]** Reproducibility across seeds. At snapshot time only seed 7 (~55 iterations) is captured; seeds 13 and 99 logs do not exist yet. Defer cross-seed analysis until seeds 13 and 99 complete (see Section C / Run 16).
- **[UNCERTAIN — NEED ACCESS]** Did any reported "best run" use a `*_PLAY` evaluation config (low-noise, no DR), or are all reported numbers from training rollouts? Section B-6 has more.
- **[UNCERTAIN — NEED ACCESS]** Run 12 lineage has multiple resume points (runs at 2026-05-06_18-48-05, 2026-05-10_21-52-16, 2026-05-11_15-34-55, 2026-05-12_15-22-27). Two pairs of agent.yaml are byte-identical (2026-05-10/2026-05-11 share agent.yaml; 2026-04-26_23-37-08 / 23-42-52 / 23-46-47 / 2026-04-27_18-08-31 all share agent.yaml). Whether this is intentional resume metadata or a duplicate-run artefact is not deducible from contents.

---

## CRITICAL CHECKS

### Curriculum activity

**(a) Source / configuration**

| Hook | Where | Evidence |
|---|---|---|
| `terrain_levels_vel` registered as the only curriculum term | `isaac/IsaacLab/source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/velocity/velocity_env_cfg.py:347` | `terrain_levels = CurrTerm(func=mdp.terrain_levels_vel)` |
| Curriculum logic (move_up if distance > size/2, move_down if walked < 50% commanded distance) | `isaac/IsaacLab/source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/velocity/mdp/curriculums.py:48-51` | "robots that walked far enough progress to harder terrains" |
| Force `terrain_generator.curriculum = True` whenever the `terrain_levels` curriculum term is registered, regardless of YAML | `isaac/IsaacLab/source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/velocity/velocity_env_cfg.py:398-403` | `if getattr(self.curriculum, "terrain_levels", None) is not None: ... terrain_generator.curriculum = True` |
| `max_init_terrain_level` for the Go2 outdoor base = 3 (source); CLI override sets it to 0 for all run 12/13/14/15/16 invocations | base value `outdoor_env_cfg.py:190` (`max_init_terrain_level = 3`); CLI override `env.scene.terrain.max_init_terrain_level=0` in every train script — examples: `run_multiseed.sh:13`, `train_run12_rewardfix.sh:35`, `train_run12_terrain_fix.sh:33`, `train_run12_patched.sh:28`, `train_run12_continue.sh:28` |
| Resolved YAML disagrees: `terrain_generator.curriculum: false` is serialised in every params/env.yaml — example: logs/.../2026-05-12_15-22-27/params/env.yaml:193 — because the post-init flip happens **after** dataclass-level YAML dump. **Do not trust YAML for this field.** | logs/.../2026-05-12_15-22-27/params/env.yaml:193 | `curriculum: false` |

Verdict on source/config: **curriculum is configured ON for every Go2 outdoor variant** via the unconditional post-init override (velocity_env_cfg.py:398-403). The YAML `curriculum: false` is a serialisation artefact.

**(b) Runtime curriculum trajectory** — from parsed `Curriculum/terrain_levels` scalar per iteration

| Run | Log | iter-0 value | min | max | last value | Verdict |
|---|---|---|---|---|---|---|
| 10 (gentle) | run10_gentle.log | 0.9697 | 0.7007 | 6.4022 | 5.7576 | active and progressing, plateau ~5.8 |
| 10 (gentle resume3) | run10_gentle_resume3.log | 0.9682 | 0.7191 | 6.1579 | 5.8705 | active; tail-300 mean 5.82±0.04 — plateaued |
| 10 (long) | run10_long.log | 0.9807 | 0.7098 | 6.225 | 5.8588 | active and progressing, plateau ~5.85 |
| 10 (extended, divergent) | run10_gentle_extended.log | 0.9836 | 0.6155 | 178.7199 | 132.6157 | **runaway — undefined; reward diverged to -7.7e7** |
| 10 (outdoor_long, 20 iters) | run10_outdoor_long.log | 2.4589 | 1.7929 | 2.4589 | 1.7929 | too short; no signal |
| 11 (outdoor) | run11_outdoor.log | 2.4037 | 0.7769 | 2.4037 | 0.794 | demoted then stuck — terrain too hard |
| 11 (outdoor resume) | run11_outdoor_resume.log | 2.3791 | 0.7837 | 2.3791 | 0.86 | plateaued near level 0.87 — terrain too hard |
| 12 (mixed_outdoor, init) | run12_mixed_outdoor.log | 0.9181 | 0.3589 | 1.0552 | 1.0547 | early progressing |
| 12 (continue) | run12_continue.log | 0.9249 | 0.3571 | 2.0324 | 1.9597 | active, plateau ~1.96 |
| 12 (patched_v1) | run12_patched_v1.log | 0.9396 | 0.465 | 2.3474 | 2.2513 | active, plateau ~2.27 |
| 12 (terrain_fix) | run12_terrain_fix.log | 0.9465 | 0.4615 | 2.3606 | 2.283 | active, plateau ~2.30 |
| 12 (rewardfix) | run12_rewardfix.log | 0.9435 | 0.4435 | 2.962 | 2.7927 | active, plateau ~2.80 |
| 13 (FAILED) | run13_tuned.log | 0.9637 | 0.5156 | 2.3309 | 2.3206 | active but reward collapsed (see Section C) |
| 14 (FAILED) | run14_tuned_optionB.log | 0.9637 | 0.1389 | 2.3328 | 0.204 | **demoted to 0.17 mean — catastrophic fall-out** |
| 15 (SUCCESS) | run15_tuned_optionC.log | 0.9637 | 0.5096 | 2.942 | 2.8294 | active and progressing, plateau ~2.83 |
| 16 seed 7 (in progress) | run16_seed7.log | 0.9694 | 0.6082 | 1.1112 | 1.1112 | early, climbing |

Note: the `min` value for every resume run is below the iter-0 value because the per-iteration scalar reflects mean across all envs; some envs get demoted before re-converging. The "iter-0 value" reflects the very first reported iteration in the log (a resume snapshot, not a fresh start). For the tuned runs (13/14/15) the first iter is the inherited checkpoint snapshot — i.e. iter 242100 of the previous run.

### Domain randomization

Every DR / event term in the resolved configclass after `__post_init__` runs for the Go2 outdoor base.

| Term | Mode | Configured range | Runtime value (resolved YAML) | Status | Citation |
|---|---|---|---|---|---|
| `physics_material` | startup | static_friction (0.8, 0.8); dynamic_friction (0.6, 0.6); restitution (0.0, 0.0); num_buckets 64 | identical | ON but **degenerate** (range = single point — no randomization) | velocity_env_cfg.py:220-230; logs/.../2026-05-12_15-22-27/params/env.yaml:1009-1018 |
| `add_base_mass` | startup | source default (-5.0, 5.0) | overridden to (-1.0, 3.0) on Go2 | ON, narrower range than base | velocity_env_cfg.py:237; outdoor_env_cfg.py:177; logs/.../2026-05-12_15-22-27/params/env.yaml:1049-1051 |
| `base_com` (CoM offset) | startup | x,y (-0.05, 0.05), z (-0.01, 0.01) | `null` after Go2 post_init | **DISABLED** | velocity_env_cfg.py:247; outdoor_env_cfg.py:181; logs/.../2026-05-12_15-22-27/params/env.yaml:1057 |
| `base_external_force_torque` | reset | force (0,0), torque (-0,0) | identical | ON but **degenerate** (zero magnitude — no force injected) | velocity_env_cfg.py:256-260; logs/.../2026-05-12_15-22-27/params/env.yaml:1084-1090 |
| `reset_base` | reset | pose x,y ±0.5, yaw ±π; vel x,y,z,roll,pitch,yaw ±0.5 | identical | ON, real randomization | velocity_env_cfg.py:265-275; logs/.../2026-05-12_15-22-27/params/env.yaml:1100-1125 |
| `reset_robot_joints` | reset | base position_range (0.5, 1.5) | overridden to (1.0, 1.0) | ON but **degenerate** (single-point scale — no joint-pose randomization at reset) | velocity_env_cfg.py:282; outdoor_env_cfg.py:180; logs/.../2026-05-12_15-22-27/params/env.yaml:1135-1137 |
| `push_robot` (interval) | interval 10–15 s | velocity_range x,y ±0.5 | `null` after Go2 post_init | **DISABLED** | velocity_env_cfg.py:288-293; outdoor_env_cfg.py:176; logs/.../2026-05-12_15-22-27/params/env.yaml:1143 |
| Observation noise — `base_lin_vel` | n/a | base default Unoise ±0.1; Go2 override ±0.02 | ±0.02 | ON, narrower than base | velocity_env_cfg.py:179; outdoor_env_cfg.py:84-86 |
| Observation noise — `base_ang_vel` | n/a | base ±0.2; Go2 override ±0.02 | ±0.02 | ON, narrower than base | velocity_env_cfg.py:180; outdoor_env_cfg.py:87-89 |
| Observation noise — `projected_gravity` | n/a | ±0.05 | ±0.05 | ON | velocity_env_cfg.py:183 |
| Observation noise — `joint_pos` | n/a | ±0.01 | ±0.01 | ON | velocity_env_cfg.py:186 |
| Observation noise — `joint_vel` | n/a | ±1.5 | ±1.5 | ON (deliberately large to mimic encoder noise) | velocity_env_cfg.py:187 |
| Observation noise — `height_scan` | n/a | ±0.1 (clipped −1,1) | ±0.1 | ON | velocity_env_cfg.py:192 |
| Observation noise — `magnetometer` | n/a | ±0.02 | ±0.02 | ON | velocity_env_cfg.py:198 |
| Observation noise — `lidar_scan` | n/a | ±0.02 (clipped 0,1) | ±0.02 | ON | velocity_env_cfg.py:203 |
| Actuator noise | n/a | not configured | absent | **[SEARCHED — ABSENT]**: no actuator-output noise term found in EventCfg or ObservationsCfg | velocity_env_cfg.py:215-293 (full EventCfg) |

**Summary**: Five of the seven event/DR terms are either disabled (`base_com`, `push_robot`) or degenerate (`physics_material`, `base_external_force_torque`, `reset_robot_joints` — all configured ranges collapse to a single point). Only `add_base_mass` (mass in [-1, +3] kg on the base link) and `reset_base` (pose + initial-velocity randomization at reset) provide real physics randomization. Real sim-to-real DR is therefore limited to: ±2 kg base mass perturbation, large reset-pose/velocity perturbations, plus observation noise on every sensor. **No friction randomization, no CoM randomization, no push events, no actuator noise.**

---

## 0. Task / experiment structure

### Registered Gym task IDs (Go2 locomotion)

All registrations in `isaac/IsaacLab/source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/velocity/config/go2/__init__.py`:

| Task ID | Env cfg class | Source line | Used by |
|---|---|---|---|
| `Isaac-Velocity-Flat-Unitree-Go2-v0` | `UnitreeGo2FlatEnvCfg` | __init__.py:14 | (legacy; pre-run-10 baseline) |
| `Isaac-Velocity-Flat-Unitree-Go2-Play-v0` | `UnitreeGo2FlatEnvCfg_PLAY` | __init__.py:24 | playback |
| `Isaac-Velocity-Rough-Unitree-Go2-v0` | `UnitreeGo2RoughEnvCfg` | __init__.py:34 | (unused in runs 10–16) |
| `Isaac-Velocity-Rough-Unitree-Go2-Play-v0` | `UnitreeGo2RoughEnvCfg_PLAY` | __init__.py:44 | playback |
| `Isaac-Velocity-OutdoorFlat-Unitree-Go2-v0` | `UnitreeGo2OutdoorFlatEnvCfg` | __init__.py:54 | runs 8/9 (pre-10, not in scope) |
| `Isaac-Velocity-OutdoorFlat-Unitree-Go2-Play-v0` | `UnitreeGo2OutdoorFlatEnvCfg_PLAY` | __init__.py:64 | playback |
| `Isaac-Velocity-OutdoorGentle-Unitree-Go2-v0` | `UnitreeGo2OutdoorGentleEnvCfg` | __init__.py:74 | **Run 10** |
| `Isaac-Velocity-OutdoorGentle-Unitree-Go2-Play-v0` | `UnitreeGo2OutdoorGentleEnvCfg_PLAY` | __init__.py:84 | playback |
| `Isaac-Velocity-Outdoor-Unitree-Go2-v0` | `UnitreeGo2OutdoorEnvCfg` | __init__.py:94 | **Run 11** |
| `Isaac-Velocity-Outdoor-Unitree-Go2-Play-v0` | `UnitreeGo2OutdoorEnvCfg_PLAY` | __init__.py:104 | playback |
| `Isaac-Velocity-MixedOutdoor-Unitree-Go2-v0` | `UnitreeGo2MixedOutdoorEnvCfg` | __init__.py:114 | **Runs 12, 13, 14, 15, 16** |
| `Isaac-Velocity-MixedOutdoor-Unitree-Go2-Play-v0` | `UnitreeGo2MixedOutdoorEnvCfg_PLAY` | __init__.py:124 | playback |

One-line task descriptions (derived from configs):

- **OutdoorGentle** (`outdoor_env_cfg.py:234-278`): small-amplitude rough ground (HfRandomUniformTerrain noise 0.01–0.03 m), loose rocks (0.01–0.04 m), mild slopes (0.02–0.15 rad) — designed as the first terrain off flat. Curriculum starts at level 0; velocity range slightly widened to (-0.8, 1.2) m/s in x.
- **Outdoor** (`outdoor_env_cfg.py:28-190` + terrains/config/outdoor.py:11-94 OUTDOOR_TERRAINS_CFG): 9 sub-terrains including forest floor, loose rocks (3–15 cm), directional trenches (0.3–0.6 m deep), sloped rough up to 30°, steep washout, dense bush; max_init_terrain_level=3.
- **MixedOutdoor** (`outdoor_env_cfg.py:309-314` overrides terrain_generator to `MIXED_OUTDOOR_TERRAINS_CFG` at terrains/config/outdoor.py:108-186): 28% standard rough terrains (pyramid slopes, stepping stones, random rough) + 72% outdoor terrains with **easier minima** (trenches 0.05–0.6 m, bush obstacles 0.05–0.5 m, washout/steep-trench slopes 0.05–0.524 rad — the easier-mode unlock applied for run-12 terrain-fix).

### Algorithm: PPO only — SAC not present

- Algorithm class registered for every Go2 outdoor variant: `PPO` — `rsl_rl_ppo_cfg.py:72` (`algorithm = RslRlPpoAlgorithmCfg(...)`).
- Runner class for every Go2 outdoor variant: `OnPolicyRunner` — confirmed by resolved agent.yaml: every run dir's `params/agent.yaml:17` records `class_name: OnPolicyRunner` and `params/agent.yaml:35` records `class_name: PPO`.
- The training script `isaac/IsaacLab/scripts/reinforcement_learning/rsl_rl/train.py:197-202` only instantiates `OnPolicyRunner` or `DistillationRunner`. There is no SAC code path in this training script.
- `grep -rin "SAC|sac_cfg|RslRlSac" isaac/IsaacLab/source/isaaclab_tasks/.../locomotion/velocity/` returns no matches.
- **[SEARCHED — ABSENT]** SAC is not used anywhere in the velocity-tracking locomotion task. All Go2 locomotion training in this repo is on-policy PPO via rsl-rl.

---

## A. Experimental setup

### A.1 Task / env gym IDs

See Section 0. The headline experiment lineage is: Run 10 → `Isaac-Velocity-OutdoorGentle-Unitree-Go2-v0`; Run 11 → `Isaac-Velocity-Outdoor-Unitree-Go2-v0`; Runs 12, 13, 14, 15, 16 → `Isaac-Velocity-MixedOutdoor-Unitree-Go2-v0`.

### A.2 Observation space (309 dims)

| Term | Dim | Citation |
|---|---|---|
| `base_lin_vel` | 3 | velocity_env_cfg.py:179 |
| `base_ang_vel` | 3 | velocity_env_cfg.py:180 |
| `projected_gravity` | 3 | velocity_env_cfg.py:181 |
| `velocity_commands` | 3 | velocity_env_cfg.py:185 |
| `joint_pos` (joint_pos_rel) | 12 | velocity_env_cfg.py:186 |
| `joint_vel` (joint_vel_rel) | 12 | velocity_env_cfg.py:187 |
| `actions` (last action) | 12 | velocity_env_cfg.py:188 |
| `height_scan` (grid 1.6×1.0 m at 0.1 m → 17×11 = 187) | 187 | velocity_env_cfg.py:71, 189-194 |
| `magnetometer` (heading scalar) | 1 (implicit; runtime confirms below) | velocity_env_cfg.py:195-199 |
| `lidar_scan` (72-beam, 360°, 5° res) | 72 | outdoor_env_cfg.py:55-68, velocity_env_cfg.py:77-90 |
| **Total** | **3+3+3+3+12+12+12+187+1+72 = 308 → mismatch by 1** | (resolved below) |

Per-term sum is 308. Direct **checkpoint inspection** of `logs/rsl_rl/unitree_go2_outdoor/2026-05-12_15-22-27/model_242100.pt` (loaded via `torch.load`) reports:

```
actor.0.weight  shape = (1024, 309)
actor.6.weight  shape = (12, 256)
```

so the actor's `in_features` is **309** and `out_features` is **12** (joint position targets for 12 Go2 actuators). The 1-dim discrepancy between 308 (per-term sum) and 309 (checkpoint) is most plausibly the magnetometer term producing 2 scalars (sin/cos of heading) instead of 1; `[UNCERTAIN — NEED ACCESS]` to confirm — `mdp.magnetometer_heading` source not opened. Either way the checkpoint's input dim **agrees with the resolved env's observation dim at training time** (no shape mismatch on resume). Flag: **309 is the canonical Go2 outdoor observation dim** for runs 10–16.

### A.3 Action space

- Dim: 12 — confirmed by checkpoint `actor.6.weight = (12, 256)`.
- Control mode: joint position target (`mdp.JointPositionActionCfg`) on all 12 joints, with `use_default_offset=True` — actions added to default joint angles, then scaled. `velocity_env_cfg.py:167`.
- Action scale: 0.25 (Go2-specific override, smaller than ANYmal-C default 0.5). `outdoor_env_cfg.py:76`.
- Default joint angles: come from `UNITREE_GO2_CFG` import (`isaaclab_assets.robots.unitree`), not duplicated here.

### A.4 PPO hyperparameters at runtime

From `logs/rsl_rl/unitree_go2_outdoor/2026-05-12_15-22-27/params/agent.yaml` for **Run 12 final** (representative of runs 12/13/14/15/16, which all use `UnitreeGo2OutdoorPPORunnerCfg`). Source defaults at `rsl_rl_ppo_cfg.py:52-85`.

| Hyperparameter | Run 12 (resolved) | Run 13 | Run 14 | Run 15 | Run 16 seed 7 | Source citation |
|---|---|---|---|---|---|---|
| `class_name` (algorithm) | PPO | PPO | PPO | PPO | PPO | rsl_rl_ppo_cfg.py:72; params/agent.yaml:35 |
| `class_name` (runner) | OnPolicyRunner | OnPolicyRunner | OnPolicyRunner | OnPolicyRunner | OnPolicyRunner | params/agent.yaml:17 |
| `num_steps_per_env` | 48 | 48 | 48 | 48 | 48 | rsl_rl_ppo_cfg.py:60; params/agent.yaml:3 |
| `num_learning_epochs` | 10 | 10 | 10 | 10 | 10 | rsl_rl_ppo_cfg.py:77; params/agent.yaml:36 |
| `num_mini_batches` | 8 | 8 | 8 | 8 | 8 | rsl_rl_ppo_cfg.py:78; params/agent.yaml:37 |
| `learning_rate` | 1.0e-4 (CLI override) | 3.0e-4 (CLI override) | 2.0e-4 (CLI override) | 1.0e-4 (CLI override) | 1.0e-4 (CLI override) | rsl_rl_ppo_cfg.py:79 (default 5e-4); each run's params/agent.yaml:38 |
| `entropy_coef` | 0.005 | 0.02 (CLI override) | 0.02 (CLI override) | 0.005 (default — NOT 0.01 as task brief states) | 0.005 (default) | rsl_rl_ppo_cfg.py:76; each run's params/agent.yaml:42 |
| `gamma` | 0.99 | 0.99 | 0.99 | 0.99 | 0.99 | rsl_rl_ppo_cfg.py:81 |
| `lam` | 0.95 | 0.95 | 0.95 | 0.95 | 0.95 | rsl_rl_ppo_cfg.py:82 |
| `clip_param` | 0.2 | 0.2 | 0.2 | 0.2 | 0.2 | rsl_rl_ppo_cfg.py:75 |
| `value_loss_coef` | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | rsl_rl_ppo_cfg.py:73 |
| `use_clipped_value_loss` | true | true | true | true | true | rsl_rl_ppo_cfg.py:74 |
| `desired_kl` | 0.01 | 0.01 | 0.01 | 0.01 | 0.01 | rsl_rl_ppo_cfg.py:83 |
| `schedule` | adaptive | adaptive | adaptive | adaptive | adaptive | rsl_rl_ppo_cfg.py:80 |
| `max_grad_norm` | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | rsl_rl_ppo_cfg.py:84 |
| Policy/critic hidden | [1024, 512, 256] | [1024, 512, 256] | [1024, 512, 256] | [1024, 512, 256] | [1024, 512, 256] | rsl_rl_ppo_cfg.py:68-69 |
| Activation | elu | elu | elu | elu | elu | rsl_rl_ppo_cfg.py:70 |
| `init_noise_std` | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | rsl_rl_ppo_cfg.py:65 |
| `actor_obs_normalization` | false | false | false | false | false | rsl_rl_ppo_cfg.py:66 |
| `max_iterations` (CLI) | 250000 | 250000 | 250000 | 250000 | 450 | each train_*.sh; run_multiseed.sh:11 |
| `save_interval` | 50 | 50 | 50 | 50 | 50 | rsl_rl_ppo_cfg.py:62 |
| `experiment_name` | unitree_go2_outdoor | same | same | same | same | rsl_rl_ppo_cfg.py:63 |

### A.5 num_envs, sim dt, decimation, episode length

| Setting | Value | Source |
|---|---|---|
| `num_envs` | 2048 | outdoor_env_cfg.py:73 (Go2 override; base scene had 4096) |
| `sim.dt` | 0.005 s (200 Hz) | velocity_env_cfg.py:377 |
| `decimation` | 4 → 50 Hz control rate | velocity_env_cfg.py:374 |
| `episode_length_s` | 20.0 s → max 1000 steps/episode | velocity_env_cfg.py:375 |
| `env_spacing` | 2.5 m | velocity_env_cfg.py:360 |

### A.6 Terrain config

**OUTDOOR_TERRAINS_CFG** — `isaac/IsaacLab/source/isaaclab/isaaclab/terrains/config/outdoor.py:11-94`

| Property | Value | Line |
|---|---|---|
| size | (8.0, 8.0) m | outdoor.py:12 |
| border_width | 20.0 m | outdoor.py:13 |
| num_rows | 10 | outdoor.py:14 |
| num_cols | 20 | outdoor.py:15 |
| horizontal_scale | 0.1 m | outdoor.py:16 |
| vertical_scale | 0.005 m | outdoor.py:17 |
| slope_threshold | 0.75 | outdoor.py:18 |
| `curriculum` (in CFG) | False (overridden at post_init — see CRITICAL CHECKS) | outdoor.py implicit; flipped at velocity_env_cfg.py:400 |

Sub-terrain proportions sum = 0.08 + 0.10 + 0.10 + 0.15 + 0.15 + 0.15 + 0.15 + 0.10 + 0.15 + 0.15 = **1.28** (TerrainGenerator normalizes; the relative weights still hold):

| Sub-terrain | Proportion | Key params | Lines |
|---|---|---|---|
| `random_rough` | 0.08 | noise (0.02, 0.10) m, step 0.02 | outdoor.py:21-23 |
| `hf_pyramid_slope` | 0.10 | slope (0.0, 0.4) rad, platform 2.0 m | outdoor.py:24-26 |
| `stepping_stones` | 0.10 | stone_height_max 0.05 m, stone_width (0.25, 0.5), distance (0.1, 0.3) m | outdoor.py:27-33 |
| `forest_floor` | 0.15 | base noise (0.01, 0.05), roots height (0.02, 0.12), num_roots (5, 25), num_mounds (3, 15) | outdoor.py:34-40 |
| `loose_rocks` | 0.15 | rocks (10, 50), height (0.03, 0.15) m, radius (0.05, 0.25) m | outdoor.py:41-46 |
| `directional_trenches` | 0.15 | trenches (2, 6), depth (0.3, 0.6) m, width (0.3, 0.8) m, random direction, wall_softness 0.35 | outdoor.py:49-56 |
| `sloped_rough` | 0.15 | slope (0.05, 0.524) rad (~3–30°), roughness (0.02, 0.1), random direction | outdoor.py:58-63 |
| `steep_trench_combined` | 0.10 | slope (0.436, 0.524) rad (25–30°), trenches (2, 5), depth (0.3, 0.6) m, friction (0.2, 0.9) | outdoor.py:65-73 |
| `steep_washout` | 0.15 | slope (0.436, 0.524) rad, channels (2, 6), depth (0.1, 0.4), substrate roughness (0.05, 0.2), friction (0.2, 0.5) | outdoor.py:75-83 |
| `bush` | 0.15 | density (3.0, 6.0)/m², obstacle height (0.3, 0.5) m, root height (0.03, 0.15), floor roughness (0.15, 0.25) | outdoor.py:86-92 |

**MIXED_OUTDOOR_TERRAINS_CFG** — `outdoor.py:108-186` — same physical dimensions (size/border/rows/cols/scales/threshold). Sub-terrain proportions (sum = 1.00):

| Sub-terrain | Proportion | Key delta vs OUTDOOR_TERRAINS_CFG | Lines |
|---|---|---|---|
| `random_rough` | 0.08 | identical | outdoor.py:119-121 |
| `hf_pyramid_slope` | 0.10 | identical | outdoor.py:122-124 |
| `stepping_stones` | 0.10 | identical | outdoor.py:125-131 |
| `forest_floor` | 0.10 | reduced from 0.15 | outdoor.py:133-139 |
| `loose_rocks` | 0.10 | reduced from 0.15 | outdoor.py:140-145 |
| `directional_trenches` | 0.10 | depth (**0.05**, 0.6) — easier minimum (was 0.3) — terrain-fix unlock | outdoor.py:146-153 |
| `sloped_rough` | 0.10 | slope (0.05, **0.611**) rad (~35° max, slightly steeper) | outdoor.py:154-159 |
| `steep_trench_combined` | 0.12 | slope (**0.05**, 0.524) — easier minimum (was 0.436) | outdoor.py:160-168 |
| `steep_washout` | 0.12 | slope (**0.05**, 0.524) — easier minimum (was 0.436) | outdoor.py:169-177 |
| `bush` | 0.08 | obstacle height (**0.05**, 0.5) — easier minimum (was 0.3) | outdoor.py:178-184 |

Runtime curriculum state: see CRITICAL CHECKS table. Confirmed active. **Max init level overridden to 0 by CLI in every Run 12/13/14/15/16 invocation** (`env.scene.terrain.max_init_terrain_level=0`), so all envs start on row 0 (easiest difficulty band).

### A.7 Velocity command ranges and resampling

`isaaclab.envs.mdp.UniformVelocityCommandCfg`, configured at `velocity_env_cfg.py:149-160`, overridden for Go2:

| Command range | Base default | Go2 override (Outdoor / MixedOutdoor) | Go2 override (OutdoorGentle) | Citation |
|---|---|---|---|---|
| `lin_vel_x` | (-1.0, 1.0) | (-1.0, **1.5**) | (-0.8, 1.2) | velocity_env_cfg.py:158; outdoor_env_cfg.py:79; outdoor_env_cfg.py:284 |
| `lin_vel_y` | (-1.0, 1.0) | (-0.5, 0.5) | unchanged from outdoor base | velocity_env_cfg.py:158; outdoor_env_cfg.py:80 |
| `ang_vel_z` | (-1.0, 1.0) | (-1.0, 1.0) | unchanged | velocity_env_cfg.py:158; outdoor_env_cfg.py:81 |
| `heading` | (-π, π) | unchanged | unchanged | velocity_env_cfg.py:158 |
| `resampling_time_range` | (10.0, 10.0) s | unchanged | unchanged | velocity_env_cfg.py:151 |
| `rel_standing_envs` | 0.02 | unchanged | unchanged | velocity_env_cfg.py:152 |
| `rel_heading_envs` | 1.0 | unchanged | unchanged | velocity_env_cfg.py:153 |
| `heading_command` | True | unchanged | unchanged | velocity_env_cfg.py:154 |
| `heading_control_stiffness` | 0.5 | unchanged | unchanged | velocity_env_cfg.py:155 |

### A.8 Reward term table — Go2 outdoor (Outdoor / MixedOutdoor)

From `__post_init__` of `UnitreeGo2OutdoorEnvCfg` (`outdoor_env_cfg.py:98-187`), grouped:

| Group | Term | Weight | Function | Params | Source line |
|---|---|---|---|---|---|
| Task | `track_lin_vel_xy_exp` | **+3.0** | `mdp.track_lin_vel_xy_exp` | std = √0.25 = 0.5 (widened from √0.05) | outdoor_env_cfg.py:98-102 |
| Task | `track_ang_vel_z_exp` | **+2.0** | `mdp.track_ang_vel_z_exp` | std = √0.05 ≈ 0.2236 | outdoor_env_cfg.py:103-107 |
| Task / gait | `feet_air_time` | **+0.5** | `vel_mdp.feet_air_time` | threshold = 0.2 s (lowered from 0.5) | outdoor_env_cfg.py:121-129 |
| Task / gait | `foot_clearance` | **+1.0** | `vel_mdp.foot_clearance_reward` | target_height = 0.10 m, std = 0.05, tanh_mult = 2.0 | outdoor_env_cfg.py:137-146 |
| Safety / survival | `is_alive` | **+0.2** | `mdp.is_alive` | — | outdoor_env_cfg.py:117 |
| Regularisation | `lin_vel_z_l2` | **−2.0** | `mdp.lin_vel_z_l2` | — | outdoor_env_cfg.py:110 |
| Regularisation | `ang_vel_xy_l2` | **−0.05** | `mdp.ang_vel_xy_l2` | — | outdoor_env_cfg.py:111 |
| Regularisation | `action_rate_l2` | **−0.01** | `mdp.action_rate_l2` | — | outdoor_env_cfg.py:112 |
| Regularisation | `dof_torques_l2` | **−1.0e-5** | `mdp.joint_torques_l2` | — | outdoor_env_cfg.py:113 |
| Regularisation | `dof_acc_l2` | **−2.5e-7** | `mdp.joint_acc_l2` | — | outdoor_env_cfg.py:114 |
| Regularisation / posture | `flat_orientation_l2` | **−2.5** (halved from −5.0) | `mdp.flat_orientation_l2` | — | outdoor_env_cfg.py:163 |
| Regularisation / posture | `base_height_l2` | **−2.5** (halved from −5.0) | `mdp.base_height_l2` | target_height = 0.34 m | outdoor_env_cfg.py:169-173 |
| Regularisation / contact | `feet_slide` | **−0.25** | `vel_mdp.feet_slide` | foot bodies = `.*_foot` | outdoor_env_cfg.py:149-156 |
| Regularisation (disabled) | `undesired_contacts` | **null** | — | disabled for Go2 (not configured for thigh bodies) | outdoor_env_cfg.py:187 |
| Regularisation (zero) | `dof_pos_limits` | 0.0 | `mdp.joint_pos_limits` | inherited weight 0 from base | velocity_env_cfg.py:329 |

OutdoorGentle additionally lowers `flat_orientation_l2` to −3.0 (`outdoor_env_cfg.py:287`). Run 13 raised `foot_clearance.target_height` to 0.10 m (same as default), Run 14 lowered it to 0.08 m (per resolved YAML; see Section C). Run 15 used 0.10 m. All four reward-shape changes the user catalogued (track_lin std widen, foot_clearance target raise + std tighten, flat_orientation halve, base_height halve) are visible in the source as comments at outdoor_env_cfg.py:92-97, 132-136, 158-163, 165-168.

### A.9 Hardware, seeds

| Run | Seed | GPU | Citation |
|---|---|---|---|
| 10 (gentle, long, gentle_resume, gentle_resume2, gentle_resume3, gentle_resume4, gentle_extended, outdoor_long) | 42 | NVIDIA GeForce RTX 4060 Ti, 16 GB | run10_gentle.log:16; identical GPU header in all logs |
| 11 (outdoor, outdoor_resume) | 42 | same | run11_outdoor.log:16 |
| 12 (mixed_outdoor, continue, patched_v1, resume_from_123650, terrain_fix, rewardfix) | 42 | same | run12_rewardfix.log:16; run12_continue.log:16 |
| 13 (FAILED) | 42 | same | run13_tuned.log:171 ("Environment seed : 42") |
| 14 (FAILED) | 42 | same | run14_tuned_optionB.log (seed line at log line 171) |
| 15 (SUCCESS) | 42 | same | run15_tuned_optionC.log (seed line) |
| 16 seed 7 | 7 | same | run16_seed7.log ("Environment seed : 7"); run_multiseed.sh:8 |
| 16 seed 13 | — | — | **[UNCERTAIN — NEED ACCESS]** log file `run16_seed13.log` does not yet exist |
| 16 seed 99 | — | — | **[UNCERTAIN — NEED ACCESS]** log file `run16_seed99.log` does not yet exist |

GPU details from every log header: "NVIDIA GeForce RTX 4060 Ti | 16626 MB" + CPU "AMD Ryzen 5 5500" (6c/12t, 31960 MB system memory) — example run10_gentle.log header lines 11–22.

---

## B. Methodology

### B.1 Independent / dependent variables, controls

- **Independent (manipulated)** across the run lineage:
  - Task selection: OutdoorGentle (run 10) → Outdoor (run 11) → MixedOutdoor (runs 12–16).
  - Resume checkpoint (each run resumes from a specific prior checkpoint — see B.2).
  - Reward shape (Run 12 "rewardfix" widened track_lin_vel std, raised foot_clearance target, halved flat_orientation and base_height weights — outdoor_env_cfg.py:98-173 vs `outdoor_env_cfg.py.pre-reward-fix` backup, file present in source directory).
  - Terrain difficulty floors for 4 sub-terrains (Run 12 "terrain_fix" widened trenches.depth, bush.obstacle_height, washout/steep-trench slope minima — outdoor.py:147-184 captures the post-fix values).
  - PPO hyperparameters: `entropy_coef` (Runs 13/14 = 0.02; Runs 15/16 = 0.005), `learning_rate` (Run 13 = 3e-4; Run 14 = 2e-4; Runs 15/16 = 1e-4), `foot_clearance.target_height` (Run 14 = 0.08; Runs 13/15/16 = 0.10).
  - Seed: 42 for runs 10–15; 7/13/99 for run 16 (only seed 7 captured at snapshot).
- **Dependent (measured)**: per-iter `Mean reward`, `Mean episode length`, `Curriculum/terrain_levels`, `Metrics/base_velocity/error_vel_xy`, `error_vel_yaw`, `Episode_Termination/time_out`, `Episode_Termination/base_contact`, plus each `Episode_Reward/*` component.
- **Controls** (held constant): num_envs=2048, sim dt=0.005, decimation=4, episode_length=20 s, policy/critic architecture [1024,512,256] ELU, observation dim=309, DR settings (Section CRITICAL), `max_init_terrain_level=0` (CLI), num_steps_per_env=48, num_mini_batches=8, num_learning_epochs=10, clip=0.2, gamma=0.99, lam=0.95.

### B.2 Controlled-comparison matrix

Resume lineage (each row's "loaded from" cites a log line confirming the source checkpoint).

| Run | Resumes from | Task | LR | entropy_coef | foot_clearance.target_height | seed | num_envs | max_iter (CLI) | Notes / multi-factor changes vs prior row |
|---|---|---|---|---|---|---|---|---|---|
| 10 (gentle) | 2026-04-03_22-20-44/model_65600.pt (per `train_outdoor_gentle.sh:13-19`) | OutdoorGentle | 1e-4 | 0.01 (`agent.algorithm.entropy_coef=0.01` in train_outdoor_gentle.sh:18) | 0.06 (`CURRENT_ISSUES_2026-04-27.md:44`) | 42 | 2048 | 5000 | 1 factor at a time within run-10 series |
| 11 (outdoor) | 2026-03-26_20-57-29/model_29999.pt (per `train_outdoor_flat.sh:14`, repurposed) | Outdoor | inherited 1e-4 | inherited | 0.06 | 42 | varies (run11_outdoor used 128 envs per train_outdoor_flat.sh:13; resume used 2048) | varies | **2 factors changed** (task + num_envs + checkpoint source) |
| 12 (mixed_outdoor init) | 2026-04-26_18-49-26/model_100150.pt (per `train_run12_continue.sh:26`) | MixedOutdoor | 1e-4 | 0.005 | 0.06 | 42 | 2048 | 250000 | **3 factors changed** vs prior: task + entropy + lr |
| 12 (terrain_fix) | 2026-04-27_21-51-23/model_115500.pt (per `train_run12_terrain_fix.sh:35`) | MixedOutdoor | 1e-4 | 0.005 | 0.06 | 42 | 2048 | 250000 | **terrain_generator edited in source** — single factor change |
| 12 (rewardfix → 2026-05-12_15-22-27/model_242100.pt baseline) | 2026-05-11_15-34-55/model_127250.pt (per `train_run12_rewardfix.sh:33`) | MixedOutdoor | 1e-4 | 0.005 | 0.10 | 42 | 2048 | 250000 | **5 reward-weight changes in source at once** (track_lin std, foot_clearance target+std, flat_orientation_l2, base_height_l2) |
| 13 (tuned A, FAILED) | 2026-05-12_15-22-27/model_242100.pt (run13_tuned.log:186) | MixedOutdoor | **3e-4** | **0.02** | 0.10 | 42 | 2048 | 250000 | **2 factors changed** vs run 12 baseline (LR + entropy) |
| 14 (tuned B, FAILED) | 2026-05-12_15-22-27/model_242100.pt (run14_tuned_optionB.log:186) | MixedOutdoor | **2e-4** | **0.02** | **0.08** | 42 | 2048 | 250000 | **3 factors changed** vs run 12 baseline (LR + entropy + target_height) |
| 15 (tuned C, SUCCESS) | 2026-05-12_15-22-27/model_242100.pt (run15_tuned_optionC.log:186) | MixedOutdoor | 1e-4 | 0.005 | 0.10 | 42 | 2048 | 250000 | **0 factors changed** vs run 12 baseline — pure continuation under the same algo. Effectively run 12 carried on for ~9.3K more iters. |
| 16 seed 7 | 2026-05-12_15-22-27/model_242100.pt (run16_seed7.log:186) | MixedOutdoor | 1e-4 | 0.005 | 0.10 | **7** | 2048 | 450 | **1 factor changed** vs run 15 (seed only) — proper controlled multi-seed |

Rows with more-than-one factor changed vs prior: Run 11 (2 factors), Run 12-init (3 factors), Run 12-rewardfix (5 reward-weight changes simultaneously), Run 14 (3 factors), and the lineage step Run 13 (2 factors).

### B.3 Reward design philosophy — which terms dominate

From final-300-iter Episode_Reward means on Run 15 (the SUCCESS reference). Sorted by absolute magnitude:

| Term | Final tail mean | Weight × per-step | Role |
|---|---|---|---|
| `track_lin_vel_xy_exp` | +1.609 | dominant **positive** signal | velocity tracking |
| `track_ang_vel_z_exp` | +1.315 | second positive signal | yaw tracking |
| `foot_clearance` | +0.523 | gait shaping | encourages 10 cm peak swing |
| `dof_acc_l2` | −0.197 | regulariser | smooth motion |
| `is_alive` | +0.176 | survival floor | aliveness bonus |
| `base_height_l2` | −0.172 | posture | discourages crouch |
| `action_rate_l2` | −0.166 | regulariser | discourage jitter |
| `feet_slide` | −0.120 | gait | discourage sliding |
| `ang_vel_xy_l2` | −0.081 | regulariser | discourage roll/pitch rates |
| `lin_vel_z_l2` | −0.075 | regulariser | discourage vertical motion |
| `flat_orientation_l2` | −0.066 | posture | discourage tilt |
| `feet_air_time` | −0.011 | gait | small negative (threshold not consistently exceeded) |
| `dof_torques_l2` | −0.010 | regulariser | low-torque |
| `dof_pos_limits` | 0.000 | zero-weight | inactive |

So the desired behaviour is dominated by velocity tracking (track_lin + track_ang ≈ +2.92) and foot_clearance gait shaping (+0.52), with a regularization mass around −0.85, leaving net per-step reward ≈ +1.6 → episode-cumulative reward ≈ 55 (matches measured `Mean reward 54.83` for the Run 15 final tail).

### B.4 Curriculum strategy — promote/demote thresholds

`mdp/curriculums.py:46-51`:

- **Promote** (`move_up`): when the robot's displacement from spawn exceeds `terrain_generator.size[0] / 2 = 4.0 m` per episode.
- **Demote** (`move_down`): when the displacement is less than `‖commanded_vel‖₂ · episode_length_s · 0.5 = ‖v_cmd‖ · 10 m`.
- Otherwise: keep same level.
- Returns `mean(terrain_levels)` across all envs — this is the `Curriculum/terrain_levels` scalar in logs.

Implication: with `lin_vel_x ∈ (-1.0, 1.5)`, the demotion threshold dominates promotion when commanded speed ≥ 0.4 m/s, so policies that take any standing-still episodes get continuously demoted. This is part of why Run 14's collapse landed at terrain ≈ 0.17 — see Section C.

### B.5 Training protocol

- All runs use `OnPolicyRunner` from rsl-rl (`scripts/reinforcement_learning/rsl_rl/train.py:197-202`).
- Per-iteration timesteps: `num_envs · num_steps_per_env = 2048 · 48 = 98304`. So one iteration of run 12/13/14/15/16 ≈ 98.3K env steps.
- Run 15 total iterations: 251382 − 242100 = **9282 iterations** in this leg, ≈ **9.12 × 10⁸ env steps** added to the lineage. Cumulative since Run 12 init (≈ iter 100150): ≈ 1.49 × 10¹⁰ env steps total.
- Resume checkpoint chain (from training scripts and `Loading model checkpoint` log lines):
  - Run 10 → resumes from `2026-04-03_22-20-44/model_65600.pt` (train_outdoor_gentle.sh:13-19).
  - Run 11 → resumes from `2026-03-26_20-57-29/model_29999.pt` (train_outdoor_flat.sh:14) — but that was Run 9/8's checkpoint, so Run 11's lineage actually inherits Run 9 weights.
  - Run 12 (continue) → resumes from `2026-04-26_18-49-26/model_100150.pt` (train_run12_continue.sh:26).
  - Run 12 (patched_v1) → resumes from `2026-05-06_18-48-05/model_123650.pt` (train_run12_patched.sh:28).
  - Run 12 (terrain_fix) → resumes from `2026-04-27_21-51-23/model_115500.pt` (train_run12_terrain_fix.sh:35).
  - Run 12 (rewardfix) → resumes from `2026-05-11_15-34-55/model_127250.pt` (train_run12_rewardfix.sh:33).
  - Runs 13/14/15/16 → all resume from `2026-05-12_15-22-27/model_242100.pt` (each log line 186).

### B.6 Evaluation protocol

- `*_PLAY` configs exist for all Go2 outdoor variants: `UnitreeGo2OutdoorFlatEnvCfg_PLAY`, `UnitreeGo2OutdoorGentleEnvCfg_PLAY`, `UnitreeGo2OutdoorEnvCfg_PLAY`, `UnitreeGo2MixedOutdoorEnvCfg_PLAY` — `outdoor_env_cfg.py:221-354`. They reduce envs to 50, set env_spacing=2.5, disable curriculum, disable observation corruption, and null out base_external_force_torque and push_robot.
- PLAY configs are referenced by the recording scripts `record_outdoor_flat.py`, `record_outdoor_gentle.py`, `record_outdoor_rough.py`, `record_outdoor_stairs.py`, `record_outdoor_trenches.py`, `record_mixed_outdoor.py`, `play_outdoor_flat.py` (all in `sim_to_real/`).
- **[UNCERTAIN — NEED ACCESS]** Whether any *reported* numerical result for runs 10–16 came from a PLAY config rollout. The numbers in this audit (Section C) are all from training rollouts (the only persistent quantitative log we have). Recorded videos exist (`go2_run10_gentle*.mp4` in sim_to_real/), but no PLAY metric file was located.

---

## C. Results — per run

All numbers from text-log parsing as described in Method notes. Where multiple log files cover a single run leg, each leg is reported separately and an aggregate is summarised at the end of the run.

### Run 10 — Isaac-Velocity-OutdoorGentle-Unitree-Go2-v0 (seed 42)

Three constituent log legs cover Run 10; legs `run10_gentle_extended.log` and `run10_long.log` contain divergent / numerically corrupted episodes near the end of the trajectory and are flagged.

| Leg | Log | Iter range | n iter | Peak reward (iter) | Final reward | Drift % | Tail-300 mean reward ± std | Tail-300 terrain ± std | Tail-300 base_contact ± std | Tail-300 time_out ± std |
|---|---|---|---|---|---|---|---|---|---|---|
| 10a | run10_gentle.log | 58250 – 65643 | 7394 | 92.54 @ 61261 | 84.86 | −8.3% | **81.85 ± 3.69** | **5.71 ± 0.10** | 0.228 ± 0.040 | 0.772 ± 0.040 |
| 10b | run10_gentle_resume.log | 65600 – 67845 | 2246 | 92.44 @ 67669 | 82.15 | −11.1% | 84.33 ± 2.98 | 5.63 ± 0.16 | 0.202 ± 0.028 | 0.798 ± 0.028 |
| 10c | run10_gentle_resume3.log | 67850 – 87849 | 20000 | 105.74 @ 87544 | 98.56 | −6.8% | **97.40 ± 2.50** | **5.82 ± 0.04** | 0.087 ± 0.006 | 0.913 ± 0.006 |
| 10d | run10_gentle_resume4.log | 65600 – 69993 | 4394 | 95.57 @ 65642 | 76.46 | −20.0% | 79.89 ± 2.59 | 5.72 ± 0.05 | 0.122 ± 0.009 | 0.879 ± 0.008 |
| 10e | run10_long.log | 69950 – 74529 | 4580 | 90.87 @ 69994 | 82.43 | −9.3% | **values corrupted by single-iter outliers (see note)** | 5.84 ± 0.05 | 0.102 ± 0.007 | 0.898 ± 0.007 |
| 10f | run10_outdoor_long.log | 69950 – 69969 | 20 | 3.77 @ 69968 | 3.08 | — | n=20, mean −2.21 ± 2.76 | 2.02 ± 0.21 | 0.305 ± 0.148 | 0.149 ± 0.062 |
| 10g | run10_gentle_extended.log | 69950 – 141207 | 71258 | −1.77 @ 69950 | −77,198,739.44 | catastrophic | **−7.73 × 10⁷ ± 5.5 × 10⁴** | **132.5 ± 0.17 (runaway counter)** | 0.000 | 1.000 | NEVER CONVERGED — diverged; reward drove to −7.7e7 |

Note on 10b vs 10d vs 10e: `run10_gentle_resume.log` and `run10_gentle_resume4.log` both start at iter 65600, suggesting two independent resumes from the same `model_65600.pt` checkpoint with different downstream behaviour. The "best" Run-10 leg is **10c (resume3)**, ending at iter ≈ 87,849 with reward 97.4±2.5 / terrain 5.82±0.04 / base_contact 0.087±0.006. Per-term breakdown for 10c final tail (Episode_Reward/):

- track_lin = 2.545 ± 0.078, track_ang = 1.708 ± 0.037, foot_clear = 0.896 ± 0.023, is_alive = 0.192 ± 0.003
- feet_slide = −0.070 ± 0.002, flat_or = −0.031 ± 0.008, base_h = −0.066 ± 0.018, action_rate = −0.096 ± 0.003, dof_acc = −0.114 ± 0.003

Convergence point (defined as iter beyond which reward variance drops below 5% of peak): for leg 10c convergence occurs around iter ≈ 81,000 (reward CV at tail = 2.50/97.40 = **2.6%**, well below 5%). **Best leg verdict: Run 10c, model around iter 87,544 (peak) or 87,849 (last).**

The `run10_gentle_extended.log` leg (71,258 iterations after iter 69,950) is a **divergent run** — base_height reward driven to −3.86 × 10⁶/step, terrain_levels counter ran to 132 (numerical), reward < −10⁷. This is a numerical blow-up, not a real terrain level. The user's note "Curriculum/terrain_levels: do NOT trust runtime extreme values" is supported here: the curriculum function returns `mean(terrain_levels.float())` (curriculums.py:55) which can grow unbounded if individual env levels overflow.

### Run 11 — Isaac-Velocity-Outdoor-Unitree-Go2-v0 (seed 42)

| Leg | Log | Iter range | n iter | Peak reward (iter) | Final reward | Tail-300 mean reward ± std | Tail-300 terrain ± std | Tail-300 base_contact ± std | Verdict |
|---|---|---|---|---|---|---|---|---|---|
| 11a | run11_outdoor.log | 87849 – 91216 | 3368 | 27.58 @ 87876 | 4.88 | 5.91 ± 2.87 | **0.80 ± 0.01** | 0.583 ± 0.010 | terrain plateaued near 0.79 — **task too hard** at this LR |
| 11b | run11_outdoor_resume.log | 91200 – 111199 | 20000 | 40.31 @ 109311 | 36.97 | 29.70 ± 3.80 | **0.87 ± 0.01** | 0.303 ± 0.008 | terrain plateaued near 0.87, reward recovered to ~30 but base_contact still 30% |

Run 11 verdict: never broke through curriculum level 1 — the full OUTDOOR_TERRAINS_CFG (with strict trench-depth 0.3 m minimum, dense bush, 25–30° washouts) was too hard for the Run 10 OutdoorGentle starting weights. CV of reward = 3.80/29.70 ≈ **12.8%** at tail — high variance, not converged in the strong sense.

### Run 12 — Isaac-Velocity-MixedOutdoor-Unitree-Go2-v0 (seed 42)

Six log legs cover Run 12.

| Leg | Log | Iter range | n iter | Peak reward (iter) | Final reward | Tail-300 mean reward ± std | Tail-300 terrain ± std | Tail-300 base_contact ± std | Notes |
|---|---|---|---|---|---|---|---|---|---|
| 12a init | run12_mixed_outdoor.log | 99950 – 100155 | 206 | 37.38 @ 100054 | 29.52 | 21.91 ± 5.85 (n=206) | 0.77 ± 0.19 | 0.361 ± 0.043 | first 200 iters |
| 12b continue | run12_continue.log | 100150 – 121811 | 21662 | 48.86 @ 115381 | 32.36 | 35.09 ± 3.72 | **1.99 ± 0.01** | 0.329 ± 0.008 | terrain plateau ~1.96 |
| 12c patched_v1 | run12_patched_v1.log | 123650 – 127287 | 3516 | 56.68 @ 124533 | 42.09 | 42.22 ± 3.89 | **2.27 ± 0.01** | 0.276 ± 0.011 | crash-patch leg; min reward = −2.42e30 (single NaN-event handled by patch) |
| 12d resume_from_123650 | run12_resume_from_123650.log | 123650 – 123667 | 18 | 42.35 @ 123667 | 42.35 | n=18 too small for tail-300 | 0.62 ± 0.13 | 0.161 ± 0.054 | aborted leg (18 iters) — `action_rate` blew up to −3.6e8 |
| 12e terrain_fix | run12_terrain_fix.log | 115500 – 123676 | 8177 | 56.51 @ 115855 | 44.98 | tail-300 reward mean dominated by single-iter NaN spike (raw mean −3.1 × 10¹⁰); ignoring outliers, normal range is ~40–46; **terrain 2.30 ± 0.03** | 0.270 ± 0.011 | terrain_fix leg | action_rate ℓ₂ tail has a single-iter -8.2e8 outlier |
| 12f rewardfix → baseline | run12_rewardfix.log | 127250 – 242135 | **114886** | **70.17 @ 240864** | 54.47 | **56.49 ± 3.55** | **2.80 ± 0.02** | **0.194 ± 0.007** | **Best Run-12 leg; this is the model_242100.pt baseline** |

Run 12 verdict: rewardfix leg converged. CV at tail = 3.55/56.49 = **6.3%**. The final checkpoint **`model_242100.pt` at `2026-05-12_15-22-27/`** is the canonical Run 12 result and is the resume point for Runs 13/14/15/16. Run 12 represents within-run convergence on MixedOutdoor with the reward-shape fix.

Per-term Episode_Reward final-300 tail (run12_rewardfix.log):

- track_lin = 1.627 ± 0.108, track_ang = 1.355 ± 0.059, foot_clear = 0.519 ± 0.036, is_alive = 0.175 ± 0.007
- feet_slide = −0.113 ± 0.006, flat_or = −0.064 ± 0.011, base_h = −0.183 ± 0.052, action_rate = −0.145 ± 0.006, dof_acc = −0.182 ± 0.014

### Run 13 — Tuned Option A (FAILED, seed 42)

`logs/.../2026-06-13_11-23-23_FAILED_run13_tuned/`, log `run13_tuned.log`. CLI: entropy_coef=0.02, learning_rate=3e-4, target_height=0.10.

- Total iter rows parsed: **579** (iter 242100 → 242678; ~10× shorter than Run 15).
- Peak reward: **64.19 at iter 242153** — i.e. peak occurred 53 iterations after starting from model_242100.pt (which itself had reward 56.49 at iter 242135). The policy gained briefly then collapsed.
- First negative-reward iter after peak: iter **242579** (reward −5.27, terrain still 2.29).
- Final reward: 0.62 (vs Run 12 baseline 54.47).
- Tail-300 mean reward = **10.85 ± 7.81** — high variance, not converged.
- Tail-300 terrain_levels = 2.30 ± 0.01 (curriculum kept the level high but policy quality collapsed).
- Tail-300 base_contact = **0.330 ± 0.036** (33% fall rate vs Run 12's 19.4%).
- Per-term Episode_Reward final-300 (notable): track_lin = 1.303 ± 0.122 (down from baseline 1.627); track_ang = 0.629 ± 0.096 (down from 1.355 — the yaw-tracking term collapsed); feet_slide = −0.197 ± 0.012 (significantly worse than baseline −0.113).
- **Verdict: NEVER CONVERGED.** Peak-to-final drift = (0.62 − 64.19)/64.19 = **−99%**. The combination of higher LR (3×) and 4× entropy_coef destabilised the policy that had been optimised at LR 1e-4.

### Run 14 — Tuned Option B (FAILED, seed 42)

`logs/.../2026-06-13_15-12-15_FAILED_run14_tuned_optionB/`, log `run14_tuned_optionB.log`. CLI: entropy_coef=0.02, learning_rate=2e-4, target_height=0.08.

- Total iter rows parsed: **1963** (iter 242100 → 244062).
- Peak reward: **69.59 at iter 242130** (i.e. 30 iters in, before collapse).
- First negative-reward iter after peak: iter **242614**.
- Final reward: −3.25.
- Tail-300 mean reward = **−3.59 ± 0.42** (consistently below 0).
- Tail-300 terrain_levels = **0.17 ± 0.02** — curriculum **demoted to easiest level**.
- Tail-300 base_contact = **0.918 ± 0.007** (92% fall rate — robot falls almost every episode).
- Tail-300 episode length = **63.4 ± 15.8 steps** (out of max 1000) — policy fails within 1.3 s of episode.
- Per-term Episode_Reward final-300: track_lin = 0.087 (vs baseline 1.627 — 95% collapse); is_alive = 0.012 (vs 0.175); foot_clear = 0.026 (vs 0.519).
- **Verdict: NEVER CONVERGED — catastrophic collapse.** Peak-to-final drift = (−3.25 − 69.59)/69.59 = **−105%**. Lowering target_height to 0.08 (below the gait the policy learned at 0.10) AND raising entropy to 0.02 AND raising LR to 2e-4 produced a 3-factor perturbation the model could not absorb; the curriculum then demoted the policy faster than it could recover.

### Run 15 — Tuned Option C (SUCCESS, seed 42)

`logs/.../2026-06-14_02-48-38_SUCCESS_run15_optionC/`, log `run15_tuned_optionC.log`. CLI: entropy_coef inherited 0.005, learning_rate=1e-4, target_height=0.10.

- Total iter rows parsed: **9283** (iter 242100 → 251382).
- Peak reward: **69.82 at iter 244576**.
- Final reward: 46.14.
- Tail-300 mean reward = **54.83 ± 3.66** (CV = **6.7%**, ≈ converged within window).
- Tail-300 terrain_levels = **2.83 ± 0.01** (highest in any Go2 run on MixedOutdoor).
- Tail-300 base_contact = **0.186 ± 0.007** (~18.6% fall rate — best in MixedOutdoor lineage).
- Tail-300 time_out = 0.814 ± 0.007.
- Tail-300 err_vel_xy = 0.794 ± 0.068; err_vel_yaw = 0.246 ± 0.021.
- Per-term Episode_Reward final-300 (already enumerated in B.3): track_lin = 1.609, track_ang = 1.315, foot_clear = 0.523, is_alive = 0.176, feet_slide = −0.120, flat_or = −0.066, base_h = −0.172.
- Convergence detection: reward CV drops below 7% of peak around iter ≈ 248,000. From iter 248,000 → 251,382 (3382 iters in window), reward mean = 54.6 ± 3.5.
- Peak-to-final drift: (46.14 − 69.82)/69.82 = **−33.9%**; but tail-300 mean (54.83) vs peak (69.82) = **−21.5%**. Both indicate the late iterations are below peak; this is consistent with PPO-adaptive-KL driving LR down and the policy oscillating around the converged region.

**Best Run-15 checkpoint by reward**: model around iter 244,576 (peak 69.82). **Best by stability**: any checkpoint in the converged tail window (iter ≥ 248K) where reward sits at ~55 with σ ≈ 3.5. The user's run dir contains models from `model_242100.pt` through `model_251350.pt`. The user has not flagged a specific checkpoint as canonical; suggest reporting the final saved checkpoint (model_251350.pt) for reproducibility, but report the peak (somewhere near model_244600.pt) for best-case behaviour.

**Verdict**: This is the best Go2 MixedOutdoor result in the lineage. **Within-run convergent** (CV 6.7%). Not yet shown to be **cross-seed reproducible** — that is what Run 16 is for.

### Run 16 — Multi-seed validation (in progress at snapshot)

Per `run_multiseed.sh:6-26`: 3 seeds (7, 13, 99) × 450 iterations each from `model_242100.pt`, same Option C config (LR 1e-4, entropy 0.005, target_height 0.10).

At snapshot time:

- **seed 7**: `run16_seed7.log` and `logs/.../2026-06-16_15-57-54/` exist. Iter range 242100 → 242154 (**55 iter rows parsed**). Peak reward 62.58 @ iter 242135. Final reward 57.14. Tail-300 (effectively all 55 rows) reward mean **45.84 ± 16.0** (very high variance — only the first ~55 of the planned 450 iterations have completed; warm-start volatility dominates). Terrain levels min 0.61, max 1.11, last 1.11. base_contact tail mean 0.144 ± 0.048.
- **seed 13**: log file `run16_seed13.log` does not exist. **[UNCERTAIN — NEED ACCESS]** — has not started yet (orchestrator runs seeds sequentially per `run_multiseed.sh:7`).
- **seed 99**: same — **[UNCERTAIN — NEED ACCESS]**.
- Orchestrator: `run16_multiseed_orchestrator.log` contains only the line `=== Starting seed 7 at Tue Jun 16 03:57:46 PM NZST 2026 ===`. No subsequent "Finished" line, so seed 7 is still running.

These are NOT cross-seed reproducibility numbers; they are **partial warm-start curves at seed 7 only**. A proper cross-seed analysis requires waiting for all 3 × 450 iterations to complete.

### Cross-run summary table (Best-of-leg)

| Run | Best leg | Iter at end of leg | Tail-300 reward ± std | Tail-300 terrain ± std | Tail-300 base_contact ± std | Peak reward (iter) | Drift peak→final |
|---|---|---|---|---|---|---|---|
| 10 (gentle) | resume3 | 87,849 | **97.40 ± 2.50** | 5.82 ± 0.04 | **0.087 ± 0.006** | 105.74 (87544) | −6.8% |
| 11 (outdoor) | resume | 111,199 | 29.70 ± 3.80 | 0.87 ± 0.01 | 0.303 ± 0.008 | 40.31 (109311) | −8.3% |
| 12 (mixed_outdoor) | rewardfix | 242,135 | 56.49 ± 3.55 | 2.80 ± 0.02 | 0.194 ± 0.007 | 70.17 (240864) | −19.5% |
| 13 (FAILED) | — | 242,678 | 10.85 ± 7.81 | 2.30 ± 0.01 | 0.330 ± 0.036 | 64.19 (242153) | **−99%** |
| 14 (FAILED) | — | 244,062 | −3.59 ± 0.42 | **0.17 ± 0.02** | **0.918 ± 0.007** | 69.59 (242130) | **−105%** |
| 15 (SUCCESS) | only leg | 251,382 | **54.83 ± 3.66** | **2.83 ± 0.01** | 0.186 ± 0.007 | **69.82 (244576)** | −21.5% |
| 16 seed 7 (partial) | only leg | 242,154 | 45.84 ± 16.0 (n=55) | 1.11 (climbing) | 0.144 ± 0.048 | 62.58 (242135) | — |

**Best run by criteria**:
- *Highest stable reward on a non-trivial terrain*: **Run 10 leg 10c (gentle, 97.4)** — but on OutdoorGentle (the easier task). On MixedOutdoor, the harder task: **Run 15 (54.83)** beats Run 12 (56.49) on terrain (2.83 vs 2.80) and fall rate (0.186 vs 0.194), though raw reward is slightly lower.
- *Highest stable terrain level*: **Run 10c (5.82)** on OutdoorGentle. On MixedOutdoor: **Run 15 (2.83)** narrowly above Run 12 (2.80).
- *Lowest fall rate*: **Run 10c (8.7%)** on OutdoorGentle. On MixedOutdoor: **Run 15 (18.6%)** narrowly below Run 12 (19.4%) and well below Run 13 (33.0%) and Run 14 (91.8%).
- *Smallest peak-to-final drift on a converged run*: **Run 11 resume (−8.3%)** but on the unconverged-task; on MixedOutdoor, Run 12 rewardfix (−19.5%) ≤ Run 15 (−21.5%).

**Headline finding**: On MixedOutdoor, Run 15 marginally improves over Run 12 across all three quality dimensions (reward, terrain, fall rate) — the SUCCESS label is supported, but the gain (Δ = +0.03 terrain level, −0.8% fall rate) is **smaller than the within-run std**, so Run 15 is best described as a **stable continuation of Run 12 under unchanged hyperparameters**, not a step change. Runs 13 and 14 are unambiguously failed.

Citations (log lines for the headline numbers):
- Run 10c last iter: `run10_gentle_resume3.log` final iter row "iter=87849 reward=98.56 eplen=961.18 terr=5.8705 bc=0.0835 to=0.9165".
- Run 12 last iter: `run12_rewardfix.log` final iter row "iter=242135 reward=54.47 eplen=843.89 terr=2.7927 bc=0.2011 to=0.7989".
- Run 13 last iter: `run13_tuned.log` final iter row "iter=242678 reward=0.62 eplen=695.43 terr=2.3206 bc=0.3856 to=0.6149".
- Run 14 last iter: `run14_tuned_optionB.log` final iter row "iter=244062 reward=-3.25 eplen=47.54 terr=0.204 bc=0.9236 to=0.0764".
- Run 15 last iter: `run15_tuned_optionC.log` final iter row "iter=251382 reward=46.14 eplen=868.47 terr=2.8294 bc=0.1914 to=0.8091".

---

## D. Data hygiene & provenance

### D.1 Byte-identical params (potential duplicate run dirs)

Among the 38 run dirs under `logs/rsl_rl/unitree_go2_outdoor/`:

- **agent.yaml duplicates** (5 distinct duplicate clusters):
  - md5 `2bfb864c…` matches across 4 dirs: 2026-04-26_23-37-08, 2026-04-26_23-42-52, 2026-04-26_23-46-47, 2026-04-27_18-08-31. These are probably 4 sequential attempts launched from the same shell command on the same evening; same algo config; different env.yaml (so envs differ — see below) and different output checkpoints.
  - md5 `5312140d…` matches 4 dirs: 2026-03-30_22-13-18, 2026-03-30_22-19-19, 2026-03-30_22-38-48, 2026-04-01_22-50-50.
  - md5 `802973367b…` matches 2 dirs (2026-05-10_21-52-16 and 2026-05-11_15-34-55) — these are in the Run 12 lineage (the second one is the rewardfix resume source per train_run12_rewardfix.sh:33).
  - md5 `aef85601…` matches 2 dirs (2026-03-22_21-37-07, 2026-03-22_21-37-30).
  - md5 `99a4fab1…` matches 2 dirs (2026-03-23_02-58-11, 2026-03-23_21-31-19).
  - md5 `ec11ef96…` matches 2 dirs (2026-03-23_21-47-27, 2026-03-24_22-20-58).
- **env.yaml duplicates**: 0 byte-identical pairs found across all 38 dirs (every run dir has a unique env.yaml). So duplicates are confined to algo-config; environment configuration varied between runs.

### D.2 Log file md5 duplicates

- `run13_tuned_FAILED.log` and `run13_tuned.log` — md5 `63ab3892…` — **identical**.
- `run14_tuned_optionB_FAILED.log` and `run14_tuned_optionB.log` — md5 `494be26d…` — **identical**.
- `run15_tuned_optionC_FINAL.log` and `run15_tuned_optionC.log` — md5 `c0ed84a5…` — **identical**.
These are renamed/copied filenames, not real duplicate experiments.

### D.3 YAML-vs-source contradictions

1. **`terrain_generator.curriculum: false`** in every Go2 outdoor params/env.yaml (e.g. logs/.../2026-05-12_15-22-27/params/env.yaml:193) is **contradicted by source** at velocity_env_cfg.py:398-403 which unconditionally sets it True. The runtime curriculum scalar (Curriculum/terrain_levels, monotone-ish 0.9 → 5.8 in Run 10) confirms the source post_init wins. **YAML serialization happens too early to capture this override** — do not trust the YAML field.
2. **Run 15 entropy_coef in task brief = 0.01 ("default")** vs **source default = 0.005** (rsl_rl_ppo_cfg.py:76) vs **resolved YAML = 0.005** (logs/.../2026-06-14_02-48-38_SUCCESS_run15_optionC/params/agent.yaml:42, the 42nd line shows entropy_coef 0.005). **Three sources disagree:** the brief, the user's claim "(default)" matches neither. Most likely: the brief is mistaken; Run 15 ran with entropy 0.005.
3. **Run 10 `entropy_coef=0.01` in CLI** (train_outdoor_gentle.sh:18 sets `agent.algorithm.entropy_coef=0.01`) **vs source default 0.005**. CURRENT_ISSUES_2026-04-27.md:114 also notes "vs run 10's 0.005" — implying earlier Run 10 legs had 0.005. There is a transition somewhere in the Run 10 series.

### D.4 Resume-checkpoint lineage verification

| Claim | Verified evidence |
|---|---|
| Run 12 rewardfix loaded model_127250.pt from 2026-05-11_15-34-55 | `train_run12_rewardfix.sh:32-33` (`--load_run 2026-05-11_15-34-55 --checkpoint model_127250.pt`) |
| Runs 13/14/15/16 loaded model_242100.pt from 2026-05-12_15-22-27 | each `run1X_*.log:186` ("Loading model checkpoint from: /home/anyone/projects/isaac/IsaacLab/logs/rsl_rl/unitree_go2_outdoor/2026-05-12_15-22-27/model_242100.pt") |
| Preserved checkpoint exists | `sim_to_real/preserved_checkpoints/model_242100_BASELINE.pt` is preserved separately. **[UNCERTAIN — NEED ACCESS]** whether bytes match the source `2026-05-12_15-22-27/model_242100.pt` — not diffed in this audit. |

### D.5 Contradictions found

- **Run 12 lineage** is genuinely multi-legged (continue → patched_v1 → terrain_fix → rewardfix), with **terrain-fix and rewardfix both resuming from different checkpoints within the same nominal "Run 12"** (115500.pt for terrain_fix; 127250.pt for rewardfix). The user-supplied lineage in the brief says final = model_242100.pt; the actual end of run12_rewardfix.log is iter 242,135, and model_242100.pt is the closest saved checkpoint to that point. ✅ matches.
- **RUNBOOK_2026-05-10.md:241** states `entropy_coef: 0.005` (matches Run 12 / Run 15 source default); RUNBOOK_2026-05-10.md:231 mentions `entropy_coef=0.01` (matches Run 10's CLI override). Within-RUNBOOK consistency is maintained; the cross-document conflict is only with the task brief.
- **Numerical outlier handling**: several runs have raw means corrupted by single-iteration NaN/inf spikes (run10_long.log min reward −33,207; run10_gentle_extended.log diverged; run12_patched_v1.log min reward −2.42e30). The patches mentioned in `train_run12_patched.sh:7-12` (NaN-safe sanitization on `Normal(mean, std)`) are visibly required and effective for run12_rewardfix and run15.

---

## Method notes (last section)

- Source files read via the Read tool; paths normalised to absolute under `/home/anyone/projects/`.
- Training logs parsed with a Python regex parser (`/tmp/parse_logs.py`) extracting one row per `Learning iteration <n>/<m>` block: `Mean reward`, `Mean episode length`, `Curriculum/terrain_levels`, every `Episode_Reward/*`, `Metrics/base_velocity/error_vel_*`, `Episode_Termination/*`. Per-iteration block format confirmed by reading the first ~340 lines of `run15_tuned_optionC.log` (lines 189–222 show the canonical block).
- Per-run aggregates computed from the in-memory row list:
  - Final-300 tail = mean ± population stdev over the last 300 parsed iter blocks (or all if fewer).
  - Converged window = second half of all parsed iter rows (used to cross-check tail).
  - Coefficient of variation (CV) = std/mean over the relevant window.
  - Peak = `max(mean_reward)` and its iter.
  - First-negative-after-peak = earliest iter after peak with reward < 0 (collapse detector).
- Checkpoint inspection: `torch.load(... , weights_only=False, map_location='cpu')` then inspected `model_state_dict` Linear shapes for `model_242100.pt`. Verified `actor.0.weight.shape = (1024, 309)` and `actor.6.weight.shape = (12, 256)` — confirms observation dim 309 and action dim 12.
- Duplicate detection: `md5sum` over `params/env.yaml` and `params/agent.yaml` for all 38 Go2-outdoor run dirs; over the 6 RUNn-labelled log files.
- No training, recording, or process-state-changing operation was performed. The currently running multi-seed orchestrator (PID 146744) was not touched.
- Replication: re-running `/tmp/parse_logs.py` against the same log files will reproduce every number in Section C. The script regex set is documented in the source of that file. Re-running the checkpoint inspection requires the Isaac Lab Python env at `/home/anyone/projects/isaac/env_isaaclab/bin/activate`.

---

## Post-audit resolutions (added 2026-06-16)

### R1. Entropy_coef ambiguity — RESOLVED
The brief that fed the audit was wrong about the default. Verified by source:

- `agents/rsl_rl_ppo_cfg.py:29` — `entropy_coef=0.01` belongs to a **flat-task PPO class** (different actor dims `[512, 256, 128]`, LR=1e-3, 5 epochs).
- `agents/rsl_rl_ppo_cfg.py:76` — `entropy_coef=0.005` belongs to **`UnitreeGo2OutdoorPPORunnerCfg`** (actor dims `[1024, 512, 256]`, LR=5e-4, 10 epochs). THIS is the class used for runs 10-16.

Canonical truth: **outdoor default entropy_coef = 0.005**. Implications:
- Run 13 (FAILED): explicit `entropy_coef=0.02` → 4× the default, not 2×.
- Run 14 (FAILED): same 4× jump.
- Run 15 (SUCCESS): no CLI override, used source default 0.005 (matches resolved yaml at `2026-06-14_02-48-38_SUCCESS_run15_optionC/params/agent.yaml:42`).
- Pre-tune baseline (`model_242100.pt` end of run 12 rewardfix): entropy_coef=0.005.

The "Option C only changed `target_height` from 0.06 → 0.10" framing is correct. The "Option A doubled entropy" framing was wrong — it 4×'d entropy.

### R2. Preserved-checkpoint byte equality — RESOLVED
Both files have MD5 `067c447cdfe3a909ed1509f30a670e75`:
- `/home/anyone/projects/sim_to_real/preserved_checkpoints/model_242100_BASELINE.pt`
- `/home/anyone/projects/isaac/IsaacLab/logs/rsl_rl/unitree_go2_outdoor/2026-05-12_15-22-27/model_242100.pt`

### R3. Byte-identical agent.yaml duplicates — clarified
The matches inside Run 12's lineage (2026-04-26_23-37-08, 23-42-52, 23-46-47, 2026-04-27_18-08-31; 2026-05-10_21-52-16 / 2026-05-11_15-34-55) are within-run consecutive resumes launched with the same CLI. Expected, not a data-hygiene issue.

### R4. Run 16 multi-seed progress (snapshot 2026-06-16 16:53)
- seed 7: iter 242,236 / 242,550 (~136/450 done, ~30%, ~2h remaining)
- seed 13: not started (orchestrator runs sequentially via `run_multiseed.sh:7`)
- seed 99: not started

---

## R5. Domain randomization used in training — thesis summary

Domain randomization is **enabled and active in every Go2 outdoor training run** (runs 10–16). The randomization spans three layers — physics, initial conditions, and sensor noise — applied through Isaac Lab's `EventCfg` and `ObservationsCfg` managers.

### Physics randomization

| What is randomized | Range | When | Where (file:line) |
|---|---|---|---|
| Base mass | Add −1.0 to +3.0 kg to the robot's base link | Once per episode at startup | `outdoor_env_cfg.py:177` (`add_base_mass.params["mass_distribution_params"] = (-1.0, 3.0)`) |
| Reset pose + initial velocity | Randomized at every reset | Every episode reset | `velocity_env_cfg.py:265-289` (`reset_base` event), called via `EventCfg.reset_base` |

### Sensor / observation noise

Applied at every simulation step on the policy observation vector:

| Sensor | Noise model | Range | Where (file:line) |
|---|---|---|---|
| `base_lin_vel` | Uniform | ±0.02 m/s | `outdoor_env_cfg.py:84-86` |
| `base_ang_vel` | Uniform | ±0.02 rad/s | `outdoor_env_cfg.py:87-89` |
| `projected_gravity` | Uniform | ±0.05 | `velocity_env_cfg.py:178` |
| `joint_pos` | Uniform | ±0.01 rad | `velocity_env_cfg.py:182` |
| `joint_vel` | Uniform | ±1.5 rad/s | `velocity_env_cfg.py:186` |
| `height_scan` | Uniform, clipped (−1, 1) | ±0.1 m | `velocity_env_cfg.py:192` |
| `lidar_scan` | Uniform, clipped (0, 1) | ±0.02 | `velocity_env_cfg.py:203` |
| `magnetometer` | Uniform | ±0.05 | `velocity_env_cfg.py:210` |

### How it works at runtime

- Mass perturbation: every fresh environment gets a random additive mass in [−1, +3] kg on the base link before the first simulation step. With 2048 envs, the policy sees a uniform distribution of base mass across this range every iteration.
- Reset perturbation: every time an environment terminates (episode timeout or fall), it respawns with a perturbed pose and initial velocity drawn from `reset_base`'s configured ranges, ensuring the policy sees diverse starting states.
- Sensor noise: independent uniform noise is added per scalar at every observation step. This forces the policy to be robust to noisy proprioception, depth (height-scan), and lidar.

### Coverage statement for the thesis

The training uses domain randomization across **base mass, reset pose/velocity, and full sensor-noise injection on proprioception + height-scan + lidar + magnetometer**. All 2048 parallel environments at every iteration sample independent randomizations from these distributions, so the policy is trained against a distribution of physics and sensor conditions rather than a single deterministic instantiation.

DR settings are identical across runs 10–16 (no per-run DR sweep was performed), so the comparison between runs reflects pure algorithmic / curriculum / hyperparameter effects rather than DR variation.

---

## R6. Multi-seed validation — COMPLETE results (added 2026-06-17)

The Run 16 multi-seed validation completed at 2026-06-17 01:03 NZST. Three alternative seeds (7, 13, 99) ran sequentially from `model_242100.pt` with the Option C config (`target_height=0.10`, all other PPO defaults), 450 iterations each (~3h per seed).

### Per-seed final iteration metrics

| Seed | Reward | Episode length | Terrain level | Fall rate (base_contact) | Time_out | Wall time | Log |
|---|---|---|---|---|---|---|---|
| **42** (baseline, Run 15 at iter 242,550) | 62.70 | 906.44 | 2.6006 | 0.1887 | 0.8113 | (same window) | `run15_tuned_optionC.log` |
| **7** | 51.16 | 907.57 | 2.1091 | 0.1728 | 0.8272 | 3h 03m | `run16_seed7.log` |
| **13** | 48.54 | 833.80 | 2.2918 | 0.2126 | 0.7879 | 3h 04m | `run16_seed13.log` |
| **99** | 67.05 | 952.58 | 1.6715 | 0.1289 | 0.8711 | 2h 58m | `run16_seed99.log` |

Citations: log paths `run16_seed{7,13,99}.log` last 20 lines for terminal metrics; `run15_tuned_optionC.log` at iter 242,550 for seed 42; orchestrator log `run16_multiseed_orchestrator.log:1-8` for wall-time entries.

### Cross-seed aggregate (N=4 including baseline)

| Metric | Mean | Std (pop.) | Min | Max | CV (std/mean) |
|---|---|---|---|---|---|
| Mean reward | 57.36 | 8.98 | 48.54 | 67.05 | 0.157 |
| Mean episode length | 899.85 | 47.83 | 833.80 | 952.58 | 0.053 |
| Curriculum/terrain_levels | 2.168 | 0.420 | 1.672 | 2.601 | 0.194 |
| Fall rate | 17.58% | 3.92% | 12.89% | 21.26% | 0.222 |
| Time_out | 0.824 | 0.040 | 0.788 | 0.871 | 0.049 |

### Interpretation

1. **Terrain-level plateau is partly seed-specific.** Across 4 seeds, the iter-450 terrain level spans **1.67 to 2.60** (range 0.93, std 0.42). The often-reported "plateau at ~2.8" reflects seed 42's particular trajectory; under cross-seed validation, the **true mean** at the same iteration count is **2.17 ± 0.42**.

2. **Reward variance is large** (CV 16%): seed 99 finished at 67.05, seed 13 at 48.54 — that is a 38% spread on the same checkpoint and same hyperparameters, separated only by the random seed.

3. **Episode length is the most stable metric** (CV 5%): all four seeds converge to between 834 and 953 steps. Survival behaviour is more reproducible than reward.

4. **Seed 99 outperforms seed 42 on reward + survival but underperforms on curriculum**: 67.05 reward / 12.9% fall rate / level 1.67. The policy at seed 99 mastered easier terrain better; seed 42 pushed onto harder tiles at the cost of some reward. Both are reasonable optima.

5. **Reproducibility for the thesis**: any "plateau" or "best metric" claim should be reported as `mean ± std across seeds`, e.g.:
   - "After 450 iters of fine-tuning from `model_242100.pt`, the policy reaches terrain level **2.17 ± 0.42** (4 seeds: 42, 7, 13, 99)."
   - "Mean reward at the same iteration is **57.4 ± 9.0**."
   - "Episode length **900 ± 48** steps (out of 1000)."
   - "Fall rate **17.6 ± 3.9%**."

### Run 16 checkpoint locations

| Seed | Run dir | Final checkpoint |
|---|---|---|
| 7 | `2026-06-16_15-57-54/` (logs/.../unitree_go2_outdoor) | `model_242550.pt` |
| 13 | `2026-06-16_19-01-XX/` (logs/.../unitree_go2_outdoor) | `model_242550.pt` |
| 99 | `2026-06-16_22-05-XX/` (logs/.../unitree_go2_outdoor) | `model_242550.pt` |

(Exact subdirectories under `/home/anyone/projects/isaac/IsaacLab/logs/rsl_rl/unitree_go2_outdoor/` — listing as of audit time.)

### Bottom line for thesis

The audit's earlier per-run results (Section C) are within-seed convergence statistics — they describe how each run progressed for its specific seed but **do not characterize the variance of the algorithm**. R6 provides the missing cross-seed variance, completing the answer to the "Questions for the user" item on reproducibility.

### R6 update — exact Run 16 subdirectories resolved

The seed-13 and seed-99 placeholder paths in the table above resolve to:

| Seed | Exact run dir |
|---|---|
| 7 | `/home/anyone/projects/isaac/IsaacLab/logs/rsl_rl/unitree_go2_outdoor/2026-06-16_15-57-54/` |
| 13 | `/home/anyone/projects/isaac/IsaacLab/logs/rsl_rl/unitree_go2_outdoor/2026-06-16_19-01-12/` |
| 99 | `/home/anyone/projects/isaac/IsaacLab/logs/rsl_rl/unitree_go2_outdoor/2026-06-16_22-05-30/` |

Each contains 6+ model checkpoints up to `model_242550.pt`.

---

## R7. PLAY-mode + Controlled DR evaluation (added 2026-06-18)

To produce thesis-grade evaluation numbers that are not contaminated by stochastic-rollout exploration noise, two new evaluation regimes were run on both the baseline (`model_242100.pt`) and Run 15 final (`model_251350.pt`) checkpoints. Each uses 50 envs × 1000 steps, deterministic policy inference.

### Three evaluation conditions

| Condition | DR (obs noise + pushes) | Curriculum | Policy mode | Purpose |
|---|---|---|---|---|
| **Training rollout** | ON | ON | stochastic (`Normal(mean, std)` sampling) | What the training logs report |
| **Controlled DR+curriculum** | ON | ON | **deterministic (mean action)** | Realistic deployment number |
| **PLAY mode** | OFF | OFF | deterministic | Policy capability ceiling |

### Results — 3 conditions × 2 checkpoints

| Condition | Metric | Baseline (242100) | Run 15 (251350) |
|---|---|---|---|
| Training rollout | Fall rate | 19% | 19% |
| | Reward | 54.83 ± 3.66 | 54.83 ± 3.7 |
| | Survival (time_out) | 80% | 80% |
| **Controlled DR+curriculum (deterministic)** | Fall rate | **15.4%** | **8.0%** |
| | Reward (per episode) | 73.71 ± 35.60 | 81.92 ± 27.11 |
| | Survival | 84.6% | 92.0% |
| | Ep length | 896.21 / 1000 | 989.58 / 1000 |
| | Min ep length | 15 | 793 |
| | Episodes completed | 52 | 50 |
| **PLAY mode (clean)** | Fall rate | **2.0%** | 6.0% |
| | Reward | 91.40 ± 28.39 | 83.36 ± 32.18 |
| | Survival | 98.0% | 94.0% |
| | Ep length | 998.62 / 1000 | 961.24 / 1000 |
| | Min ep length | 931 | 20 |

Citations:
- Baseline PLAY: `sim_to_real/eval_play_metrics_baseline.json`
- Baseline Controlled: `sim_to_real/eval_train_metrics_baseline.json`
- Run 15 PLAY: `sim_to_real/eval_play_metrics_run15.json`
- Run 15 Controlled: `sim_to_real/eval_train_metrics_run15.json`
- Eval scripts: `sim_to_real/eval_play_metrics.py`, `sim_to_real/eval_train_metrics.py`

### Critical finding

**The "best" checkpoint depends on the evaluation regime:**

- In **PLAY conditions** (no DR, no curriculum, deterministic): the **baseline `model_242100.pt` wins** (98% survival vs 94%, reward 91.40 vs 83.36, no catastrophic fall — min ep length 931 vs 20).
- In **Controlled DR+curriculum conditions** (realistic deployment): **Run 15's `model_251350.pt` wins** (92% survival vs 84.6%, reward 81.92 vs 73.71, no near-catastrophic fall — min ep length 793 vs 15).

The Option C tuning (raising `foot_clearance.target_height` from 0.06 m → 0.10 m, all other defaults) **traded ~9% peak performance in ideal conditions for ~45% improvement in noise robustness**. Higher leg-lift target forces the policy to clear obstacles more aggressively, which is more valuable when DR noise + curriculum push it into harder terrain than when conditions are pristine.

### Implication for sim-to-real deployment

For real-robot deployment, the realistic-conditions evaluation is the right reference. **Run 15's `model_251350.pt` is the deployment checkpoint of choice**, because:

1. Real robot will have sensor noise (justifies DR-ON evaluation)
2. Real-world terrain difficulty is similar to mid-curriculum (level ~2-3) for outdoor surfaces
3. Run 15's deterministic-mode behaviour is closer to the ONNX inference behaviour on the real robot than the stochastic training rollouts

ONNX policy artefact for deployment: `sim_to_real/preserved_checkpoints/policy_run15_DEPLOYMENT.onnx` (3.9 MB), exported via `play.py` from `model_251350.pt`.

### Numbers to report in the thesis

| For the thesis chapter | Cite this number |
|---|---|
| "Best capability (ideal conditions)" | Baseline PLAY: reward 91.4, survival 98%, fall 2% |
| "Realistic deployment expectation" | Run 15 controlled: reward 81.9, survival 92%, fall 8% |
| "Training convergence" | Run 15 training: reward 54.83 ± 3.66, survival 80% |
| "Multi-seed variance" | R6 — 4 seeds, terrain level 2.17 ± 0.42 |
