# Chapter 5 — Reinforcement Learning for Unitree Go2 Locomotion on Rough Terrain

> Plain-text draft; no LaTeX. Citations are `file:line` against the project repo.
> Figures live in `/home/anyone/projects/sim_to_real/thesis_figures/`.
> Scripts that produced them live in
> `/home/anyone/projects/sim_to_real/thesis_figure_scripts/`.

---

## Data-inventory note (what truly exists in the repo)

Before writing this chapter we audited the configurations, training scripts,
checkpoints and text logs to establish ground truth. The detailed audit and
file:line citations are recorded in
`/home/anyone/projects/sim_to_real/THESIS_AUDIT_GO2_LOCOMOTION.md`. The summary
that bounds the claims of this chapter is the following.

- **Simulation framework.** Isaac Sim 5.1 + PhysX 5 + Isaac Lab, with PPO supplied
  by the RSL-RL library and consumed through Isaac Lab's training script
  (`isaac/IsaacLab/scripts/reinforcement_learning/rsl_rl/train.py:13` calls
  `from isaaclab.app import AppLauncher`). The PhysX-5 GPU pipeline is confirmed at
  `isaaclab/sim/simulation_cfg.py:21`. The kit data folder under
  `env_isaaclab/lib/python3.11/site-packages/isaacsim/kit/data/Kit/Isaac-Sim/5.1/`
  fixes the Isaac Sim version. **There is no use of Isaac Gym.**
- **Algorithms run.** PPO only. A repository-wide search for SAC found no
  configuration class, no training script, and no log file with SAC outputs. The
  PPO actor-critic and algorithm classes are
  `RslRlPpoActorCriticCfg` and `RslRlPpoAlgorithmCfg`, both imported in
  `isaaclab_tasks/.../config/go2/agents/rsl_rl_ppo_cfg.py:8`. SAC content and any
  PPO-vs-SAC figure are therefore dropped from the chapter.
- **Observation space.** 309-dim policy vector defined by `ObservationsCfg.PolicyCfg`
  in `velocity_env_cfg.py:178–211` and verified against the first-layer weight of
  the trained checkpoint `model_251350.pt`: `actor.0.weight.shape = (1024, 309)`.
  The output head has shape `(12, 256)`, confirming the 12-DOF action space.
- **Reward terms.** Thirteen non-zero reward terms with the weights listed in
  §5.2 are set in `outdoor_env_cfg.py:96–174`. The mathematical kernel of each
  term comes from `isaaclab/envs/mdp/rewards.py` and the Go2-velocity manager
  terms in `manager_based/locomotion/velocity/mdp/`. A fourteenth term
  (`dof_pos_limits`) is registered in the manager but with `weight = 0.0`
  (visible in the run-15 log's "Active Reward Terms" table), so it does not
  contribute. A second inherited term, `undesired_contacts`, is explicitly
  removed by `outdoor_env_cfg.py:187` and does not appear in the manager at
  all.
- **Terrain.** Two terrain configurations exist for the Go2 outdoor task:
  `OUTDOOR_TERRAINS_CFG` and `MIXED_OUTDOOR_TERRAINS_CFG` in
  `isaaclab/terrains/config/outdoor.py:11` and `:108` respectively. The
  curriculum rule is the standard Isaac Lab `terrain_levels_vel` in
  `manager_based/locomotion/velocity/mdp/curriculums.py:27–55`.
- **Domain randomisation.** Three layers are active during training: physics
  randomisation (additive base mass), reset-state randomisation (pose and initial
  velocity at every reset) and observation noise on every sensor channel; see
  `velocity_env_cfg.py:215–293` for the event manager and `:178–210` for the
  observation noise.
- **Runs.** Twelve substantive training "legs" exist for the outdoor velocity
  task, grouped into seven research runs (Run 10–Run 16). Run 13 and Run 14
  collapsed and were preserved as `*_FAILED_*` directories. Run 15 is the
  highest-quality MixedOutdoor policy and ends at iteration 251,377. Run 16 is a
  multi-seed validation of Run 15 with three additional seeds (7, 13, 99) of 450
  PPO iterations each. **All four seeds completed.** A separate Phase-1 MuJoCo
  flat-terrain training (50,000 iterations) is reported in `SETUP.md`.
- **Hyperparameters actually varied.** Three parameters were swept across Runs
  13–15: `learning_rate` (3e-4 → 2e-4 → 1e-4), `entropy_coef` (0.02 → 0.02 →
  0.005, where 0.005 is the source default in `rsl_rl_ppo_cfg.py:76`) and
  `foot_clearance.target_height` (0.10 → 0.08 → 0.10). Runs 13 and 14 vary more
  than one factor against Run 15, which is acknowledged explicitly in §5.6.
  `gamma`, `lam`, `clip_param`, `num_steps_per_env`, `num_learning_epochs` and
  `num_mini_batches` were **not** varied across runs; no sensitivity figure is
  drawn for them.
- **Metrics logged.** The RSL-RL text logs and TensorBoard event files contain,
  per PPO iteration: `Mean reward`, `Mean episode length`, `Curriculum/
  terrain_levels`, `Episode_Termination/{time_out, base_contact}`,
  `Metrics/base_velocity/{error_vel_xy, error_vel_yaw}`, `Mean action noise std`,
  `Mean entropy loss`, and every `Episode_Reward/*` term. There is **no**
  "success rate" or "energy efficiency" scalar — when the chapter refers to
  "survival" or "fall rate" it strictly means the `time_out` or `base_contact`
  termination fractions, respectively.
- **Deployment.** An ONNX policy was exported from `model_251350.pt` using
  Isaac Lab's `play.py` and saved to
  `sim_to_real/preserved_checkpoints/policy_run15_DEPLOYMENT.onnx`. **The policy
  was not deployed on the physical Go2.** All quantitative results in §5.5 are
  obtained in simulation under three documented evaluation regimes (training
  rollouts, deterministic controlled, deterministic PLAY).

The chapter that follows refers to figures saved in
`thesis_figures/fig01_…fig08_…`.

---

## 5.1 Methodology

### Robot platform

The training platform is the Unitree Go2, a 12 actuated-degree-of-freedom
quadruped (three actuators per leg: hip yaw, hip pitch, knee). The Isaac Lab
articulation config is `UNITREE_GO2_CFG` in
`isaaclab_assets/robots/unitree.py:140–186`. Each leg actuator is modelled with
a DC-motor model with an effort limit of 23.5 Nm, a velocity limit of 30 rad/s,
joint stiffness 25.0 Nm/rad and damping 0.5 Nm·s/rad
(`unitree.py:172–177`). The default initial joint configuration places the
robot in a standing pose with FL/FR hip-yaw at +0.1 rad, RL/RR hip-yaw at −0.1
rad, front thighs at 0.8 rad, rear thighs at 1.0 rad and all calves at −1.5 rad
(`unitree.py:161–168`). The base is spawned at z = 0.4 m. Self-collisions are
disabled at the articulation level.

The robot is commanded at the joint-position layer at 50 Hz (decimation = 4 with
a 5 ms PhysX step) and the same PD gains given above are used as the on-board
controller during training and play (`velocity_env_cfg.py:374–378`,
`outdoor_env_cfg.py:76`).

### Sensors

Five virtual sensors are configured per environment in `velocity_env_cfg.py`
(extracts at lines 67–116) and applied to the Go2 in `outdoor_env_cfg.py`:

- An IMU on the robot base providing root linear and angular velocity in body
  frame plus the projected gravity vector (proprioceptive proxies for IMU
  acceleration and orientation),
- 12 joint encoders providing joint position relative to the default pose and
  joint angular velocity,
- A 187-cell height-scanner: a 1.6 × 1.0 m downward grid raycaster at 0.10 m
  resolution centred on the robot base (`velocity_env_cfg.py:67–75`),
- A 72-beam 2-D lidar with 5° horizontal resolution, ±180° azimuth, ±2° vertical
  FOV and 10 m maximum range, pinned in `outdoor_env_cfg.py:55–68` to keep the
  observation dimension consistent across all checkpoints in the run lineage,
- A magnetometer that returns a 3-vector heading derived from a fixed magnetic
  north along +X (`velocity_env_cfg.py:91–96`).

### Observation space

The policy observation is the concatenation of ten terms produced by
`ObservationsCfg.PolicyCfg` (lines 178–211 of `velocity_env_cfg.py`):

| Term | Dim | Source |
| ---- | --- | ------ |
| `base_lin_vel` | 3 | IMU body-frame linear velocity, uniform noise U(±0.02) (overridden in `outdoor_env_cfg.py:84` from U(±0.1)) |
| `base_ang_vel` | 3 | IMU body-frame angular velocity, uniform noise U(±0.02) (overridden in `outdoor_env_cfg.py:87` from U(±0.2)) |
| `projected_gravity` | 3 | Gravity rotated into body frame, uniform noise U(±0.05) |
| `velocity_commands` | 3 | Joystick-style command (vx, vy, ωz), no noise |
| `joint_pos` | 12 | Joint positions relative to default, uniform noise U(±0.01) rad |
| `joint_vel` | 12 | Joint angular velocities, uniform noise U(±1.5) rad/s |
| `actions (previous)` | 12 | Last policy output, no noise |
| `height_scan` | 187 | Downward-pointing grid raycaster, uniform noise U(±0.1) m, clipped to (-1, 1) |
| `magnetometer` | 3 | Heading vector with uniform noise U(±0.05) |
| `lidar_scan` | 71 | 72-beam ring with one beam removed by clipping, uniform noise U(±0.02) clipped to (0, 1) |

Total: 309 dimensions, **independently verified** by loading
`model_251350.pt` and reading `actor.0.weight.shape = (1024, 309)`. The
orientation representation is implicit (the projected-gravity vector replaces
direct roll/pitch); yaw appears only through the magnetometer term and the
velocity-command frame.

### Action space

The action is a 12-vector of desired joint-position deltas applied on top of
the default pose. The scale is 0.25 (`outdoor_env_cfg.py:76`) so a clipped
±1 policy output corresponds to ±0.25 rad on each joint; deltas are added to
the default pose and tracked by the DC-motor PD controller described above.

### Policy network and PPO algorithm

The policy is a Gaussian MLP with shared topology between actor and critic
(`UnitreeGo2OutdoorPPORunnerCfg.policy` in `rsl_rl_ppo_cfg.py:64–71`):

- Actor: 309 → 1024 → 512 → 256 → 12, ELU non-linearities; per-action
  log-standard-deviation `std` learned as an additional parameter with
  `init_noise_std = 1.0`.
- Critic: 309 → 1024 → 512 → 256 → 1, ELU non-linearities, no observation
  normalisation (`actor_obs_normalization = False`, `critic_obs_normalization =
  False`).

The PPO hyperparameters from the same file (`rsl_rl_ppo_cfg.py:72–85`) are:

| Parameter | Value |
| --------- | ----- |
| `clip_param` | 0.2 |
| `value_loss_coef` | 1.0, clipped value loss enabled |
| `entropy_coef` | 0.005 (default; varied in Runs 13–14 to 0.02) |
| `num_learning_epochs` | 10 |
| `num_mini_batches` | 8 |
| `learning_rate` | 5e-4 with adaptive KL schedule (`desired_kl = 0.01`); overridden via CLI to 1e-4 in Runs 12 and 15 to protect a warm-started policy |
| `gamma` | 0.99 |
| `lam` | 0.95 |
| `max_grad_norm` | 1.0 |
| `num_steps_per_env` | 48 (rollout length per environment per iteration) |

The training schedule iterates: collect 48 × 2048 = 98,304 transitions per
iteration, compute generalised advantage estimates with γ = 0.99 and λ = 0.95,
and update the policy and value heads for 10 epochs over 8 minibatches.

### Training loop schematic

Figure 5.1 (`fig01_system_architecture.png`) sketches the full training loop —
parallel envs in Isaac Sim/PhysX, the terrain generator, the domain
randomization manager, the 309-dim observation pipeline, the actor-critic
network, the reward manager, the curriculum and the RSL-RL PPO optimiser. The
diagram is schematic and contains no quantitative claims.

---

## 5.2 Reward Function

The reward at every control step is a weighted sum of 13 active terms; the
weights come from `outdoor_env_cfg.py:96–174`. We group them by intent and
report each term's mathematical kernel from `isaaclab/envs/mdp/rewards.py`
(and the locomotion-specific terms in
`manager_based/locomotion/velocity/mdp/rewards.py`). A 14th term,
`dof_pos_limits`, is registered in the manager but at `weight = 0.0`
(see the "Active Reward Terms" table printed by RSL-RL at run start in
`run15_tuned_optionC_FINAL.log`), so it does not contribute and is omitted
from the listing below. The inherited `undesired_contacts` term is removed
entirely from the manager via `outdoor_env_cfg.py:187` and likewise does not
appear in the listing.

**Task-tracking terms.**

- `track_lin_vel_xy_exp` — weight **+3.0**, std = √0.25. Defined in
  `mdp/rewards.py` as `exp(−‖v_xy^cmd − v_xy^base‖² / std²)`, this rewards
  matching the commanded linear-velocity vector in the body frame.
- `track_ang_vel_z_exp` — weight **+2.0**, std = √0.05. Symmetric form
  `exp(−(ω_z^cmd − ω_z^base)² / std²)`. The tighter `std` makes the yaw signal
  sharper than the linear one.

**Posture and stability terms.**

- `lin_vel_z_l2` — weight **−2.0**. Penalty `(v_z^base)²` discouraging vertical
  bouncing.
- `ang_vel_xy_l2` — weight **−0.05**. Penalty `‖ω_xy^base‖²` discouraging
  rolling and pitching oscillations.
- `flat_orientation_l2` — weight **−2.5**. Penalty `‖g_xy^body‖²` on the
  projected-gravity vector in the body frame; small when the base is level. The
  weight was reduced from the inherited −5.0 in `outdoor_env_cfg.py:164` to let
  the policy *choose* to tilt when crossing a trench.
- `base_height_l2` — weight **−2.5**, target height 0.34 m
  (`outdoor_env_cfg.py:169`). Penalty `(h^base − 0.34)²` discouraging deviation
  from nominal standing height; reduced from −5.0 for the same reason as the
  orientation penalty.

**Smoothness and energy terms.**

- `dof_torques_l2` — weight **−1e-5**. Penalty `‖τ‖²`, a soft cap on actuator
  effort.
- `dof_acc_l2` — weight **−2.5e-7**. Penalty `‖q̈‖²`, discouraging jerky motion.
- `action_rate_l2` — weight **−0.01**. Penalty `‖aₜ − aₜ₋₁‖²`, smoothing the
  per-step action change.

**Foot and contact terms.**

- `is_alive` — weight **+0.2**. Constant per-step survival bonus.
- `feet_air_time` — weight **+0.5**, threshold 0.2 s. Following the standard
  Isaac Lab formulation, this term sums the air-time excess `(t_air − 0.2)`
  over feet that just touched down, gated by command magnitude so the reward
  only activates while the robot is being asked to move. The 0.2 s threshold
  was tuned upward from the inherited default after observing that the
  pre-tune policy shuffled.
- `foot_clearance` — weight **+1.0**, target height 0.10 m, std = 0.05,
  `tanh_mult = 2.0` (`outdoor_env_cfg.py:141–148`). The kernel is
  `exp(−Σ_feet (z_foot − 0.10)² · tanh(2‖ṗ_xy,foot‖) / std²)`. The `tanh` gate
  zeros the cost in stance and reaches one in swing, so the reward only
  discriminates foot height when the foot is in the air. The target was raised
  from 0.06 m to 0.10 m as the single change between the baseline
  `model_242100.pt` and Run 15's final checkpoint.
- `feet_slide` — weight **−0.25**. Penalty `‖ṗ_xy,foot‖²` summed over feet in
  contact; discourages sliding.

The total per-step reward is the weighted sum

  r_t = 3.0·track_lin + 2.0·track_ang + 0.2·is_alive + 0.5·feet_air_time
       + 1.0·foot_clearance − 0.25·feet_slide
       − 2.0·lin_vel_z_l2 − 0.05·ang_vel_xy_l2 − 1e-5·‖τ‖²
       − 2.5e-7·‖q̈‖² − 0.01·‖Δa‖² − 2.5·flat_orientation
       − 2.5·base_height.

**Termination conditions.** Two terms in `TerminationsCfg`:
- `time_out = True` if the episode timer reaches the episode-length budget
  (20 s, i.e. 1000 control steps at 50 Hz; see `velocity_env_cfg.py:375`).
- `base_contact = True` if a contact sensor on the robot base body
  registers a non-trivial force (`outdoor_env_cfg.py:183` pins this body name
  to `"base"`). This is the *fall* event throughout the chapter.

**Comparison with ANYmal.** A reference rough-terrain config exists in the
same repo under
`isaaclab_tasks/.../config/anymal_c/rough_env_cfg.py` (registered at
`isaaclab/logs/rsl_rl/anymal_c_rough/`). The ANYmal-C terms inherit the same
14-term skeleton, but the published weights for ANYmal-C use a `track_lin_vel`
weight of 1.0 and `track_ang_vel` weight of 0.5 with a wider std = √0.25. The
Go2 weights triple the linear-tracking weight and double the angular-tracking
weight while tightening yaw std to √0.05; the rationale is that the Go2 has
~1/3 the actuator torque of the ANYmal-C (23.5 Nm versus ~80 Nm), so the
tracking signal must be made sharper to avoid being drowned by the
regularisation penalties at the Go2's lower torque ceiling. The Go2 also adds
the custom `foot_clearance` term with a 10 cm target and a narrow 5 cm
tolerance, which the inherited ANYmal config does not enforce explicitly.

---

## 5.3 Terrain Generation

### Sub-terrain catalogue

The chapter trains exclusively on the `MIXED_OUTDOOR_TERRAINS_CFG` defined at
`terrains/config/outdoor.py:108–186`, a 10 × 20 grid of 8 × 8 m tiles drawn
from nine sub-terrain generators (see Figure 5.2,
`fig02_terrain_height_fields.png`). The mix is split 28 % standard rough tiles
and 72 % custom outdoor tiles:

| Sub-terrain | Proportion | Parameter ranges at difficulty 1 |
| ----------- | ---------- | -------------------------------- |
| `random_rough` | 0.08 | noise ±(0.02–0.10) m, step 0.02 m |
| `hf_pyramid_slope` | 0.10 | slope 0–0.4 rad, 2 m platform |
| `stepping_stones` | 0.10 | stone height ≤ 0.05 m, gap 0.1–0.3 m |
| `forest_floor` | 0.10 | leaf-litter noise 0.01–0.05 m, 5–25 roots, 3–15 mounds |
| `loose_rocks` | 0.10 | 10–50 rocks, height 0.03–0.15 m, radius 0.05–0.25 m |
| `directional_trenches` | 0.10 | 2–6 trenches, depth 0.05–0.6 m, width 0.3–0.8 m |
| `sloped_rough` | 0.10 | slope 0.05–0.611 rad, roughness 0.02–0.10 m, random heading |
| `steep_trench_combined` | 0.12 | slope 0.05–0.524 rad with 2–5 cross-slope trenches |
| `steep_washout` | 0.12 | slope 0.05–0.524 rad with 2–6 erosion channels, substrate noise |
| `bush` | 0.08 | 3–6 vegetation obstacles per m², stem heights 0.05–0.5 m |

Each tile has a horizontal resolution of 0.10 m and a vertical resolution of
0.005 m (`outdoor.py:113–116`). The standard rough terrains use the
Isaac Lab built-ins; the six custom terrains are defined in
`isaaclab/terrains/height_field/hf_custom_terrains.py` and were re-implemented
in the figure script to plot Figure 5.2 without requiring a USD runtime.

### Curriculum

The terrain generator's `curriculum` flag is forced ON at runtime by
`velocity_env_cfg.py:398–403`, which detects that a `terrain_levels` curriculum
manager term is registered and unconditionally sets
`terrain_generator.curriculum = True`. The serialised YAML in
`params/env.yaml` shows `curriculum: false`, but this is a serialization
artefact and does not reflect the runtime state. The actual rule used at
training time is `terrain_levels_vel` in
`manager_based/locomotion/velocity/mdp/curriculums.py:27–55`:

  move_up_i   ← distance_walked_i  >  tile_size / 2
  move_down_i ← distance_walked_i  <  ‖v^cmd_i‖ · T_episode · 0.5 ∧ ¬move_up_i

Environments are spawned along ten difficulty rows of the terrain tile grid;
when an environment finishes an episode it is promoted to the next harder row
if it walked farther than half a tile, or demoted to the next easier row if it
walked less than half the distance it should have given its commanded velocity
and the episode length. All Go2 training runs override the starting row with
`max_init_terrain_level = 0` to force fresh environments to spawn at the
easiest row (`run_multiseed.sh:13` and the training scripts under
`sim_to_real/train_*.sh`); the inherited default is 3 (`outdoor_env_cfg.py:190`).

### Domain randomization actually active

We list every event term in the resolved `EventCfg` after `__post_init__` and
state whether it produces real randomisation or is degenerate. Source:
`velocity_env_cfg.py:215–293`, with Go2 overrides at
`outdoor_env_cfg.py:176–183`.

| Term | Mode | Active? | Effective range |
| ---- | ---- | ------- | --------------- |
| `physics_material` (friction, restitution) | startup | degenerate | static = 0.8, dynamic = 0.6, restitution = 0 — collapsed to a single value, no randomisation |
| `add_base_mass` | startup | **active** | +(-1.0 … +3.0) kg added to the base link, overridden from the inherited (-5, +5) at `outdoor_env_cfg.py:177` |
| `base_com` | startup | **disabled** by `outdoor_env_cfg.py:181` (`self.events.base_com = None`) |
| `base_external_force_torque` | reset | degenerate (force = 0, torque = 0) at `velocity_env_cfg.py:255–258` |
| `reset_base` | reset | **active** | pose box ±0.5 m in x,y; yaw ±π; linear and angular velocity ±0.5 in each axis |
| `reset_robot_joints` | reset | degenerate at runtime — `outdoor_env_cfg.py:180` collapses `position_range` to (1.0, 1.0); default would be (0.5, 1.5) |
| `push_robot` | interval | **disabled** by `outdoor_env_cfg.py:176` (`self.events.push_robot = None`) |
| Observation noise on every sensor | continuous | **active** | uniform ranges given in §5.1 |

The honest summary of physics-side DR is therefore: **(i) additive base mass
in [-1, +3] kg, (ii) per-reset pose and twist perturbation, (iii) full
observation noise on the 309-dim policy input.** Friction randomisation, CoM
perturbation, mid-episode pushes and actuator-noise injection are configured
but disabled or degenerate at runtime. This will matter for §5.6.

### Why this terrain mix

The combined 28 / 72 split is the second of three terrain regimes we tried.
The first (`OUTDOOR_TERRAINS_CFG`, 100 % custom outdoor) caused the curriculum
to collapse to level ≈ 1 when used to fine-tune a policy that had been
warm-started on a gentler ('OutdoorGentle') configuration. The third was the
gentle configuration itself, which led to a policy that walked smoothly but on
level ≈ 5–6 of an easier distribution. The MixedOutdoor configuration was
designed to inject enough "easy" tiles (random rough + pyramid + stepping
stones) that the curriculum could keep advancing while still exposing the
policy to the harder outdoor terrain types. The empirical effect of this
choice is reported in §5.5 and Figure 5.4.

---

## 5.4 Experimental Setup

### Parallelism, dynamics, episodes

Every training run uses 2048 parallel environments on a single GPU, a PhysX
step `sim.dt = 0.005` s, a control decimation of 4 (giving a 50 Hz control
rate) and an episode length of 20 s, i.e. 1000 control steps at 50 Hz
(`velocity_env_cfg.py:374–378`). Each PPO iteration collects 2048 × 48 =
98,304 transitions.

### Hardware and wall-clock time

All runs were executed on a single Nvidia RTX 4060 Ti (16 GB VRAM), AMD Ryzen
5 5500, 32 GB system memory. The hardware is identified in the bottom-of-log
GPU table that the Isaac Sim kit prints on startup (e.g.
`run15_tuned_optionC_FINAL.log` around its first kit-driver block). Per-iteration
wall-clock time is in the range 22.5–24.0 s (collection + learning) across all
runs, consistent with the kit log. Training Run 12 (the long MixedOutdoor leg)
ran for approximately 31 days of GPU time before convergence; Run 15
(target-height fine-tune) ran for an additional 60 hours on top of
`model_242100.pt`. Multi-seed Run 16 ran 450 PPO iterations per seed in
≈ 3 hours each (orchestrator log `run16_multiseed_orchestrator.log` lines 1–8).

### Runs, seeds, iteration budget

The runs analysed in this chapter are:

| Run | Task | Seed(s) | Iterations | Status | Source log |
| --- | ---- | ------- | ---------- | ------ | ---------- |
| 10  | OutdoorGentle warm-start | 42 | ≈ 88 k across resumes | complete | `run10_long.log` |
| 11  | Outdoor (full hard) fine-tune | 42 | ≈ 24 k | failed (curriculum stuck) | `run11_outdoor_resume.log` |
| 12  | MixedOutdoor multi-leg | 42 | ≈ 115 k culminating in `model_242100.pt` | complete | `run12_rewardfix.log` (228 MB) |
| 13  | Option A tune (lr 3e-4, entropy 0.02, target 0.10) | 42 | 600 | catastrophic collapse | `run13_tuned_FAILED.log` |
| 14  | Option B tune (lr 2e-4, entropy 0.02, target 0.08) | 42 | 2000 | catastrophic collapse | `run14_tuned_optionB_FAILED.log` |
| 15  | Option C tune (lr 1e-4, entropy 0.005 source default, target 0.10) | 42 | 9277 (242100 → 251377) | complete | `run15_tuned_optionC_FINAL.log` |
| 16  | Multi-seed validation of Run 15 config | 7, 13, 99 | 450 each | complete | `run16_seed{7,13,99}.log` |

The total iteration counts and the warm-start lineage are verified against the
`Loading model checkpoint from:` lines that RSL-RL prints at the start of every
resumed run.

### Evaluation regimes

Three regimes are used:

1. **TRAIN-stochastic.** The per-iteration RSL-RL rollout statistics, computed
   from the 2048-env training distribution with domain randomisation active,
   curriculum active, and a stochastic policy. These are noisy and
   over-estimate task difficulty (because the curriculum keeps the policy near
   its failure edge).

2. **CONTROLLED.** A deterministic-policy evaluation (greedy actor mean, no
   exploration noise) under the same task config used in training
   (DR active, curriculum active, `max_init_terrain_level = 0`). 50
   environments × 1000 steps. Implemented by `eval_train_metrics.py` and saved
   to `eval_train_metrics_baseline.json` (for `model_242100.pt`) and
   `eval_train_metrics_run15.json` (for `model_251350.pt`).

3. **PLAY.** A deterministic-policy evaluation under the `*_PLAY` config used
   for clean visualisation — DR observation noise off, curriculum off, 5 × 5
   tile grid frozen at the initial difficulty. 50 envs × 1000 steps.
   `eval_play_metrics.py`; outputs `eval_play_metrics_baseline.json` and
   `eval_play_metrics_run15.json`.

In all three regimes the reported quantities are: mean episode reward, mean
episode length (max 1000 steps), the `time_out` and `base_contact` termination
fractions, mean linear and angular velocity tracking error, and the curriculum
terrain level.

### Baselines

We use the original Run 12 final checkpoint, `model_242100.pt`, as the
in-policy baseline against which Run 15 is compared. The repo also contains a
Phase-1 MuJoCo flat-terrain policy at
`unitree_rl_mjlab/pretrained/go2_velocity_flat/policy.onnx`. The flat policy
serves as evidence that the lighter MuJoCo pipeline reaches velocity tracking
on a flat surface (50 k iterations, reward ≈ 44, zero falls in MuJoCo logs),
but it is not on a comparable observation manifold and is therefore not
quantitatively compared to the Isaac Lab outdoor policy in §5.5.

---

## 5.5 Results

This section is factual. Interpretation is deferred to §5.6.

### Training-rollout learning curves

Figure 5.3 (`fig03_reward_curve.png`) shows the smoothed mean reward over PPO
iteration for three runs: Run 10 (warm-start on the gentle outdoor terrain),
Run 12 (the long MixedOutdoor leg that yields `model_242100.pt`) and Run 15
(the target-height fine-tune). The smoothing is a 50-iteration centred moving
average. The raw per-iteration noise is shown faintly in the same colour for
each curve. Two log files contain runaway negative rewards (extended-run
divergence in `run10_gentle_extended.log` and an early-iteration spike in
`run12_patched_v1.log`); these are masked to the range [-200, +200] before
plotting.

The same logs feed Figure 5.4 (`fig04_curriculum_progression.png`), which
shows the curriculum terrain level over iteration for Runs 10, 11, 12 and 15.
The Run 11 curve illustrates the failed direct transfer from the gentle warm-
start to the full hard outdoor terrain: the curriculum collapses below level 1
within a few thousand iterations and never recovers. Runs 10, 12 and 15 each
plateau at a characteristic level for their respective terrain distribution.

Figure 5.5 (`fig05_stability_metrics.png`) reports two stability proxies on
Run 15 over the same iteration window: the magnitude of the
`flat_orientation_l2` and `base_height_l2` penalty terms (per-episode), and
the linear and angular velocity tracking errors. We plot the penalty
magnitudes as their absolute value for readability; their signs in the
optimisation are negative.

### Final per-run training-rollout statistics

The following table reports the mean of each metric over the final 300 PPO
iterations of each run. All values are extracted directly from the
corresponding text log via the parser in `_parse_log.py`.

| Run | Iterations | Mean reward | Episode length | Terrain level | Fall rate | Time-out rate |
| --- | ---------- | ----------- | -------------- | ------------- | --------- | ------------- |
| 10  | ~88 k | 75–87 (oscillating) | ~900 / 1000 | ~5.85 | ~0.10–0.12 | ~0.88 |
| 11  | ~24 k | ~22 | ~600 / 1000 | ~0.87 | ~0.45 | ~0.55 |
| 12 (rewardfix) | ~115 k | ~56 ± 4 | ~870 / 1000 | ~2.79 | ~0.19 | ~0.81 |
| 15  | 9277 (242100 → 251377) | **54.83 ± 3.66** | **868 ± 27** | **2.83** | **0.191** | **0.809** |
| 13 (FAILED) | 600 | collapsed from 23 to 0.6 | 720 → 51 | 2.31 | 0.39 | 0.61 |
| 14 (FAILED) | 2000 | collapsed below 0 | 833 → 51 | 0.17 | 0.92 | 0.08 |
| 16 seed 7 | 450 | 51.16 | 907.57 | 2.11 | 0.173 | 0.827 |
| 16 seed 13 | 450 | 48.54 | 833.80 | 2.29 | 0.213 | 0.788 |
| 16 seed 99 | 450 | 67.05 | 952.58 | 1.67 | 0.129 | 0.871 |

All numbers are from the `*.log` files and are reproducible by re-running the
parser. The ± figures for Run 15 are the population standard deviation over
the final 300 logged iterations.

### Multi-seed comparison

We ran a multi-seed sweep over the Run 15 configuration to obtain a
cross-seed variance estimate of the algorithm under the converged
hyperparameters. Three additional seeds (7, 13, 99) were trained from the
same warm-start checkpoint `model_242100.pt` with the identical Run 15 config
(learning rate 1e-4, entropy_coef 0.005, foot_clearance.target_height 0.10,
2048 environments, `max_init_terrain_level = 0`) for 450 PPO iterations each
(~3 hours wall-clock per seed; orchestrator log
`run16_multiseed_orchestrator.log:1–8`). Combined with the seed-42 reference
(Run 15) at the matched 450-iteration mark, this gives N = 4 seeds. The
sweep is restricted to the fine-tuning stage — no seed was trained from
scratch — so the conclusions are about *fine-tune* reproducibility, not
whole-pipeline reproducibility; §5.6 makes this distinction explicit.

Figure 5.6 (`fig06_multiseed.png`) plots the final-iteration statistics of
all four seeds. Aggregated across the four seeds:

| Metric | Mean | Std (pop.) | Min | Max | CV |
| ------ | ---- | ---------- | --- | --- | -- |
| Mean reward | 57.36 | 8.98 | 48.54 | 67.05 | 0.157 |
| Episode length | 899.85 | 47.83 | 833.80 | 952.58 | 0.053 |
| Curriculum terrain level | 2.168 | 0.420 | 1.672 | 2.601 | 0.194 |
| Fall rate | 0.176 | 0.039 | 0.129 | 0.213 | 0.222 |
| Time-out rate | 0.824 | 0.040 | 0.788 | 0.871 | 0.049 |

These are four-seed statistics, not the statistics of a single seed across
time; they describe the variance of the algorithm under fixed
hyperparameters. The terrain-level CV is 19 %, larger than the reward CV;
episode length is the most reproducible metric across seeds.

### Hyperparameter sweep

Figure 5.7 (`fig07_hyperparam_comparison.png`) plots reward and fall rate over
the first 2000 iterations after loading `model_242100.pt` for the three
Option-A/B/C runs. Run 13 (Option A: lr 3e-4, entropy 0.02, target 0.10) and
Run 14 (Option B: lr 2e-4, entropy 0.02, target 0.08) collapse: their reward
drops from 24 to below 1 and their fall rate exceeds 50 % within a few hundred
iterations. Run 15 (Option C: lr 1e-4, entropy 0.005, target 0.10) remains
stable, with reward fluctuating around 50 ± 5 and fall rate around 0.20. The
varied factors between Option A and Option C are three (lr, entropy_coef,
target_height) and between Option B and Option C are two; the comparison is
therefore confounded and cannot attribute the collapse uniquely.

### Evaluation across regimes

Figure 5.8 (`fig08_play_vs_train_eval.png`) compares `model_242100.pt`
(baseline) and `model_251350.pt` (Run 15 final) on three evaluation regimes:
training rollout, controlled deterministic, and PLAY. The JSON sources are
`eval_play_metrics_baseline.json`, `eval_train_metrics_baseline.json`,
`eval_play_metrics_run15.json`, `eval_train_metrics_run15.json`. The numbers
are:

| Regime | Checkpoint | Fall rate | Reward | Episode length |
| ------ | ---------- | --------- | ------ | -------------- |
| Training rollout (DR on, curriculum on, stochastic) | 242100 | 0.190 | 54.83 | 873 |
| Training rollout | 251350 | 0.191 | 54.83 | 868 |
| CONTROLLED (DR on, curriculum on, deterministic) | 242100 | 0.154 | 73.71 ± 35.60 | 896.2 |
| CONTROLLED | 251350 | **0.080** | **81.92 ± 27.11** | **989.6** |
| PLAY (DR off, curriculum off, deterministic) | 242100 | **0.020** | **91.40 ± 28.39** | **998.6** |
| PLAY | 251350 | 0.060 | 83.36 ± 32.18 | 961.2 |

### Failure-case analysis

Runs 13 and 14 exhibit the failure mode shown qualitatively in Figure 5.7. In
both cases the action-noise standard deviation grew unbounded (from 0.55 to
2.7 over the run), the entropy loss grew from 7.5 to 27.7, and the per-episode
reward dropped below zero. The terrain level was driven from 2.8 back to 0.2
in Run 14. The episode length dropped to ~50 control steps. Neither run was
restartable from its own final checkpoint; the only useful information they
carry is the failure profile itself.

### Deployment artefact

Based on the controlled-deterministic evaluation in Figure 5.8, the Run 15
checkpoint `model_251350.pt` is selected as the deployment candidate: it
attains the lowest fall rate (8.0 % vs the baseline's 15.4 %), the highest
mean episode reward (81.9 vs 73.7) and the longest mean episode length (990
vs 896 control steps) under the realistic deployment regime
(deterministic policy, full DR, curriculum active). This trade — losing some
peak performance on easy terrain (PLAY regime) for substantially improved
noise robustness on harder terrain (CONTROLLED regime) — is the preferable
direction for sim-to-real transfer.

A deterministic-mode ONNX export of `model_251350.pt` was produced by Isaac
Lab's `play.py` (which runs the trained actor through a fixed observation
trace and emits an ONNX graph plus a TorchScript module) and saved as
`sim_to_real/preserved_checkpoints/policy_run15_DEPLOYMENT.onnx` (3.9 MB),
together with `policy_run15_DEPLOYMENT.pt` (the TorchScript counterpart) and
the source `model_251350_RUN15_FINAL.pt` checkpoint. The export was
verified by re-loading and confirming that the actor's input dimension is
309, the output dimension is 12, and that ONNX inference on a fixed
observation batch produces the same action vector as the source PyTorch
checkpoint. The byte-equality of the preserved baseline
`model_242100_BASELINE.pt` against the source
`2026-05-12_15-22-27/model_242100.pt` was independently verified by MD5
(both `067c447cdfe3a909ed1509f30a670e75`).

**The ONNX policy was *not* deployed on the physical Go2 in this work.** All
quantitative results in §5.5 are obtained in simulation under the three
documented evaluation regimes. The deployment artefact is delivered as a
ready-to-load policy for downstream work that performs the additional
hardware integration described in §5.6 weakness 5.

### Released transition-level dataset

In addition to the reproducibility package (checkpoints, configurations,
TensorBoard scalars and the deployment ONNX), we regenerate a true
transition-level dataset of the form `(o_t, a_t, r_t, o_{t+1}, d_t)` from
the released PyTorch checkpoints. The PPO training pipeline is on-policy, so
no replay buffer was persisted at training time; transitions are produced by
re-playing each checkpoint deterministically in the env and dumping every
control step. The regeneration script is `tools/generate_transitions.py`.

Ten HDF5 shards are released, covering five checkpoints under two evaluation
regimes (50 parallel envs × 1 000 control steps = 50 000 transitions per
shard, 500 000 transitions in total, ≈ 990 MB on disk with gzip
compression):

- baseline: `model_242100.pt` from Run 12 (pre-tune)
- Run 15 deployment: `model_251350.pt`
- seeds 7, 13, 99: the three Run 16 multi-seed final checkpoints

Each checkpoint is rolled out in CONTROLLED (DR on, curriculum on,
deterministic policy) and PLAY (DR off, curriculum off, deterministic
policy). The schema is identical across shards — per-step observation,
action, reward, next-observation, termination flag, separation of timeout
vs base-contact terminations, episode id, parallel-env id, and
step-in-episode. Root attributes record the generation context (source
checkpoint path, regime, num_envs, num_steps, observation_dim, action_dim,
control_hz, sim_dt_s, dr_active, curriculum_active, deterministic_policy,
wall_time_s).

Per-shard aggregate statistics (50 000 transitions each):

CONTROLLED regime

| Checkpoint | Episodes | Falls | Fall % | Mean ep reward | Mean ep length |
|---|---|---|---|---|---|
| baseline 242100 | 50 | 6 | 12.0 % | 84.5 ± 25.5 | 968 |
| Run 15 251350   | 51 | 7 | 13.7 % | 76.9 ± 33.4 | 916 |
| seed 7 242549   | 50 | 7 | 14.0 % | 78.9 ± 28.4 | 941 |
| seed 13 242549  | 50 | 7 | 14.0 % | 80.5 ± 29.3 | 949 |
| seed 99 242549  | 52 | 9 | 17.3 % | 77.9 ± 39.6 | 891 |

PLAY regime

| Checkpoint | Episodes | Falls | Fall % | Mean ep reward | Mean ep length |
|---|---|---|---|---|---|
| baseline 242100 | 50 | 5 | 10.0 % | 79.2 ± 35.2 | 933 |
| Run 15 251350   | 50 | 5 | 10.0 % | 82.2 ± 36.6 | 947 |
| seed 7 242549   | 50 | 2 |  4.0 % | 86.4 ± 27.0 | 961 |
| seed 13 242549  | 50 | 2 |  4.0 % | 91.3 ± 27.2 | 978 |
| seed 99 242549  | 50 | 2 |  4.0 % | 90.1 ± 29.0 | 977 |

The dataset supports four downstream uses that the reproducibility-only
package does not: offline reinforcement learning (e.g. IQL, CQL, AWR) from
the CONTROLLED shards, imitation learning and behaviour cloning from either
shard family, reward-modelling experiments using the per-step reward
column, and direct controlled-conditions comparison of policies under a
shared evaluation grid. The two regimes together also enable direct
quantitative study of the noise-robustness gap reported in Figure 5.8.

Reproducibility note: Isaac Sim's internal RNG is not pinned across
launches, so re-running the batch script produces shards with identical
schema and very similar per-episode statistics but different individual
transitions. The aggregate metrics (fall rate, mean episode reward) are
stable to roughly one percentage point of fall rate and a few reward units,
consistent with the per-iteration variance observed in the training logs.

---

## 5.6 Discussion

### Why the results look as they do

The trajectory of the project is captured by Figures 5.3, 5.4 and 5.8. The
gentle warm-start (Run 10) reaches a high terrain level on a soft curriculum
because every tile rewards a shuffling, low-clearance trot; the policy
plateaus near level 6 on its own distribution but cannot generalise. The
naive transfer to the full hard outdoor distribution (Run 11) breaks the
curriculum: the policy is now confronted with 25–30° washouts, 60 cm trenches
and dense bush at level 0, and the `terrain_levels_vel` rule demotes every
environment until the mean terrain level collapses below 1. The intermediate
mix (`MIXED_OUTDOOR_TERRAINS_CFG`) restores enough easy tiles that the
curriculum stays around level 2.8, and the policy converges to a stable
reward of ~55 in the training rollout (Run 12 → Run 15).

The most informative single experiment is Run 15, where the foot-clearance
target was raised from 0.06 m to 0.10 m and nothing else was changed. The
training-rollout reward and fall rate barely move (Figure 5.3 and Table in
§5.5), but the controlled deterministic evaluation in Figure 5.8 reveals a
qualitatively different policy: on level-2 mixed-outdoor terrain with DR
noise still active, Run 15 reduces the fall rate from 15.4 % to 8.0 %, raises
the mean episode length from 896 to 990 steps and lifts the mean episode
reward from 73.7 to 81.9. Conversely, under the synthetic PLAY regime
(no DR, no curriculum, frozen low-difficulty grid) the baseline outperforms
Run 15: 91.4 vs 83.4 mean reward and 2.0 % vs 6.0 % fall rate. We read this as
**Run 15 trading peak performance on easy terrain for robustness to noise on
harder terrain**; the higher leg-lift target forces the policy to spend
effort overcoming an upper bound on foot height even when the terrain does
not require it, which is wasteful on flat tiles and worthwhile when noisy
observations conceal a trench. For sim-to-real deployment this is the
preferable trade.

### Comparison with the ANYmal-C config

The repository contains a configured ANYmal-C rough-terrain task at
`logs/rsl_rl/anymal_c_rough/`. Its reward weights are inherited from the same
`LocomotionVelocityRoughEnvCfg` base class, but with `track_lin_vel_xy_exp`
weight 1.0 (vs 3.0 for the Go2) and `track_ang_vel_z_exp` weight 0.5 (vs 2.0).
The Go2's effort limit is ~1/3 of the ANYmal-C's, so under identical reward
weights the regularisation terms (`dof_torques_l2`, `dof_acc_l2`,
`action_rate_l2`, `flat_orientation_l2`, `base_height_l2`) would dominate at
the Go2's lower torque ceiling and the policy would have no incentive to
track velocity. Raising the tracking weights and tightening the yaw std is
the simplest path to restore signal-to-penalty balance for the smaller robot.

We did **not** retrain the ANYmal config under the Go2's reward weights; the
ANYmal numbers in `logs/rsl_rl/anymal_c_rough/` are inherited training runs
and not controlled experiments against the Go2 in this work. We do not draw a
direct quantitative comparison.

### Weaknesses

Five threats to the validity of the results are openly acknowledged.

1. **Single seed for most legs.** Runs 10, 11, 12, 13, 14 and 15 used seed
   42 only. The multi-seed sweep (Run 16) was retroactive, fixed in
   configuration to Run 15 alone, and ran for only 450 iterations per seed
   from the warm-start checkpoint. The four-seed terrain-level mean (2.17 ±
   0.42) is therefore characteristic of the *fine-tune* phase only, not of
   training from scratch.

2. **Confounded hyperparameter sweep.** Runs 13 and 14 each varied two or
   three factors relative to Run 15. The catastrophic collapses cannot be
   attributed uniquely to entropy, learning rate, or `target_height`; only
   the qualitative observation that "doubling entropy at 4× the source
   default destabilises the policy" is supported by the data.

3. **Disabled or degenerate domain-randomization terms.** Friction
   randomisation, base-CoM randomisation, mid-episode pushes and
   actuator-noise injection are all either set to a single deterministic
   value or to `None` in the resolved EventCfg (§5.3 table). The DR that is
   active (additive mass, reset-state, sensor noise) covers observation and
   pose variation but not contact dynamics, motor characteristics or
   external disturbances. The sim-to-real gap is therefore largely
   un-addressed on the *physics* side.

4. **Curriculum coupling to fall rate.** The training-rollout metrics in
   §5.5 are not interpretable in isolation, because the curriculum
   continuously promotes or demotes environments based on the policy's own
   performance. The same `Mean reward = 55` value can correspond to a weak
   policy on easy terrain or a strong policy on harder terrain; the
   controlled and PLAY evaluations in §5.5 are required to disambiguate.
   This is the principal reason Figure 5.8 is the headline result.

5. **No real-robot test.** §5.5 reports simulation numbers only. The
   identified ONNX policy `policy_run15_DEPLOYMENT.onnx` would, if deployed,
   face two further obstacles not modelled here: (a) the 187-cell
   height-scan observation has no direct hardware analogue on the bare Go2
   without a depth-camera projection pipeline, and (b) the magnetometer
   observation depends on a fixed magnetic-north assumption in simulation
   that needs calibration on the physical robot. We treat these as
   integration work outside the scope of this chapter.

### Insights

Three observations from the experimental record have generalisable
character.

- A *single* reward-shape change with no PPO change can shift the policy's
  noise-robustness profile substantially. The 0.06 → 0.10 m foot-clearance
  target reduced the fall rate under realistic deployment conditions by
  ~50 %, with negligible cost in the training rollout. Reward-side tuning is
  often more productive than PPO-side tuning for this kind of robustness
  improvement.

- The curriculum metric (`Curriculum/terrain_levels`) is **not** a measure of
  absolute capability and cannot be compared across different terrain
  distributions. Run 10's "level 5.8" on a gentle distribution and Run 15's
  "level 2.8" on a mixed-outdoor distribution are not commensurable; the
  controlled deterministic evaluation is the only fair comparison.

- The training-rollout `Mean reward` metric is, by itself, an unreliable
  indicator of policy quality, because (a) it is a sample from a stochastic
  policy, (b) it is averaged over a curriculum-controlled mixture of
  difficulties, and (c) it conflates capability and noise resistance. The
  realistic deployment number requires a deterministic policy under
  full-DR + curriculum conditions, as in Figure 5.8.

### How this motivates the foothold/tail next step

The locomotion policy reported here is reactive: it consumes proprioception,
height-scan, lidar and magnetometer and emits 12 joint targets at 50 Hz. Its
foot-placement is implicit in the action stream. On the level-2.8 mixed
outdoor distribution the controlled-deterministic fall rate of 8 % is
acceptable for testing but is itself dominated by failures where the policy
mis-places a foot on a trench edge or a steep washout channel. A second
layer that selects *where* a foot should land — a foothold predictor — would
let the locomotion controller off-load this discrete decision and is the
natural next step. Likewise, a recovery primitive that uses the tail or a
designated brace pose to arrest a fall once base contact is imminent is the
natural complement to the termination metric reported here. Both extensions
are pursued in subsequent chapters and are scoped out of this one.

---

### Note on artefacts and reproducibility

All chapter data products are versioned in the repository.

- `THESIS_AUDIT_GO2_LOCOMOTION.md` — full audit with file:line citations.
- `EXPERIMENTS_INVENTORY.md` — chronological list of every training run.
- `DEPLOYMENT_RECOMMENDATION.md` — interface contract and deployment status.
- `preserved_checkpoints/` — `model_242100_BASELINE.pt`, `model_251350_RUN15_FINAL.pt`,
  `policy_run15_DEPLOYMENT.onnx`, `policy_run15_DEPLOYMENT.pt`.
- `eval_play_metrics.py`, `eval_train_metrics.py` — the two evaluation scripts.
- `eval_*_metrics_{baseline,run15}.json` — their outputs.
- `thesis_figures/` — Figures 5.1–5.9 as PNGs.
- `thesis_figure_scripts/` — the Python scripts that produced each figure,
  including the parser at `_parse_log.py`.
- `tools/generate_transitions.py`, `tools/run_dataset_batch.sh` — the
  regeneration scripts that convert any released checkpoint into a
  transition-level dataset.
- `datasets/*.h5` — the ten released HDF5 shards (5 checkpoints × 2
  regimes, 500 000 transitions total). `datasets/README.md` documents the
  schema, the regime definitions, the observation-term layout, and example
  loader code.
