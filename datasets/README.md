# Go2 Outdoor Locomotion — Transition-Level Dataset

Per-step transition data `(obs, action, reward, next_obs, done)` regenerated
from the trained PPO policies of this project. Suitable for offline RL,
imitation learning, behaviour cloning and reward-modelling experiments.

The dataset is **regenerated**, not original. The original PPO release shipped
only checkpoints + TensorBoard scalars + configs (a reproducibility package).
Transition tuples are reproduced from any released checkpoint by playing it
deterministically in the env and dumping every step. The script that does this
is `tools/generate_transitions.py`.

## Shards

10 HDF5 shards: five checkpoints × two evaluation regimes, 50 000 transitions
each (50 parallel envs × 1 000 control steps at 50 Hz).

### CONTROLLED regime (DR on, curriculum on, deterministic policy)

| Shard | Source `.pt` checkpoint | Episodes | Falls | Time-outs | Fall % | Mean ep reward | Mean ep length |
|---|---|---|---|---|---|---|---|
| `baseline_242100_controlled.h5` | `2026-05-12_15-22-27/model_242100.pt` | 50 | 6 | 44 | 12.0 % | 84.50 ± 25.48 | 968 |
| `model_251350_controlled.h5`    | `2026-06-14_…SUCCESS_run15_optionC/model_251350.pt` | 51 | 7 | 44 | 13.7 % | 76.87 ± 33.35 | 916 |
| `seed7_242549_controlled.h5`    | `2026-06-16_15-57-54/model_242549.pt` | 50 | 7 | 43 | 14.0 % | 78.89 ± 28.38 | 941 |
| `seed13_242549_controlled.h5`   | `2026-06-16_19-01-12/model_242549.pt` | 50 | 7 | 43 | 14.0 % | 80.48 ± 29.31 | 949 |
| `seed99_242549_controlled.h5`   | `2026-06-16_22-05-30/model_242549.pt` | 52 | 9 | 43 | 17.3 % | 77.85 ± 39.61 | 891 |

### PLAY regime (DR off, curriculum off, deterministic policy)

| Shard | Source `.pt` checkpoint | Episodes | Falls | Time-outs | Fall % | Mean ep reward | Mean ep length |
|---|---|---|---|---|---|---|---|
| `baseline_242100_play.h5` | `2026-05-12_15-22-27/model_242100.pt` | 50 | 5 | 45 | 10.0 % | 79.24 ± 35.21 | 933 |
| `model_251350_play.h5`    | `2026-06-14_…SUCCESS_run15_optionC/model_251350.pt` | 50 | 5 | 45 | 10.0 % | 82.21 ± 36.58 | 947 |
| `seed7_242549_play.h5`    | `2026-06-16_15-57-54/model_242549.pt` | 50 | 2 | 48 |  4.0 % | 86.43 ± 26.95 | 961 |
| `seed13_242549_play.h5`   | `2026-06-16_19-01-12/model_242549.pt` | 50 | 2 | 48 |  4.0 % | 91.29 ± 27.24 | 978 |
| `seed99_242549_play.h5`   | `2026-06-16_22-05-30/model_242549.pt` | 50 | 2 | 48 |  4.0 % | 90.09 ± 29.03 | 977 |

Totals: **500 000 transitions across 10 shards, ≈ 990 MB on disk** (gzip-compressed
HDF5).

## Checkpoint provenance

All five source checkpoints are PyTorch `.pt` files containing
`model_state_dict`, `optimizer_state_dict`, `iter` and `infos`, with a
shared 309-dim observation interface and 12-dim action interface.

| Label | Run | Seed | Role |
|---|---|---|---|
| baseline | Run 12 final leg (`rewardfix`) | 42 | pre-tune baseline; the warm-start for Runs 13–16 |
| run15 final (251350) | Run 15 (Option C: foot_clearance.target_height = 0.10) | 42 | deployment-recommended checkpoint |
| seed 7 (242549)  | Run 16 multi-seed | 7  | cross-seed reproducibility |
| seed 13 (242549) | Run 16 multi-seed | 13 | cross-seed reproducibility |
| seed 99 (242549) | Run 16 multi-seed | 99 | cross-seed reproducibility |

## HDF5 schema (identical across shards)

```
/obs           (50000, 309)  float32   observation at step t
/action        (50000,  12)  float32   action emitted by the policy at step t
/reward        (50000,)      float32   scalar reward returned by step t
/next_obs      (50000, 309)  float32   observation at step t+1
/done          (50000,)      bool      episode termination flag at step t
/time_out      (50000,)      bool      True iff termination was a time-out (else fall)
/episode_id    (50000,)      int32     monotonic episode index across the 50 envs
/env_id        (50000,)      int32     index of the parallel env in [0, 50)
/step_in_ep    (50000,)      int32     0-indexed step counter within the episode
```

Root attributes per shard:

```
checkpoint, regime, task, num_envs, num_steps, total_transitions,
observation_dim, action_dim, control_hz, sim_dt_s, decimation,
dr_active, curriculum_active, deterministic_policy, wall_time_s,
generated_by
```

## Observation breakdown (309 dims)

Order matches `ObservationsCfg.PolicyCfg` in
`isaaclab_tasks/.../velocity_env_cfg.py:178–211`.

| Index range | Term | Dim |
|---|---|---|
|   0:3   | `base_lin_vel`        |   3 |
|   3:6   | `base_ang_vel`        |   3 |
|   6:9   | `projected_gravity`   |   3 |
|   9:12  | `velocity_commands`   |   3 |
|  12:24  | `joint_pos`           |  12 |
|  24:36  | `joint_vel`           |  12 |
|  36:48  | `actions (previous)`  |  12 |
|  48:235 | `height_scan`         | 187 |
| 235:238 | `magnetometer`        |   3 |
| 238:309 | `lidar_scan`          |  71 |

## Reading the dataset

```python
import h5py, numpy as np
with h5py.File("model_251350_controlled.h5", "r") as f:
    obs       = f["obs"][...]         # (50000, 309)
    actions   = f["action"][...]      # (50000, 12)
    rewards   = f["reward"][...]      # (50000,)
    next_obs  = f["next_obs"][...]    # (50000, 309)
    done      = f["done"][...]        # (50000,)
    ep_id     = f["episode_id"][...]  # (50000,)
    # iterate completed episodes
    for e in np.unique(ep_id[done]):
        mask = ep_id == e
        ep_obs    = obs[mask]
        ep_act    = actions[mask]
        ep_reward = rewards[mask].sum()
```

To stack multiple shards into one offline-RL replay buffer, simply concatenate
the arrays after offsetting `episode_id` by the previous shard's max.

## Regenerating or extending the dataset

```
python tools/generate_transitions.py <checkpoint.pt> \
        --regime {controlled|play} \
        --num-envs 50 \
        --steps 1000 \
        --output datasets/<name>.h5
```

The batch script `tools/run_dataset_batch.sh` reproduces all ten shards above
end-to-end in ≈ 40 minutes on a single GPU.

## Notes on reproducibility

These shards are regenerated by re-running each checkpoint in Isaac Sim with a
deterministic policy. Isaac Sim itself uses an internal RNG seed that is not
fixed across launches, so re-running `tools/run_dataset_batch.sh` will produce
files with identical schema and very similar per-episode statistics but
different individual transitions. The aggregate metrics (mean episode reward,
mean episode length, fall rate) are stable to within roughly 1 percentage
point of fall rate and a few units of reward, consistent with the
per-iteration variance observed in the training logs.

## Provenance

- Simulator: Isaac Sim 5.1 + PhysX 5 (Isaac Lab on top of it).
- Algorithm: PPO (RSL-RL), `params/agent.yaml` of each source run dir.
- Robot: Unitree Go2 (`UNITREE_GO2_CFG` in `isaaclab_assets/robots/unitree.py`).
- Terrain: `MIXED_OUTDOOR_TERRAINS_CFG` in
  `isaaclab/terrains/config/outdoor.py:108`.
- Reward function: 13 active weighted terms, see Chapter 5.2 of the thesis.
- Domain randomisation active in the CONTROLLED files:
  - additive base mass uniformly in [-1, +3] kg (per-env, at startup),
  - per-reset pose randomisation in a ±0.5 m / ±π yaw box and ±0.5 on every
    velocity component,
  - additive uniform observation noise on every sensor term.

## Citation

If this dataset is used in published work, please cite the thesis and the
release tag of the source checkpoint.
