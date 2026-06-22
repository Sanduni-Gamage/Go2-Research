# Isaac Lab overlay — Go2 outdoor locomotion contribution

This directory contains every file that constitutes the **methodological
contribution** of this work on top of upstream Isaac Lab. The contribution
lives inside Isaac Lab's source tree (custom sub-terrains, custom sensors,
custom velocity-task env configs and reward terms), so this folder mirrors
the Isaac Lab path layout exactly. Drop the contents of `source/` and
`scripts/` into a fresh Isaac Lab clone at the same paths and the
`Isaac-Velocity-OutdoorGentle-/Outdoor-/MixedOutdoor-Unitree-Go2-v0`
tasks will register and train.

## Upstream base

The overlay was derived against:

```
Repository : https://github.com/isaac-sim/IsaacLab
Commit     : bde0bcaa1f  (2025-12-17)
Title      : Adds support for validating replay success using the
             task's termination success.
```

Isaac Sim version that ships compatible PhysX/USD libraries: **5.1**.

## What is inside

```
isaaclab_overlay/
├── README.md                — this file
├── 00_combined.patch        — `git diff` of the ten modified files vs upstream
├── apply_overlay.sh         — script that copies / patches a target IsaacLab clone
├── scripts/                 — top-level training and demo scripts
│   ├── train_outdoor_anymal_c.sh
│   └── tutorials/04_sensors/run_stereo_camera.py
└── source/                  — mirrors IsaacLab/source/
    ├── isaaclab/isaaclab/
    │   ├── envs/mdp/observations.py                          (M)
    │   ├── sensors/__init__.py                                (M)
    │   ├── sensors/magnetometer/                              (NEW custom sensor)
    │   ├── sensors/stereo_camera/                             (NEW custom sensor)
    │   ├── terrains/config/__init__.py                        (M)
    │   ├── terrains/config/outdoor.py                         (NEW)
    │   ├── terrains/height_field/__init__.py                  (M)
    │   ├── terrains/height_field/hf_custom_terrains.py        (NEW; 7 outdoor terrains)
    │   └── terrains/height_field/hf_custom_terrains_cfg.py    (NEW)
    └── isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/velocity/
        ├── velocity_env_cfg.py                                (M; magnetometer + lidar + stereo)
        ├── mdp/rewards.py                                     (M; foot_clearance et al.)
        ├── modules/__init__.py                                (NEW)
        ├── modules/pointnet_actor_critic.py                   (NEW)
        ├── config/anymal_c/__init__.py                        (M; outdoor task registration)
        ├── config/anymal_c/outdoor_env_cfg.py                 (NEW)
        ├── config/anymal_c/agents/rsl_rl_ppo_cfg.py           (M)
        ├── config/go2/__init__.py                             (M; outdoor task registration)
        ├── config/go2/outdoor_env_cfg.py                      (NEW; UnitreeGo2Outdoor* configs)
        └── config/go2/agents/rsl_rl_ppo_cfg.py                (M; UnitreeGo2OutdoorPPORunnerCfg)
```

Legend: `(NEW)` = file did not exist upstream;  `(M)` = file existed upstream
and was modified.

## How to apply (two equivalent paths)

### Path A — overlay copy (easiest)

```bash
export ISAACLAB_ROOT=/path/to/your/IsaacLab    # the target clone
bash isaaclab_overlay/apply_overlay.sh "$ISAACLAB_ROOT"
```

The script rsyncs `source/` and `scripts/` from this overlay into the target
tree. It does **not** check the upstream commit hash — if your IsaacLab is
on a different commit than `bde0bcaa1f`, modified files may differ from
what you expect; in that case use Path B.

### Path B — patch + new-file copy (safer if upstream has drifted)

```bash
cd /path/to/your/IsaacLab
git checkout bde0bcaa1f             # or the closest commit in your history
git apply /path/to/isaaclab_overlay/00_combined.patch
# Now copy only the NEW files (the patch does not include them):
rsync -av \
    /path/to/isaaclab_overlay/source/isaaclab/isaaclab/sensors/magnetometer/ \
    source/isaaclab/isaaclab/sensors/magnetometer/
rsync -av \
    /path/to/isaaclab_overlay/source/isaaclab/isaaclab/sensors/stereo_camera/ \
    source/isaaclab/isaaclab/sensors/stereo_camera/
rsync -av \
    /path/to/isaaclab_overlay/source/isaaclab/isaaclab/terrains/config/outdoor.py \
    source/isaaclab/isaaclab/terrains/config/
rsync -av \
    /path/to/isaaclab_overlay/source/isaaclab/isaaclab/terrains/height_field/hf_custom_terrains*.py \
    source/isaaclab/isaaclab/terrains/height_field/
rsync -av \
    /path/to/isaaclab_overlay/source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/velocity/config/{anymal_c,go2}/outdoor_env_cfg.py \
    source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/velocity/config/<robot>/
rsync -av \
    /path/to/isaaclab_overlay/source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/velocity/modules/ \
    source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/velocity/modules/
```

## Verifying the overlay applied

After applying:

```bash
cd /path/to/IsaacLab
python -c "
import gymnasium as gym
import isaaclab_tasks  # noqa
for t in [
    'Isaac-Velocity-OutdoorGentle-Unitree-Go2-v0',
    'Isaac-Velocity-Outdoor-Unitree-Go2-v0',
    'Isaac-Velocity-MixedOutdoor-Unitree-Go2-v0',
]:
    print(t in gym.registry, t)
"
```

All three task IDs should print `True`.

## Provenance and audit trail

- The full file-level audit with `file:line` citations lives at
  `THESIS_AUDIT_GO2_LOCOMOTION.md`.
- The terrain generator math is described in §5.3 of `THESIS_CHAPTER_5.md`.
- The PPO hyperparameters and reward weights this overlay sets are reported
  in §5.1 and §5.2 of the same chapter.
