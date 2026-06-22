# Sim-to-Real Deployment Recommendation

Date: 2026-06-18
Based on: full audit (`THESIS_AUDIT_GO2_LOCOMOTION.md`), three-condition PLAY evaluation (R7), multi-seed validation (R6).

---

## Recommended deployment checkpoint

**`policy_run15_DEPLOYMENT.onnx`** — exported from `model_251350.pt` (Run 15 Option C final).

Preserved at:
```
/home/anyone/projects/sim_to_real/preserved_checkpoints/
  ├── policy_run15_DEPLOYMENT.onnx          ← deploy this
  ├── policy_run15_DEPLOYMENT.pt            (JIT version)
  ├── model_251350_RUN15_FINAL.pt           (source PyTorch checkpoint)
  └── model_242100_BASELINE.pt              (baseline alternative)
```

---

## Why Run 15 over Baseline?

Under realistic deployment conditions (DR noise ON, curriculum-progressed terrain, deterministic inference):

| Metric | Baseline | **Run 15** | Improvement |
|---|---|---|---|
| Fall rate | 15.4% | **8.0%** | 48% fewer falls |
| Survival (timeout) | 84.6% | **92.0%** | +7.4 pp |
| Mean episode reward | 73.71 | **81.92** | +11% |
| Min episode length | 15 | **793** | no near-catastrophic falls |

Run 15's higher `foot_clearance.target_height` (0.10 m vs 0.06 m baseline) translates directly into more robust gait under noise.

---

## Policy interface (sim → real)

### Inputs (309 dims)

| Order | Term | Dim | Real-robot source |
|---|---|---|---|
| 1 | base_lin_vel | 3 | IMU (xyz velocity in body frame) |
| 2 | base_ang_vel | 3 | IMU (xyz angular velocity) |
| 3 | projected_gravity | 3 | IMU (gravity vec in body frame) |
| 4 | velocity_commands | 3 | Joystick (vx, vy, ωz) |
| 5 | joint_pos | 12 | Joint encoders (relative to default) |
| 6 | joint_vel | 12 | Joint encoders (velocity) |
| 7 | actions (previous) | 12 | Internal — last policy output |
| 8 | height_scan | 187 | **⚠ Needs depth-camera projection** |
| 9 | lidar_scan | 72 | Go2 lidar (72-beam, 5° res, 10 m max) |
| 10 | magnetometer | 3 | **⚠ Needs hardware add-on** |

Activation order must match the env config (`outdoor_env_cfg.py:189-210`).

### Outputs (12 dims)

Joint position targets, applied via the existing PD controller in `unitree_rl_lab/deploy/robots/go2/`:
- kp from config.yaml (`60, 80, 80` per leg)
- kd from config.yaml (`5, 4, 4` per leg)
- action_scale = 0.25 (multiplied with policy output before adding to default joint angles)

Default joint angles: hip ≈ 0, thigh ≈ 0.8, calf ≈ −1.5 (radians).

---

## Deployment status by sim → real layer

| Layer | Status | Notes |
|---|---|---|
| Policy training | ✅ Complete | `model_251350.pt`, exported to ONNX |
| ONNX export | ✅ Complete | 3.9 MB, verified by `play.py` |
| C++ FSM controller | ✅ Exists | `unitree_rl_lab/deploy/robots/go2/` |
| Joystick → velocity command | ✅ Wired | Logitech F710 mapping in deploy config |
| Joint command pipeline | ✅ Wired | Existing for flat policy |
| IMU → proprioceptive obs | ✅ Available on Go2 | Lin vel, ang vel, gravity all from IMU |
| Joint encoders → obs | ✅ Available on Go2 | Pos + vel readouts |
| Lidar → 72-beam obs | ✅ Available on Go2 | Built-in lidar |
| **height_scan → 187-dim grid** | ❌ **Not available** | Needs depth camera + projection |
| **Magnetometer → 3-dim obs** | ❌ **Not available** | Go2 IMU may not expose clean mag |

---

## Required for full deployment (NOT done in thesis scope)

1. **Depth camera bridge** for `height_scan`:
   - Mount Intel RealSense D435i or ZED Mini on robot
   - Project depth into a 17×11 cell height grid relative to base
   - Update at policy frequency (50 Hz)

2. **Magnetometer module** for compass heading:
   - Add an external mag sensor or fuse from existing IMU if available
   - Calibrate against world frame
   - Or: train a 306-dim variant of the policy without magnetometer

3. **Real-world DR augmentation**:
   - Friction-randomized training (currently absent from DR)
   - Push perturbations (currently disabled)
   - Motor noise (currently absent)
   - 1-2 weeks of additional training

---

## Thesis-scoped deliverables (achievable without real robot)

✅ Already produced:
- Trained policy `model_251350.pt`
- ONNX policy `policy_run15_DEPLOYMENT.onnx`
- PLAY-mode evaluation (`eval_play_metrics_*.json`)
- Controlled-condition evaluation (`eval_train_metrics_*.json`)
- Multi-seed variance characterisation (R6)
- Full audit report (`THESIS_AUDIT_GO2_LOCOMOTION.md`)

✅ Quantitative numbers to report:
- Realistic deployment expectation: reward 81.92 ± 27.11, survival 92.0%, fall 8.0%
- Capability ceiling (PLAY): reward 91.40 ± 28.39, survival 98.0%, fall 2.0%
- Multi-seed terrain level: 2.17 ± 0.42 (4 seeds)

The thesis can honestly claim:
> "We trained a velocity-tracking locomotion policy on a mixed outdoor terrain curriculum. Evaluated under realistic conditions (DR noise active, curriculum-progressed terrain, deterministic inference), the policy achieves 92% survival rate and 81.9 ± 27.1 mean episode reward (50 trials × 1000 steps). Policy is exported to ONNX for deployment, with two remaining hardware integration items: depth-camera projection for the height_scan observation and magnetometer integration for the compass heading. These are out of scope for this thesis but are the obvious next steps for physical deployment."
