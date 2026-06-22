# Go2 Locomotion Experiments Inventory

Complete list of every training experiment in this folder, in chronological order.
Source: `SETUP.md`, training logs, run dir scan, and `THESIS_AUDIT_GO2_LOCOMOTION.md`.

---

## Phase 1 — MuJoCo flat terrain (March 2026)

| # | Sim | Task | Envs | Iters | Result | Checkpoints |
|---|---|---|---|---|---|---|
| MJ-1 | MuJoCo (mjlab) | Go2 velocity flat (initial attempts) | 512 | varied | Multiple short runs / experiments | `unitree_rl_mjlab/logs/rsl_rl/go2_velocity/2026-03-21_22-34-29`, `_22-36-08`, `_22-40-53` |
| MJ-2 | MuJoCo (mjlab) | Go2 velocity flat (production) | 512 | 50,000 | **COMPLETE** — reward 44.29, zero falls, full-length episodes | `/mnt/data/go2_training/run/` + `policy.onnx` |

---

## Phase 2 — Isaac Lab flat-terrain bootstrapping (March 2026)

| # | Task | Envs | Iters | Result | Run dir |
|---|---|---|---|---|---|
| IL-1 | Outdoor from scratch (no warm-start) | 8 | short | **FAILED** — 62.5% falls, terrain stuck at level 0 | `2026-03-23_02-58-11/` (51 checkpoints) |
| IL-2 | Flat terrain with outdoor obs space | 128 | 400 | **KILLED EARLY** — 97% survival, killed to start outdoor fine-tune | `2026-03-23_21-47-27/` (9 checkpoints) |
| IL-3 | Outdoor fine-tune from IL-2 flat ckpt | 128 | 13K | **FAILED** — catastrophic forgetting, terrain level peaked at 2.35 then collapsed to 0 | `2026-03-23_22-05-23/` (261 checkpoints) |
| IL-4 | Flat 128-env 15K iters (full) | 128 | 15,000 | **COMPLETE** — 99.2% survival, tracking reward 2.88/3.0; but robot shuffles | `2026-03-24_22-20-58/` (301 checkpoints) |
| IL-5 | Flat reward tuning round 1 | 128 | +27K (41,700 total) | **PARTIAL** — tracking 2.9/3.0, shuffling persisted | `2026-03-25_06-39-19/` (535 checkpoints) |
| IL-6 | Flat reward tuning round 2 | 128 | up to 45K | **COMPLETE** — strong gait rewards, fixed shuffling | `2026-03-25_21-47-17/` (829 checkpoints) |
| IL-7 | Flat continuation/extension | 128 | extra iters | **CONTINUATION** — see videos `go2_run8_flat.mp4`, `go2_run9_flat.mp4` | `2026-03-26_20-57-29/` (601 checkpoints) |
| IL-8 | Misc flat / outdoor short attempts | varied | small | Various dev attempts, mostly incomplete | `2026-03-29_15-04-00/` (190 ckpts), `2026-03-30_22-38-48/` (98 ckpts) |

---

## Phase 3a — Gentle outdoor training (April 2026)

Task: `Isaac-Velocity-OutdoorGentle-Unitree-Go2-v0` — uses a *gentle* version of the outdoor terrain mix (random_rough 40% / loose_rocks 30% / sloped_rough 30%, all at very mild settings) to ease the policy off flat terrain. Defined at `outdoor_env_cfg.py:234`.

| # | Task | Envs | Iters | Result | Run dir |
|---|---|---|---|---|---|
| **Run 10** | **OutdoorGentle** (gentle versions of outdoor terrains) | 2048 | ~88K total across resumes | **COMPLETE** — plateau at terrain level ~5.8 / 9, reward ~85, fall rate 25.8% | `2026-04-01_22-51-49/` (280 ckpts) → `2026-04-03_22-20-44/` (148 ckpts) → `2026-04-18_20-18-47/` (68 ckpts) → `2026-04-26_20-12-10/` (88 ckpts) → `2026-04-27_18-08-31/` (92 ckpts) |
| **Run 10 ext** | OutdoorGentle continued | 2048 | varied | Extended training experiments | `2026-04-12_19-25-28/`, `2026-04-12_20-34-46/`, `2026-04-12_20-44-21/` (401 ckpts) |

Best checkpoint of Phase 3a: `model_87849.pt` in `2026-04-12_20-44-21/` — used as the warm-start for Phase 3b.

---

## Phase 3b — Full hard outdoor (April 2026, FAILED)

Task: `Isaac-Velocity-Outdoor-Unitree-Go2-v0` — uses the *full hard* outdoor terrain mix `OUTDOOR_TERRAINS_CFG` (9 terrain types including steep washouts up to ~30°, deep trenches 0.3–0.6 m, dense bush 3–6 obstacles/m²). Defined at `outdoor_env_cfg.py:28`. The jump from gentle → full hard was too large for the policy to bridge through fine-tuning alone.

| # | Task | Envs | Iters | Result | Run dir |
|---|---|---|---|---|---|
| **Run 11** | **Full Outdoor** (fine-tune from Run 10 best `model_87849.pt`) | 2048 | ~24K | **FAILED** — terrain too hard, plateaued at level 0.9 / 9; fall rate 58%; reward collapsed to negative early then recovered to only ~22 | `2026-04-20_15-27-36/` (401 ckpts in `unitree_go2_mixed_outdoor/`), `2026-04-27_21-51-23/` (434 ckpts) |

Lesson learnt from Phase 3b: jumping straight from gentle to full hard outdoor causes the curriculum to demote and stall. Phase 4 (MixedOutdoor) was designed to bridge this gap.

---

## Phase 4 — MixedOutdoor and tuning (May–June 2026)

| # | Task | Envs | Iters | Result | Run dir / Log |
|---|---|---|---|---|---|
| **Run 12 (continue)** | MixedOutdoor — initial leg | 2048 | ~26K | Plateaued ~1.96 terrain level | `2026-04-26_23-46-47/` (1426 ckpts), log `run12_continue.log` |
| **Run 12 (patched_v1)** | MixedOutdoor — NaN-safe patches | 2048 | ~32K | Plateaued ~2.27 | `2026-04-26_23-37-08`, `_42-52`, `_46-47`, log `run12_patched_v1.log` |
| **Run 12 (terrain_fix)** | MixedOutdoor — terrain config fix | 2048 | ~24K | Plateaued ~2.30 | logs `run12_terrain_fix.log` |
| **Run 12 (rewardfix)** | MixedOutdoor — reward shaping fix | 2048 | ~115K | **COMPLETE leg** — broke through to plateau ~2.80, ended at iter 242,135 | `2026-05-06_18-48-05/` (164 ckpts) → `2026-05-10_21-52-16/` (1 ckpt) → `2026-05-11_15-34-55/` (73 ckpts) → `2026-05-12_15-22-27/` (**2298 ckpts**, includes `model_242100.pt` baseline) |
| **Run 13** | Tuned Option A (LR=3e-4, entropy=0.02, target=0.10) | 2048 | ~600 | **FAILED** — entropy 4× too high, reward collapsed to 0.57 | `2026-06-13_11-23-23_FAILED_run13_tuned/` (12 ckpts), log `run13_tuned_FAILED.log` |
| **Run 14** | Tuned Option B (LR=2e-4, entropy=0.02, target=0.08) | 2048 | ~2K | **FAILED** — same entropy issue, reward -3.18 after 12h | `2026-06-13_15-12-15_FAILED_run14_tuned_optionB/` (40 ckpts), log `run14_tuned_optionB_FAILED.log` |
| **Run 15** | Tuned Option C (only target_height=0.10, defaults otherwise) | 2048 | ~9K (242,100 → 251,377) | **SUCCESS** — best foot clearance, episode length 911 peak, terrain level 2.83 | `2026-06-14_02-48-38_SUCCESS_run15_optionC/` (186 ckpts), log `run15_tuned_optionC_FINAL.log` |
| **Run 16** | Multi-seed validation (seeds 7, 13, 99 × 450 iters each) | 2048 | 450 per seed | **IN PROGRESS** — seed 7 running at snapshot | `2026-06-16_15-57-54/` (6 ckpts so far), logs `run16_seed{7,13,99}.log` |

---

## Summary by category

### Completed / used as final
- MuJoCo flat (MJ-2)
- Isaac Lab flat (IL-6 / IL-7)
- Run 10 OutdoorGentle (terrain level ~5.8 plateau)
- **Run 12 rewardfix** (model_242100.pt — the working outdoor checkpoint)
- **Run 15 Option C** (model_251350.pt — current best gait)

### Failed (for the thesis "what we tried that didn't work" section)
- IL-1 (8 envs from scratch)
- IL-3 (catastrophic forgetting on flat→outdoor transfer)
- Run 11 (full outdoor too hard from gentle ckpt)
- Run 13 (LR=3e-4 + entropy=0.02 — 4× entropy crashed the policy)
- Run 14 (LR=2e-4 + entropy=0.02 — same entropy issue)

### In progress
- Run 16 multi-seed (seed 7 ~30% complete, seeds 13 and 99 queued)

---

## Total artifact counts

- **39 run directories** under `logs/rsl_rl/unitree_go2_outdoor/`
- **+1 dir** under `logs/rsl_rl/unitree_go2_mixed_outdoor/`
- **+4 dirs** under `unitree_rl_mjlab/logs/rsl_rl/go2_velocity/`
- **~10,000 model checkpoints** total across all runs
- **24 training log files** (run10_*.log through run16_*.log + multiseed orchestrator)
- **199 GB** of training artifacts on disk
- **8 recorded video sets** (`videos/run10_*`, `videos/run11_*`, `videos/run12_*`, etc.)

---

## Algorithm coverage

| Algorithm | Where | Status |
|---|---|---|
| PPO (RSL-RL) | All locomotion runs (IL-1 through Run 16) | ✅ used throughout |
| PPO (mjlab) | Phase 1 MuJoCo runs | ✅ used |
| SAC | — | ❌ not used in any Go2 locomotion run (see THESIS_AUDIT_GO2_LOCOMOTION.md §0) |

---

## Out of scope (not Go2 locomotion)

These exist in adjacent log dirs but are different tasks — do NOT include in this audit:

- `anymal_c_outdoor_precision/`, `anymal_c_rough/`, `anymal_d_flat/`, `anymal_d_rough/` — ANYmal robot
- `ant/` — Ant robot baseline
- `unitree_rc_go2_pickup/` — Go2 tail pick-up task (separate folder audit)
- `unitree_rc_go2_pose_velocity/` — Go2 pose-velocity task (separate folder audit)
