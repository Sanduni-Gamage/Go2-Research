"""Figure 5.1 — Clean PPO + Isaac Lab training-loop schematic for the Go2
outdoor locomotion task. No quantitative data; rendered with matplotlib boxes
and arrows. Three columns: simulator, reward/curriculum (middle), policy.
"""
import matplotlib.pyplot as plt
import matplotlib.patches as patches

OUT = "/home/anyone/projects/sim_to_real/thesis_figures/fig01_system_architecture.png"

fig, ax = plt.subplots(figsize=(14, 8.5))
ax.set_xlim(0, 14)
ax.set_ylim(0, 9.0)
ax.axis("off")

SIM_C  = "#dbeacd"
NET_C  = "#cfe2f3"
RWD_C  = "#fce5cd"
ALG_C  = "#f4cccc"
CUR_C  = "#ead1dc"


def box(x, y, w, h, lines, color, body_fs=10, title_fs=11):
    ax.add_patch(patches.FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.05",
        linewidth=1.2, edgecolor="black", facecolor=color, zorder=2))
    title = lines[0]
    body = lines[1:] if len(lines) > 1 else []
    ax.text(x + w/2, y + h - 0.30, title,
            ha="center", va="top", fontsize=title_fs,
            fontweight="bold", zorder=3)
    if body:
        ax.text(x + w/2, y + h/2 - 0.30, "\n".join(body),
                ha="center", va="center", fontsize=body_fs, zorder=3)


def arrow(x0, y0, x1, y1, label=None, lw=1.6, color="black",
          label_xy=None, ha="center", va="center", fontsize=9, italic=True,
          rad=0.0):
    style = "italic" if italic else "normal"
    ax.annotate(
        "", xy=(x1, y1), xytext=(x0, y0),
        arrowprops=dict(arrowstyle="-|>", lw=lw, color=color,
                        shrinkA=0, shrinkB=0,
                        connectionstyle=f"arc3,rad={rad}"),
        zorder=4)
    if label:
        lx, ly = label_xy if label_xy else ((x0 + x1)/2, (y0 + y1)/2)
        ax.text(lx, ly, label, ha=ha, va=va, fontsize=fontsize,
                style=style, zorder=5,
                bbox=dict(facecolor="white", edgecolor="none",
                          pad=1.5, alpha=0.95))


# =============================================================================
#  COLUMN A — SIMULATOR  (x = 0.3 .. 4.5)
# =============================================================================
box(0.3, 6.8, 4.2, 1.5,
    ["Isaac Sim 5.1 + PhysX 5",
     "headless, GPU pipeline",
     "2048 parallel envs",
     "sim dt = 5 ms,  ctrl 50 Hz"],
    SIM_C)

box(0.3, 5.0, 4.2, 1.5,
    ["Terrain & DR",
     "MIXED_OUTDOOR  10×20 tiles",
     "add_base_mass  (–1, +3) kg",
     "reset pose / twist randomized",
     "obs noise on every sensor"],
    SIM_C, body_fs=9)

box(0.3, 3.2, 4.2, 1.5,
    ["Unitree Go2 robot",
     "12-DOF,  DC-motor PD",
     "kp 25,  kd 0.5",
     "effort 23.5 N·m,  v 30 rad/s"],
    SIM_C)

# =============================================================================
#  COLUMN B — MIDDLE  (x = 5.0 .. 9.0)
# =============================================================================
box(5.0, 6.8, 4.0, 1.5,
    ["Observation  (309-dim)",
     "IMU (6) + grav (3) + cmd (3)",
     "joint pos/vel (24) + prev act (12)",
     "height-scan (187) + lidar (71) + mag (3)"],
    NET_C, body_fs=9)

box(5.0, 5.0, 4.0, 1.5,
    ["Reward manager",
     "13 weighted terms (Table 5.2)",
     "task + posture + smoothness + foot",
     "sum  r_t  per step"],
    RWD_C, body_fs=9)

box(5.0, 3.2, 4.0, 1.5,
    ["Action  (12-dim)",
     "joint-position delta",
     "scale 0.25,  added to default pose",
     "tracked by PD controller"],
    NET_C, body_fs=9)

# =============================================================================
#  COLUMN C — POLICY + PPO  (x = 9.5 .. 13.7)
# =============================================================================
box(9.5, 6.8, 4.2, 1.5,
    ["PPO actor-critic  (RSL-RL)",
     "MLP 309 → 1024 → 512 → 256",
     "actor head → 12  +  std",
     "critic head → 1"],
    NET_C, body_fs=9)

box(9.5, 5.0, 4.2, 1.5,
    ["PPO update",
     "rollout 48 steps × 2048 envs",
     "GAE  γ=0.99,  λ=0.95",
     "epochs 10,  minibatches 8,  clip 0.2"],
    ALG_C, body_fs=9)

box(9.5, 3.2, 4.2, 1.5,
    ["Adaptive KL learning-rate",
     "schedule = adaptive",
     "lr 5e-4 default,  1e-4 fine-tune",
     "desired_kl 0.01"],
    ALG_C, body_fs=9)

# =============================================================================
#  CURRICULUM  (full width at bottom)
# =============================================================================
box(2.5, 0.8, 9.0, 1.6,
    ["Curriculum  —  terrain_levels_vel",
     "promote env  if  walked_distance > tile_size / 2",
     "demote env   if  walked_distance < ‖v_cmd‖ · T_episode · 0.5",
     "10 difficulty rows, max_init_terrain_level = 0"],
    CUR_C, body_fs=9)

# =============================================================================
#  ARROWS — strictly orthogonal, never crossing a box
# =============================================================================

# Column A internal  (sim -> robot, robot -> sim is implicit; visualise sim
# enclosure with two arrows on the LEFT side of the column)
arrow(2.4, 6.8, 2.4, 6.5,  lw=1.2)   # Isaac Sim hosts Terrain & DR (down)
arrow(2.4, 5.0, 2.4, 4.7,  lw=1.2)   # Terrain & DR hosts Robot (down)

# obs:  robot (column A)  ->  observation (column B, top)
arrow(4.5, 7.55, 5.0, 7.55,
      label="sensors", label_xy=(4.75, 7.85),
      fontsize=8.5, ha="center")

# obs (column B top) -> actor-critic (column C top)
arrow(9.0, 7.55, 9.5, 7.55,
      label="obs vector", label_xy=(9.25, 7.85),
      fontsize=8.5, ha="center")

# actor-critic -> action box  (column C -> column B, middle row)
arrow(9.5, 3.95, 9.0, 3.95,
      label="μ + σ", label_xy=(9.25, 4.25),
      fontsize=8.5, ha="center")

# action -> robot  (column B middle -> column A bottom)
arrow(5.0, 3.95, 4.5, 3.95,
      label="joint cmd", label_xy=(4.75, 4.25),
      fontsize=8.5, ha="center")

# state (column A robot/sim) -> reward manager (column B middle)
arrow(4.5, 5.75, 5.0, 5.75,
      label="state", label_xy=(4.75, 6.05),
      fontsize=8.5, ha="center")

# reward -> PPO update (column B middle -> column C middle)
arrow(9.0, 5.75, 9.5, 5.75,
      label="r_t, done", label_xy=(9.25, 6.05),
      fontsize=8.5, ha="center")

# PPO update -> actor-critic   (column C internal, upward)
arrow(11.6, 6.5, 11.6, 6.8,
      label="θ ← θ + ∇L",
      label_xy=(12.3, 6.65), fontsize=9, ha="left")

# adaptive KL  -> PPO update (column C internal, upward)
arrow(11.6, 4.7, 11.6, 5.0,
      label="lr", label_xy=(12.0, 4.85), fontsize=8.5, ha="left")

# Curriculum <- episode terminations (from Sim)
arrow(3.0, 3.2, 3.0, 2.4,
      label="time_out /\nbase_contact",
      label_xy=(3.0, 2.80), fontsize=8.5, ha="center")

# Curriculum -> Sim (env tile level)
arrow(4.0, 2.4, 4.0, 3.2,
      label="env tile",
      label_xy=(4.55, 2.80), fontsize=8.5, ha="left")

# =============================================================================
#  TITLE
# =============================================================================
ax.text(7.0, 8.65,
        "PPO + Isaac Lab training loop for Unitree Go2 outdoor locomotion",
        ha="center", va="center", fontsize=14, fontweight="bold")

# =============================================================================
#  LEGEND  (above the title is too tight — place below the bottom curriculum)
# =============================================================================
legend_items = [
    ("Simulator",       SIM_C),
    ("Policy I/O",      NET_C),
    ("Reward",          RWD_C),
    ("PPO algorithm",   ALG_C),
    ("Curriculum",      CUR_C),
]
lx, ly = 0.5, 0.20
for i, (label, c) in enumerate(legend_items):
    ax.add_patch(patches.FancyBboxPatch(
        (lx + i*2.7, ly), 0.30, 0.30,
        boxstyle="round,pad=0.01",
        linewidth=0.8, edgecolor="black", facecolor=c, zorder=2))
    ax.text(lx + i*2.7 + 0.45, ly + 0.15, label,
            ha="left", va="center", fontsize=9.5, zorder=3)

plt.savefig(OUT, dpi=170, bbox_inches="tight")
print(f"Saved {OUT}")
