"""Figure 5.4 — Curriculum terrain-level progression vs PPO iteration.

Plots Curriculum/terrain_levels over each main run. The terrain-level metric
is the running mean of integer terrain rows promoted/demoted by
``terrain_levels_vel`` and is the canonical Isaac Lab curriculum signal.
"""
import os
import sys
sys.path.append(os.path.dirname(__file__))
from _parse_log import parse_log, smooth
import numpy as np
import matplotlib.pyplot as plt

OUT = "/home/anyone/projects/sim_to_real/thesis_figures/fig04_curriculum_progression.png"
LOGS = [
    ("Run 10  (OutdoorGentle, seed 42)",
     "/home/anyone/projects/sim_to_real/run10_long.log", "#1f77b4"),
    ("Run 11  (Outdoor full hard, seed 42)",
     "/home/anyone/projects/sim_to_real/run11_outdoor_resume.log", "#9467bd"),
    ("Run 12  (MixedOutdoor reward-fix, seed 42)",
     "/home/anyone/projects/sim_to_real/run12_rewardfix.log", "#2ca02c"),
    ("Run 15  (MixedOutdoor target_height=0.10, seed 42)",
     "/home/anyone/projects/sim_to_real/run15_tuned_optionC_FINAL.log", "#d62728"),
]

fig, ax = plt.subplots(figsize=(11, 5))
for label, path, color in LOGS:
    rows = parse_log(path)
    if not rows:
        continue
    it = np.array([r.get("iter", -1) for r in rows if "terrain_level" in r])
    lv = np.array([r["terrain_level"] for r in rows if "terrain_level" in r])
    keep = (lv > -1) & (lv < 15)  # mask diverged extended run
    it = it[keep]; lv = lv[keep]
    if len(lv) > 50:
        ax.plot(it, lv, color=color, alpha=0.15, lw=0.6)
        ax.plot(it, smooth(lv, w=50), color=color, lw=1.6, label=label)
    else:
        ax.plot(it, lv, color=color, lw=1.6, label=label)

ax.axhline(5.0, ls=":", color="grey", lw=0.8, alpha=0.7)
ax.text(ax.get_xlim()[1]*0.99, 5.05, "level 5",
        ha="right", color="grey", fontsize=8)
ax.set_xlabel("PPO iteration")
ax.set_ylabel("Curriculum terrain level (mean over 2048 envs)")
ax.set_title("Curriculum terrain-level progression "
             "(rule: promote if distance > tile_size/2, else demote)")
ax.set_ylim(-0.2, 7.0)
ax.grid(alpha=0.3)
ax.legend(fontsize=9, loc="lower right")
plt.tight_layout()
plt.savefig(OUT, dpi=160, bbox_inches="tight")
print(f"Saved {OUT}")
