"""Figure 5.3 — Reward curve vs PPO iteration for the main MixedOutdoor run
plus the OutdoorGentle warm-start. Curves are smoothed with a 50-iter moving
average for clarity; raw values shown faintly.
"""
import os
import sys
sys.path.append(os.path.dirname(__file__))
from _parse_log import parse_log, smooth
import numpy as np
import matplotlib.pyplot as plt

OUT = "/home/anyone/projects/sim_to_real/thesis_figures/fig03_reward_curve.png"
LOGS = [
    ("Run 10  (OutdoorGentle, seed 42)",
     "/home/anyone/projects/sim_to_real/run10_long.log", "#1f77b4"),
    ("Run 12  (MixedOutdoor reward-fix leg, seed 42)",
     "/home/anyone/projects/sim_to_real/run12_rewardfix.log", "#2ca02c"),
    ("Run 15  (MixedOutdoor + target_height=0.10, seed 42)",
     "/home/anyone/projects/sim_to_real/run15_tuned_optionC_FINAL.log", "#d62728"),
]

fig, ax = plt.subplots(figsize=(11, 5))
for label, path, color in LOGS:
    rows = parse_log(path)
    if not rows:
        print(f"  (skipping {label} — no data)")
        continue
    it = np.array([r["iter"] for r in rows if "reward" in r])
    rw = np.array([r["reward"] for r in rows if "reward" in r])
    # mask the runaway -7e7 spikes that appear in run10_gentle_extended
    keep = (rw > -200) & (rw < 200)
    it = it[keep]; rw = rw[keep]
    ax.plot(it, rw, color=color, alpha=0.18, lw=0.6)
    ax.plot(it, smooth(rw, w=50), color=color, lw=1.6, label=label)

ax.set_xlabel("PPO iteration")
ax.set_ylabel("Mean episode reward")
ax.set_title("PPO mean reward vs iteration on Isaac Lab "
             "(MixedOutdoor + OutdoorGentle warm-start)")
ax.grid(alpha=0.3)
ax.legend(fontsize=9, loc="lower right")
plt.tight_layout()
plt.savefig(OUT, dpi=160, bbox_inches="tight")
print(f"Saved {OUT}")
