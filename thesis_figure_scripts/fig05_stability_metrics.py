"""Figure 5.5 — Stability and tracking metrics over training.

Top: flat-orientation reward and base-height reward (both penalties, plotted
positive as magnitudes for readability).
Bottom: linear and angular velocity tracking error.
Source: run15_tuned_optionC_FINAL.log (the longest single-config tail).
"""
import os, sys
sys.path.append(os.path.dirname(__file__))
from _parse_log import parse_log, smooth
import numpy as np
import matplotlib.pyplot as plt

OUT = "/home/anyone/projects/sim_to_real/thesis_figures/fig05_stability_metrics.png"
PATH = "/home/anyone/projects/sim_to_real/run15_tuned_optionC_FINAL.log"

rows = parse_log(PATH)
it = np.array([r["iter"] for r in rows])
def col(k): return np.array([r.get(k, np.nan) for r in rows])

flat = col("r_flat_orient")
bh = col("r_base_height")
err_xy = col("err_vel_xy")
err_yaw = col("err_vel_yaw")

fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
ax = axes[0]
m = ~np.isnan(flat)
ax.plot(it[m], -flat[m], lw=0.6, alpha=0.3, color="#1f77b4")
ax.plot(it[m], smooth(-flat[m], w=50), lw=1.6, color="#1f77b4",
        label="flat-orientation penalty magnitude (per-episode)")
m2 = ~np.isnan(bh)
ax.plot(it[m2], -bh[m2], lw=0.6, alpha=0.3, color="#d62728")
ax.plot(it[m2], smooth(-bh[m2], w=50), lw=1.6, color="#d62728",
        label="base-height penalty magnitude (per-episode)")
ax.set_ylabel("|penalty term|  (reward units)")
ax.set_title("Posture stability penalties (lower = flatter body, closer to nominal height)")
ax.grid(alpha=0.3); ax.legend(fontsize=9)

ax = axes[1]
m = ~np.isnan(err_xy)
ax.plot(it[m], err_xy[m], lw=0.6, alpha=0.3, color="#2ca02c")
ax.plot(it[m], smooth(err_xy[m], w=50), lw=1.6, color="#2ca02c",
        label="linear velocity tracking error [m/s]")
m2 = ~np.isnan(err_yaw)
ax.plot(it[m2], err_yaw[m2], lw=0.6, alpha=0.3, color="#ff7f0e")
ax.plot(it[m2], smooth(err_yaw[m2], w=50), lw=1.6, color="#ff7f0e",
        label="angular velocity tracking error [rad/s]")
ax.set_xlabel("PPO iteration")
ax.set_ylabel("tracking error")
ax.set_title("Velocity command tracking error during training")
ax.grid(alpha=0.3); ax.legend(fontsize=9)

plt.tight_layout()
plt.savefig(OUT, dpi=160, bbox_inches="tight")
print(f"Saved {OUT}")
