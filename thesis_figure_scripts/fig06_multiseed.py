"""Figure 5.6 — Multi-seed validation of the MixedOutdoor + target_height=0.10
configuration.

Seeds 42, 7, 13, 99 all loaded model_242100.pt and trained for 450 iterations
with identical hyperparameters; only the random seed differs. Reports the
final iteration's mean reward, episode length, terrain level and fall rate.

Bars come from the actual end-of-log values of the four logs.
"""
import os, sys
sys.path.append(os.path.dirname(__file__))
from _parse_log import parse_log
import numpy as np
import matplotlib.pyplot as plt

OUT = "/home/anyone/projects/sim_to_real/thesis_figures/fig06_multiseed.png"

# Seed 42 = same iter window from run15
DATA = {
    "42": "/home/anyone/projects/sim_to_real/run15_tuned_optionC_FINAL.log",
    "7":  "/home/anyone/projects/sim_to_real/run16_seed7.log",
    "13": "/home/anyone/projects/sim_to_real/run16_seed13.log",
    "99": "/home/anyone/projects/sim_to_real/run16_seed99.log",
}
ITER_42 = 242550   # match the 450-iter window of seeds 7/13/99

seeds, rewards, eplens, levels, falls = [], [], [], [], []

for seed, path in DATA.items():
    rows = parse_log(path)
    if seed == "42":
        # pick the iteration that matches the 450-iter mark for fair comparison
        row = min(rows, key=lambda r: abs(r["iter"] - ITER_42))
    else:
        row = rows[-1]
    seeds.append(seed)
    rewards.append(row.get("reward", np.nan))
    eplens.append(row.get("ep_len", np.nan))
    levels.append(row.get("terrain_level", np.nan))
    falls.append(row.get("fall_rate", np.nan))

fig, axes = plt.subplots(2, 2, figsize=(10, 7))

def bar(ax, vals, title, ylabel, color):
    bars = ax.bar(seeds, vals, color=color, edgecolor="black", linewidth=0.6)
    ax.set_title(title)
    ax.set_xlabel("seed")
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.3, axis="y")
    mean = np.mean(vals); std = np.std(vals)
    ax.axhline(mean, color="black", ls="--", lw=1, alpha=0.7)
    ax.text(0.98, 0.95, f"mean {mean:.2f}  std {std:.2f}",
            transform=ax.transAxes, ha="right", va="top", fontsize=9,
            bbox=dict(facecolor="white", alpha=0.8, edgecolor="none"))
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width()/2, v, f"{v:.2f}",
                ha="center", va="bottom", fontsize=8)

bar(axes[0, 0], rewards, "Mean reward at 450-iter mark",
    "reward", "#1f77b4")
bar(axes[0, 1], eplens, "Mean episode length",
    "steps (max 1000)", "#2ca02c")
bar(axes[1, 0], levels, "Curriculum terrain level",
    "level", "#d62728")
bar(axes[1, 1], falls, "Fall rate  (Episode_Termination/base_contact)",
    "fall rate", "#ff7f0e")

plt.suptitle("Multi-seed comparison: same checkpoint and hyperparameters, 4 seeds",
             fontsize=12, y=1.0)
plt.tight_layout()
plt.savefig(OUT, dpi=160, bbox_inches="tight")
print(f"Saved {OUT}")
