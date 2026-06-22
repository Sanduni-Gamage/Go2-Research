"""Figure 5.7 — Hyperparameter sweep over Option A / B / C.

All three runs (13, 14, 15) loaded the same checkpoint (model_242100.pt) and
varied PPO entropy_coef, learning_rate and foot_clearance.target_height
simultaneously, so the comparison is partially confounded. We plot
reward and fall rate over PPO iteration to show the qualitative behaviour:

  Run 13 (Option A): entropy 0.02, lr 3e-4, target 0.10  -> catastrophic collapse
  Run 14 (Option B): entropy 0.02, lr 2e-4, target 0.08  -> slower collapse
  Run 15 (Option C): entropy 0.005, lr 1e-4, target 0.10 -> stable improvement
"""
import os, sys
sys.path.append(os.path.dirname(__file__))
from _parse_log import parse_log, smooth
import numpy as np
import matplotlib.pyplot as plt

OUT = "/home/anyone/projects/sim_to_real/thesis_figures/fig07_hyperparam_comparison.png"

LOGS = [
    ("Run 13  Option A  (entropy=0.02, lr=3e-4, target=0.10)",
     "/home/anyone/projects/sim_to_real/run13_tuned_FAILED.log", "#d62728"),
    ("Run 14  Option B  (entropy=0.02, lr=2e-4, target=0.08)",
     "/home/anyone/projects/sim_to_real/run14_tuned_optionB_FAILED.log", "#ff7f0e"),
    ("Run 15  Option C  (entropy=0.005, lr=1e-4, target=0.10)",
     "/home/anyone/projects/sim_to_real/run15_tuned_optionC_FINAL.log", "#1f77b4"),
]

fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True)

for label, path, color in LOGS:
    rows = parse_log(path)
    if not rows:
        continue
    it = np.array([r["iter"] for r in rows])
    rw = np.array([r.get("reward", np.nan) for r in rows])
    fr = np.array([r.get("fall_rate", np.nan) for r in rows])
    # only first 2000 iters past 242100 for visual alignment
    mask = (it - it[0]) <= 2000
    it_p, rw_p, fr_p = it[mask], rw[mask], fr[mask]
    axes[0].plot(it_p, rw_p, lw=0.6, alpha=0.3, color=color)
    axes[0].plot(it_p, smooth(rw_p, w=20), lw=1.6, color=color, label=label)
    axes[1].plot(it_p, fr_p, lw=0.6, alpha=0.3, color=color)
    axes[1].plot(it_p, smooth(fr_p, w=20), lw=1.6, color=color, label=label)

axes[0].set_ylabel("mean reward")
axes[0].set_title("Hyperparameter tuning attempts (first 2000 iters after loading model_242100.pt)")
axes[0].grid(alpha=0.3); axes[0].legend(fontsize=8, loc="upper right")
axes[0].set_ylim(-10, 80)

axes[1].set_ylabel("fall rate  (base_contact)")
axes[1].set_xlabel("PPO iteration")
axes[1].set_ylim(0, 1.0)
axes[1].grid(alpha=0.3); axes[1].legend(fontsize=8, loc="upper right")

plt.suptitle("Confounded hyperparameter comparison: only Option C kept "
             "entropy_coef at its source default", fontsize=10, y=1.0)
plt.tight_layout()
plt.savefig(OUT, dpi=160, bbox_inches="tight")
print(f"Saved {OUT}")
