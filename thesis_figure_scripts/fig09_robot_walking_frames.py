"""Figure 5.9 — Robot walking on six rough terrain types.

For each sub-terrain in the MIXED_OUTDOOR configuration, the deployment
checkpoint `model_251350.pt` was run on a single tile (single-tile world,
follow camera) for 300 control steps. One representative frame near the end
of the rollout is extracted from each video and tiled as a 2x3 montage.

Each sub-terrain video also has all of its frames saved as individual PNGs
so additional images can be selected as needed.
"""
import os
import numpy as np
import imageio.v3 as iio
import matplotlib.pyplot as plt

VIDS_DIR = "/home/anyone/projects/sim_to_real/videos"
OUT_DIR = "/home/anyone/projects/sim_to_real/thesis_figures/play_frames"
OUT_FIG = "/home/anyone/projects/sim_to_real/thesis_figures/fig09_robot_walking_frames.png"

os.makedirs(OUT_DIR, exist_ok=True)

# Order chosen to put visually distinct terrains in distinct rows
TERRAINS = [
    ("forest_floor",         "Forest floor  (roots + leaf litter)"),
    ("loose_rocks",          "Loose rocks  (10–50 rocks, 3–15 cm)"),
    ("directional_trenches", "Directional trenches  (depth 0.3–0.6 m)"),
    ("sloped_rough",         "Sloped rough  (slope up to ~35°)"),
    ("steep_washout",        "Steep washout  (25–30° + erosion channels)"),
    ("bush",                 "Bush  (3–6 obstacles/m², stems 0.05–0.5 m)"),
]

# Snapshot timing: robot spawns at the centre of the textured tile, then
# walks toward the smooth border.  At t = 2 s (frame 100 of 300 @ 50 Hz) it
# has settled into a steady gait but is still on the textured area.
SNAPSHOT_INDEX = 100

def crop_to_robot_band(img):
    """Crop top and bottom of a 720x1280 frame to emphasise the terrain
    band where the robot sits.  Keeps the middle 75% of vertical extent."""
    h, w = img.shape[:2]
    top = int(0.15 * h)
    bot = int(0.92 * h)
    return img[top:bot, :, ...]

fig, axes = plt.subplots(2, 3, figsize=(13, 6.2))
for ax, (terrain, label) in zip(axes.flatten(), TERRAINS):
    vp = f"{VIDS_DIR}/followcam_terrain_{terrain}/rl-video-step-0.mp4"
    if not os.path.exists(vp):
        ax.text(0.5, 0.5, f"missing video:\n{vp}",
                ha="center", va="center", fontsize=9, transform=ax.transAxes)
        ax.axis("off")
        continue

    frames = [np.asarray(f) for f in iio.imiter(vp)]
    idx = min(SNAPSHOT_INDEX, len(frames) - 1)
    img_full = frames[idx]
    img = crop_to_robot_band(img_full)
    t = idx / 50.0
    ax.imshow(img)
    ax.set_title(f"{label}   (t = {t:.1f} s)", fontsize=10)
    ax.set_xticks([]); ax.set_yticks([])

    # Stand-alone PNGs at FULL resolution (uncropped) for thesis flexibility
    iio.imwrite(os.path.join(OUT_DIR, f"terrain_{terrain}_t{t:.1f}s.png"), img_full)

plt.suptitle("Trained PPO policy (model_251350.pt) on six rough MIXED_OUTDOOR sub-terrains  "
             "—  follow camera, deterministic inference",
             fontsize=12)
plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.savefig(OUT_FIG, dpi=150, bbox_inches="tight")
print(f"Saved montage {OUT_FIG}")
print(f"Individual frames in {OUT_DIR}/")
