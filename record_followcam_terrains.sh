#!/usr/bin/env bash
# Drive record_followcam_singleterrain.py for each of six harder MixedOutdoor
# sub-terrains.  Sequential — Isaac Sim needs the GPU exclusively.
set -uo pipefail

CKPT=/home/anyone/projects/isaac/IsaacLab/logs/rsl_rl/unitree_go2_outdoor/2026-06-14_02-48-38_SUCCESS_run15_optionC/model_251350.pt
TERRAINS=(forest_floor loose_rocks directional_trenches sloped_rough steep_washout bush)

source /home/anyone/projects/isaac/env_isaaclab/bin/activate
cd /home/anyone/projects/sim_to_real

for T in "${TERRAINS[@]}"; do
    echo "=== $(date)  recording $T ==="
    python -u record_followcam_singleterrain.py "$CKPT" "$T" --steps 300 \
        > /home/anyone/projects/sim_to_real/videos/followcam_terrain_${T}.log 2>&1
    echo "    done"
done

echo "=== $(date)  all terrains recorded ==="
