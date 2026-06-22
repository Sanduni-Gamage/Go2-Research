#!/usr/bin/env bash
# Generate transition datasets for the baseline + multi-seed final checkpoints
# under both CONTROLLED and PLAY regimes.  Sequential — Isaac Sim takes the GPU.
set -uo pipefail

source /home/anyone/projects/isaac/env_isaaclab/bin/activate
cd /home/anyone/projects/sim_to_real

# (label, checkpoint_path)
declare -a SETS=(
    "baseline_242100              /home/anyone/projects/isaac/IsaacLab/logs/rsl_rl/unitree_go2_outdoor/2026-05-12_15-22-27/model_242100.pt"
    "seed7_242549                 /home/anyone/projects/isaac/IsaacLab/logs/rsl_rl/unitree_go2_outdoor/2026-06-16_15-57-54/model_242549.pt"
    "seed13_242549                /home/anyone/projects/isaac/IsaacLab/logs/rsl_rl/unitree_go2_outdoor/2026-06-16_19-01-12/model_242549.pt"
    "seed99_242549                /home/anyone/projects/isaac/IsaacLab/logs/rsl_rl/unitree_go2_outdoor/2026-06-16_22-05-30/model_242549.pt"
)

for entry in "${SETS[@]}"; do
    label=$(echo "$entry" | awk '{print $1}')
    ckpt=$( echo "$entry" | awk '{print $2}')
    for regime in controlled play; do
        out=/home/anyone/projects/sim_to_real/datasets/${label}_${regime}.h5
        log=/home/anyone/projects/sim_to_real/datasets/${label}_${regime}.log
        echo "=== $(date '+%H:%M:%S')  $label / $regime  ->  ${out##*/}"
        python -u tools/generate_transitions.py "$ckpt" \
            --regime "$regime" --num-envs 50 --steps 1000 \
            --output "$out" > "$log" 2>&1
        if [[ -f "$out" ]]; then
            size=$(du -h "$out" | awk '{print $1}')
            echo "    done  ($size)"
        else
            echo "    FAILED — see $log"
        fi
    done
done

echo "=== $(date '+%H:%M:%S')  all dataset shards complete ==="
