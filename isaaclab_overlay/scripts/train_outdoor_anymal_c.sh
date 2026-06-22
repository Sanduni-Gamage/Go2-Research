#!/usr/bin/env bash
# Train ANYmal-C on outdoor terrain with lidar + magnetometer sensors.
#
# Config: AnymalCOutdoorPrecisionPPORunnerCfg
#   - Network: [1024, 512, 256] actor/critic
#   - 2048 envs, 48 steps/env, 2500 iterations
#   - Sensors: height scanner, 72-beam 2D lidar, magnetometer
#   - Observation dim: 283
#
# Usage:
#   ./scripts/train_outdoor_anymal_c.sh          # default headless
#   ./scripts/train_outdoor_anymal_c.sh --num_envs 1024   # override envs

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
VENV_DIR="$(cd "$PROJECT_ROOT/../env_isaaclab" && pwd)"

TASK="Isaac-Velocity-Outdoor-Anymal-C-v0"
LOG_FILE="/tmp/train_outdoor_anymal_c_$(date +%Y%m%d_%H%M%S).log"

source "$VENV_DIR/bin/activate"
cd "$PROJECT_ROOT"

echo "Task:       $TASK"
echo "Log file:   $LOG_FILE"
echo "Extra args: $*"
echo "Starting training..."

nohup python scripts/reinforcement_learning/rsl_rl/train.py \
    --task "$TASK" \
    --headless \
    "$@" \
    > "$LOG_FILE" 2>&1 &

PID=$!
echo "PID:        $PID"
echo ""
echo "Monitor:    tail -f $LOG_FILE"
echo "Stop:       kill $PID"
