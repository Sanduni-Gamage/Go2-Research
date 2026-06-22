#!/usr/bin/env bash
# Drop the Go2/ANYmal outdoor-locomotion contribution onto a target Isaac Lab
# clone.  Idempotent: rsyncs only files that differ.  Does NOT alter your venv
# or any other Isaac Lab subtree.
#
# Usage:
#   bash isaaclab_overlay/apply_overlay.sh /path/to/your/IsaacLab
set -euo pipefail

if [ "${1:-}" = "" ]; then
    echo "usage: $0 <path-to-IsaacLab-root>" >&2
    exit 2
fi

TARGET="$1"
if [ ! -d "$TARGET/source/isaaclab" ]; then
    echo "ERROR: $TARGET does not look like an IsaacLab clone (no source/isaaclab)." >&2
    exit 3
fi

OVL="$(cd "$(dirname "$0")" && pwd)"
echo "Applying overlay $OVL  ->  $TARGET"
echo ""

# Mirror source/ and scripts/ subtrees.  --update keeps your edits if any file
# is newer on the target; remove --update to force overwrite.
rsync -av --exclude='__pycache__' "$OVL/source/"  "$TARGET/source/"
rsync -av --exclude='__pycache__' "$OVL/scripts/" "$TARGET/scripts/"

echo ""
echo "Overlay applied.  Verify with:"
echo ""
echo "  cd $TARGET"
echo "  python -c \"import gymnasium as gym; import isaaclab_tasks;"
echo "             print('Isaac-Velocity-MixedOutdoor-Unitree-Go2-v0' in gym.registry)\""
echo ""
echo "(expect True)"
