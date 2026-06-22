#!/usr/bin/env bash
# Fix CUDA "Error 804: forward compatibility was attempted on non supported HW"
# caused by NVIDIA driver auto-upgrade leaving kernel module out of sync with user-space.
#
# Strategy:
#   1) Diagnose: compare /proc/driver/nvidia/version vs modinfo nvidia
#   2) Free GPU: stop nvidia-persistenced + kill processes still holding /dev/nvidia*
#   3) Reload kernel modules in dependency order
#   4) Verify with nvidia-smi and a minimal PyTorch CUDA init
#   5) Prevent recurrence: apt-mark hold all nvidia packages
#                       + add nvidia-* to unattended-upgrades blacklist
#
# If a desktop session (X/Wayland) is holding nvidia_drm and can't be safely freed,
# the script falls back to recommending a reboot.

set -uo pipefail

# ---- helpers -----------------------------------------------------------------
hdr()  { printf "\n\033[1;36m==> %s\033[0m\n" "$*"; }
info() { printf "    %s\n" "$*"; }
ok()   { printf "    \033[1;32m✓\033[0m %s\n" "$*"; }
warn() { printf "    \033[1;33m!\033[0m %s\n" "$*"; }
err()  { printf "    \033[1;31m✗\033[0m %s\n" "$*"; }

need_sudo() {
    if [[ $EUID -ne 0 ]]; then
        if ! sudo -n true 2>/dev/null; then
            warn "Sudo needed for kernel module reload and package pinning."
            sudo -v || { err "Sudo refused. Aborting."; exit 1; }
        fi
    fi
}

# ---- 1. diagnose -------------------------------------------------------------
hdr "1/5  Diagnosing driver state"

if [[ ! -e /proc/driver/nvidia/version ]]; then
    err "No NVIDIA kernel module loaded at all."
    info "Try: sudo modprobe nvidia"
    exit 1
fi

KERNEL_VER=$(awk '/NVRM version/ {for(i=1;i<=NF;i++) if ($i ~ /^[0-9]+\.[0-9]+\.[0-9]+$/) {print $i; exit}}' /proc/driver/nvidia/version)
USERSPACE_VER=$(modinfo nvidia 2>/dev/null | awk '/^version:/ {print $2}')

info "Kernel module currently loaded:   ${KERNEL_VER:-unknown}"
info "Driver on disk (DKMS module):     ${USERSPACE_VER:-unknown}"

if [[ -z "$KERNEL_VER" || -z "$USERSPACE_VER" ]]; then
    err "Could not read versions. Cannot continue."
    exit 1
fi

if [[ "$KERNEL_VER" == "$USERSPACE_VER" ]]; then
    ok "Versions already match — nothing to fix."
    SKIP_RELOAD=1
else
    warn "Mismatch detected. Reload required."
    SKIP_RELOAD=0
fi

# ---- 2. inventory of GPU users ----------------------------------------------
hdr "2/5  Checking what's holding the GPU"

# Anything in /dev/nvidia* prevents rmmod
declare -a GPU_PIDS=()
if command -v lsof >/dev/null; then
    while read -r pid; do
        [[ -n "$pid" ]] && GPU_PIDS+=("$pid")
    done < <(lsof -t /dev/nvidia* 2>/dev/null | sort -u)
fi

# Detect display server (would block nvidia_drm)
DISPLAY_BLOCKING=0
for proc in Xorg gnome-shell kwin_wayland sway mutter; do
    if pgrep -x "$proc" >/dev/null 2>&1; then
        warn "Found display server process: $proc"
        DISPLAY_BLOCKING=1
    fi
done

if [[ $SKIP_RELOAD -eq 0 ]]; then
    if (( ${#GPU_PIDS[@]} > 0 )); then
        info "Processes holding /dev/nvidia*:"
        for pid in "${GPU_PIDS[@]}"; do
            cmd=$(ps -p "$pid" -o comm= 2>/dev/null || echo "<gone>")
            user=$(ps -p "$pid" -o user= 2>/dev/null || echo "?")
            printf "      pid=%s user=%s cmd=%s\n" "$pid" "$user" "$cmd"
        done
    else
        ok "No processes currently holding the GPU."
    fi

    if [[ $DISPLAY_BLOCKING -eq 1 ]]; then
        err "An active display server is using nvidia_drm — safe reload not possible."
        info "Reboot is required. After reboot, run this script again to apply prevention."
        exit 2
    fi
fi

# ---- 3. reload kernel module -------------------------------------------------
if [[ $SKIP_RELOAD -eq 0 ]]; then
    hdr "3/5  Reloading NVIDIA kernel modules"
    need_sudo

    # Stop nvidia-persistenced (keeps GPU "warm" between processes)
    if systemctl is-active --quiet nvidia-persistenced 2>/dev/null; then
        info "Stopping nvidia-persistenced.service"
        sudo systemctl stop nvidia-persistenced
    fi

    # Kill user-space holders (snapd-desktop-integration etc — they auto-restart)
    if (( ${#GPU_PIDS[@]} > 0 )); then
        info "Sending SIGTERM to GPU-holding PIDs: ${GPU_PIDS[*]}"
        sudo kill "${GPU_PIDS[@]}" 2>/dev/null || true
        sleep 2
        # Force kill survivors
        for pid in "${GPU_PIDS[@]}"; do
            if kill -0 "$pid" 2>/dev/null; then
                sudo kill -9 "$pid" 2>/dev/null || true
            fi
        done
        sleep 1
    fi

    # Re-check that /dev/nvidia* is free
    if lsof -t /dev/nvidia* 2>/dev/null | grep -q .; then
        err "Something is still holding /dev/nvidia*. Aborting reload — please reboot."
        lsof /dev/nvidia* 2>/dev/null
        exit 3
    fi

    # Unload in dependency order (top of the stack first)
    for mod in nvidia_uvm nvidia_drm nvidia_modeset nvidia_peermem nvidia; do
        if lsmod | awk '{print $1}' | grep -qx "$mod"; then
            info "rmmod $mod"
            if ! sudo rmmod "$mod" 2>/dev/null; then
                err "Failed to unload $mod (use count: $(lsmod | awk -v m=$mod '$1==m {print $3}'))"
                err "Cannot safely reload. Reboot recommended."
                exit 4
            fi
        fi
    done
    ok "All NVIDIA kernel modules unloaded."

    # Reload the base module (others auto-load on demand)
    info "modprobe nvidia"
    if ! sudo modprobe nvidia; then
        err "modprobe nvidia failed. Run 'sudo dmesg | tail -50' for kernel errors."
        exit 5
    fi
    sudo modprobe nvidia_uvm 2>/dev/null || true
    ok "Reloaded."

    # Bring nvidia-persistenced back up
    if systemctl list-unit-files nvidia-persistenced.service &>/dev/null; then
        sudo systemctl start nvidia-persistenced 2>/dev/null || true
    fi
else
    hdr "3/5  Skipping reload (already in sync)"
fi

# ---- 4. verify ---------------------------------------------------------------
hdr "4/5  Verifying"

# 4a) nvidia-smi
if ! command -v nvidia-smi >/dev/null; then
    err "nvidia-smi not on PATH."
    exit 6
fi

if SMI_OUT=$(nvidia-smi --query-gpu=name,driver_version,memory.free --format=csv,noheader 2>&1); then
    ok "nvidia-smi works:"
    printf "      %s\n" "$SMI_OUT"
else
    err "nvidia-smi still failing:"
    printf "      %s\n" "$SMI_OUT"
    exit 7
fi

# 4b) confirm version sync
NEW_KERNEL_VER=$(awk '/NVRM version/ {for(i=1;i<=NF;i++) if ($i ~ /^[0-9]+\.[0-9]+\.[0-9]+$/) {print $i; exit}}' /proc/driver/nvidia/version)
if [[ "$NEW_KERNEL_VER" == "$USERSPACE_VER" ]]; then
    ok "Versions in sync: $NEW_KERNEL_VER"
else
    err "Still mismatched (kernel=$NEW_KERNEL_VER  userspace=$USERSPACE_VER). Reboot needed."
    exit 8
fi

# 4c) PyTorch CUDA init (only if the project venv exists)
VENV=/home/anyone/projects/isaac/env_isaaclab
if [[ -f "$VENV/bin/activate" ]]; then
    info "Testing PyTorch CUDA init…"
    if PT_OUT=$("$VENV/bin/python" -c "import torch; torch.cuda.init(); print(torch.cuda.get_device_name(0))" 2>&1); then
        ok "PyTorch CUDA OK: $PT_OUT"
    else
        err "PyTorch CUDA init failed:"
        printf "      %s\n" "$PT_OUT"
        warn "Driver is fixed but PyTorch still has an issue. Possibly stale cache."
    fi
else
    warn "Project venv not at $VENV — skipping PyTorch test."
fi

# ---- 5. prevent recurrence ---------------------------------------------------
hdr "5/5  Preventing future auto-upgrades"

need_sudo

# 5a) apt-mark hold all nvidia packages currently installed
HOLD_LIST=$(dpkg -l 2>/dev/null \
    | awk '/^ii/ && ($2 ~ /^(nvidia-|libnvidia-|libcuda)/ || $2 ~ /^nvidia-(driver|dkms|utils|firmware|kernel|compute|fabricmanager)/) {print $2}' \
    | sort -u)

if [[ -n "$HOLD_LIST" ]]; then
    info "Holding NVIDIA packages from upgrades:"
    while read -r pkg; do
        sudo apt-mark hold "$pkg" >/dev/null 2>&1 && printf "      \033[1;32m✓\033[0m %s held\n" "$pkg"
    done <<< "$HOLD_LIST"
    ok "Held $(echo "$HOLD_LIST" | wc -l) packages. Use 'sudo apt-mark unhold <pkg>' to remove a hold."
else
    warn "No installed nvidia packages found to hold."
fi

# 5b) Add to unattended-upgrades blacklist (defense in depth — apt-mark hold
#     is already authoritative, but the blacklist protects against accidental
#     unhold + auto-run combinations).
UU_CONF=/etc/apt/apt.conf.d/50unattended-upgrades
BLACKLIST_PATTERNS=(
    '"nvidia-.*";'
    '"libnvidia-.*";'
    '"libcuda.*";'
    '"linux-image-.*";'   # kernel updates trigger DKMS rebuilds → easy mismatch
    '"linux-headers-.*";'
)

if [[ -f "$UU_CONF" ]]; then
    NEED_PATCH=0
    for pat in "${BLACKLIST_PATTERNS[@]}"; do
        # Strip surrounding quotes and trailing ; for grep
        bare=$(echo "$pat" | sed 's/^"//; s/";$//')
        if ! grep -F "$bare" "$UU_CONF" >/dev/null 2>&1; then
            NEED_PATCH=1
            break
        fi
    done

    if [[ $NEED_PATCH -eq 1 ]]; then
        info "Adding NVIDIA + kernel patterns to $UU_CONF Package-Blacklist"
        sudo cp -n "$UU_CONF" "${UU_CONF}.bak.$(date +%Y%m%d-%H%M%S)"
        # Inject patterns inside Package-Blacklist { ... } block
        sudo python3 - "$UU_CONF" "${BLACKLIST_PATTERNS[@]}" <<'PY'
import sys, re
path = sys.argv[1]
patterns = sys.argv[2:]
src = open(path).read()
m = re.search(r'(Unattended-Upgrade::Package-Blacklist\s*\{)([^}]*)(\})', src, re.DOTALL)
if not m:
    sys.exit("Could not find Package-Blacklist block")
head, body, tail = m.group(1), m.group(2), m.group(3)
new_lines = list(body.splitlines())
existing = "\n".join(new_lines)
for p in patterns:
    if p.strip().strip('"').rstrip(';') not in existing:
        new_lines.append("\t" + p)
new_body = "\n".join(new_lines)
if not new_body.endswith("\n"):
    new_body += "\n"
out = src[:m.start()] + head + new_body + tail + src[m.end():]
open(path, "w").write(out)
PY
        ok "Patched $UU_CONF (backup saved)."
    else
        ok "$UU_CONF already contains the patterns."
    fi
else
    warn "$UU_CONF not found — unattended-upgrades may not be installed."
fi

hdr "Done"
ok "Video recording should now work."
info "Try:  python record_mixed_outdoor.py <checkpoint> --steps 1500 --output-dir videos/test"
info ""
info "If you ever want to upgrade NVIDIA intentionally:"
info "  1) Stop any training: kill the python train.py process"
info "  2) sudo apt-mark unhold nvidia-* libnvidia-* libcuda*"
info "  3) sudo apt update && sudo apt upgrade"
info "  4) Reboot"
info "  5) Re-run this script to re-hold packages."
