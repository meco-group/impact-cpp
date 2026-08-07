#!/bin/bash
# Isolate CPU cores from the OS scheduler for real-time use.
# Run once before deploying; requires a reboot to take effect.
#
# Usage: ./setup_rt_cpu.sh [--count N] [--release-cpus]
#   --count N   number of cores to isolate (default: 2)
#   --release-cpus  remove isolcpus and restore all cores to the OS scheduler

set -e

COUNT=2
UNDO=0
while [[ $# -gt 0 ]]; do
    case $1 in
        --help|-h)
            echo "Usage: $0 [--count N] [--release-cpus]"
            echo "  --count N   number of cores to isolate (default: 2)"
            echo "  --release-cpus  remove isolcpus and restore all cores to the OS scheduler"
            echo "  --help, -h  show this help message"
            exit 0
            ;;
        --count) COUNT=$2; shift 2 ;;
        --release-cpus) UNDO=1; shift ;;
        *) echo "Unknown argument: $1"; exit 1 ;;
    esac
done

GRUB_FILE="/etc/default/grub"

if [[ $UNDO -eq 1 ]]; then
    if ! grep -qo 'isolcpus=[^ ]*' /proc/cmdline 2>/dev/null; then
        echo "isolcpus is not active. Nothing to undo."
        exit 0
    fi
    echo "This will remove isolcpus from $GRUB_FILE and restore all cores to the OS scheduler."
    echo "A reboot is required for the change to take effect."
    echo ""
    read -p "Proceed? [y/N] " -r
    echo ""
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then echo "Aborted."; exit 0; fi
    if [[ $EUID -ne 0 ]]; then echo "Root required. Re-running with sudo..."; exec sudo "$0" --release-cpus; fi
    python3 - "$GRUB_FILE" <<'EOF'
import re, sys
path = sys.argv[1]
content = open(path).read()
new_content = re.sub(r'( ?isolcpus=[^"\s]+)', '', content)
open(path, 'w').write(new_content)
EOF
    if command -v update-grub &>/dev/null; then
        update-grub
    elif command -v grub2-mkconfig &>/dev/null; then
        grub2-mkconfig -o /boot/grub2/grub.cfg
    else
        echo "Warning: could not find update-grub or grub2-mkconfig. Run it manually."
    fi
    echo ""
    echo "Done. Reboot to restore full scheduler access to all cores."
    exit 0
fi

NCPUS=$(nproc)

if [[ $COUNT -ge $NCPUS ]]; then
    echo "Error: requested $COUNT isolated cores but system only has $NCPUS."
    exit 1
fi

# Build the isolcpus list: last COUNT CPUs, e.g. "2,3" for COUNT=2 on a 4-core system.
ISOLCPUS=""
for ((i = NCPUS - COUNT; i < NCPUS; i++)); do
    ISOLCPUS="${ISOLCPUS:+$ISOLCPUS,}$i"
done

echo "System has $NCPUS CPUs. Cores to isolate: $ISOLCPUS"
echo ""

# Check if already configured
if grep -qo 'isolcpus=[^ ]*' /proc/cmdline 2>/dev/null; then
    CURRENT=$(grep -o 'isolcpus=[^ ]*' /proc/cmdline)
    echo "CPU isolation already active: $CURRENT"
    echo "Nothing to do."
    exit 0
fi

echo "This script will add 'isolcpus=$ISOLCPUS' to the kernel command line."
echo "This removes those cores from the OS scheduler, reducing jitter for"
echo "real-time threads."
echo ""
echo "File to modify: $GRUB_FILE"
echo "A reboot is required for the change to take effect."
echo ""
read -p "Proceed? [y/N] " -r
echo ""
if [[ ! $REPLY =~ ^[Yy]$ ]]; then
    echo "Aborted."
    exit 0
fi

if [[ $EUID -ne 0 ]]; then
    echo "Root required. Re-running with sudo..."
    exec sudo "$0" --count "$COUNT"
fi

if [[ ! -f "$GRUB_FILE" ]]; then
    echo "Error: $GRUB_FILE not found. Is grub installed?"
    exit 1
fi

# Add isolcpus to GRUB_CMDLINE_LINUX, preserving any existing parameters.
python3 - "$GRUB_FILE" "$ISOLCPUS" <<'EOF'
import re, sys
path, cpus = sys.argv[1], sys.argv[2]
content = open(path).read()

def inject(m):
    val = m.group(1)
    if 'isolcpus' in val:
        return m.group(0)  # already present, leave it
    sep = ' ' if val else ''
    return f'GRUB_CMDLINE_LINUX="{val}{sep}isolcpus={cpus}"'

new_content = re.sub(r'GRUB_CMDLINE_LINUX="([^"]*)"', inject, content)
if new_content == content:
    print("GRUB_CMDLINE_LINUX not found in grub file — edit manually.")
    sys.exit(1)
open(path, 'w').write(new_content)
EOF

# Update grub config
if command -v update-grub &>/dev/null; then
    update-grub
elif command -v grub2-mkconfig &>/dev/null; then
    grub2-mkconfig -o /boot/grub2/grub.cfg
else
    echo "Warning: could not find update-grub or grub2-mkconfig. Run it manually."
fi

echo ""
echo "Done. Reboot and verify with:"
echo "  cat /sys/devices/system/cpu/isolated"
