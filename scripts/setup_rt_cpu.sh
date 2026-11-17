#!/bin/bash
# Isolate CPU cores from the OS scheduler for real-time use.
# Run once before deploying; requires a reboot to take effect.
#
# This adds kernel cmdline parameters, all targeting the same set of
# isolated CPUs:
#   isolcpus=<cpus>     - remove cpus from the general SMP scheduler
#   nohz_full=<cpus>    - stop the periodic scheduler tick on those cpus
#   rcu_nocbs=<cpus>    - offload RCU callbacks off those cpus
#   irqaffinity=<cpus>  - set the DEFAULT irq affinity to the remaining
#                         (non-isolated) "housekeeping" cpus, so interrupts
#                         are steered away from the isolated cpus
#   idle=poll           - disable CPU idle (C-states); cores spin instead of
#                         sleeping, eliminating wake-from-idle exit latency
#                         at the cost of power/heat. Applies system-wide (no
#                         per-cpu list), can be skipped with --no-idle-poll.
#
# Note: irqaffinity= sets the default mask used at boot. Some drivers
# reassign their own IRQ affinity later at probe time, which this does not
# override. For a stronger guarantee, additionally steer
# /proc/irq/*/smp_affinity_list at runtime after boot.
#
# Note: idle=poll does not request or pin any frequency. It affects clocks
# only indirectly: cores spinning instead of idling consume the package
# power/thermal budget that turbo boost needs, so achievable turbo bins can
# be lower. Frequency selection is the cpufreq governor's job: after
# rebooting, run set_cpu_performance.sh to pin the isolated cores' governor
# to "performance" (a runtime setting, so reapply it after every boot).
#
# Usage: ./setup_rt_cpu.sh [--count N] [--no-idle-poll] [--release-cpus]
#   --count N       number of cores to isolate (default: 2)
#   --no-idle-poll  skip adding idle=poll (keeps CPU idle/C-states enabled)
#   --release-cpus  remove all of the above and restore full OS scheduling

set -e

COUNT=2
UNDO=0
IDLE_POLL=1
while [[ $# -gt 0 ]]; do
    case $1 in
        --help|-h)
            echo "Usage: $0 [--count N] [--no-idle-poll] [--release-cpus]"
            echo "  --count N       number of cores to isolate (default: 2)"
            echo "  --no-idle-poll  skip adding idle=poll (keeps CPU idle/C-states enabled)"
            echo "  --release-cpus  remove isolation params and restore all cores to the OS scheduler"
            echo "  --help, -h      show this help message"
            exit 0
            ;;
        --count) COUNT=$2; shift 2 ;;
        --no-idle-poll) IDLE_POLL=0; shift ;;
        --release-cpus) UNDO=1; shift ;;
        *) echo "Unknown argument: $1"; exit 1 ;;
    esac
done

GRUB_FILE="/etc/default/grub"

# Parameters we manage. Any of these being present in /proc/cmdline counts
# as "active" for detection purposes; undo strips all of them.
PARAM_NAMES=(isolcpus nohz_full rcu_nocbs irqaffinity idle)

any_param_active() {
    for p in "${PARAM_NAMES[@]}"; do
        if grep -qo "${p}=[^ ]*" /proc/cmdline 2>/dev/null; then
            return 0
        fi
    done
    return 1
}

if [[ $UNDO -eq 1 ]]; then
    if ! any_param_active; then
        echo "No isolation parameters are active. Nothing to undo."
        exit 0
    fi

    echo "This will remove the following from $GRUB_FILE, restoring all cores"
    echo "to the OS scheduler and default IRQ routing:"
    for p in "${PARAM_NAMES[@]}"; do
        echo "  - ${p}="
    done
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
for name in ("isolcpus", "nohz_full", "rcu_nocbs", "irqaffinity", "idle"):
    content = re.sub(rf'( ?{name}=[^"\s]+)', '', content)
open(path, 'w').write(content)
EOF

    if command -v update-grub &>/dev/null; then
        update-grub
    elif command -v grub2-mkconfig &>/dev/null; then
        grub2-mkconfig -o /boot/grub2/grub.cfg
    else
        echo "Warning: could not find update-grub or grub2-mkconfig. Run it manually."
    fi

    echo ""
    echo "Done. Reboot to restore full scheduler access and default IRQ routing to all cores."
    exit 0
fi

NCPUS=$(nproc)

if [[ $COUNT -ge $NCPUS ]]; then
    echo "Error: requested $COUNT isolated cores but system only has $NCPUS."
    echo "At least one core must be left for housekeeping (IRQs, ticks, RCU)."
    exit 1
fi

# Build the isolcpus/nohz_full/rcu_nocbs list: last COUNT CPUs, e.g. "2,3"
# for COUNT=2 on a 4-core system.
ISOLCPUS=""
for ((i = NCPUS - COUNT; i < NCPUS; i++)); do
    ISOLCPUS="${ISOLCPUS:+$ISOLCPUS,}$i"
done

# Housekeeping CPUs = complement of the isolated set. irqaffinity= gets this
# list, so interrupts default to running on the cores we're NOT isolating.
HOUSEKEEPING=""
for ((i = 0; i < NCPUS - COUNT; i++)); do
    HOUSEKEEPING="${HOUSEKEEPING:+$HOUSEKEEPING,}$i"
done

echo "System has $NCPUS CPUs."
echo "  Isolated (isolcpus/nohz_full/rcu_nocbs): $ISOLCPUS"
echo "  Housekeeping (irqaffinity):               $HOUSEKEEPING"
echo ""

if any_param_active; then
    echo "One or more isolation parameters are already active on /proc/cmdline:"
    for p in "${PARAM_NAMES[@]}"; do
        CURRENT=$(grep -o "${p}=[^ ]*" /proc/cmdline 2>/dev/null || true)
        [[ -n "$CURRENT" ]] && echo "  $CURRENT"
    done
    echo "Nothing to do. Use --release-cpus first if you want to reconfigure."
    exit 0
fi

echo "This script will add the following to the kernel command line:"
echo "  isolcpus=$ISOLCPUS"
echo "  nohz_full=$ISOLCPUS"
echo "  rcu_nocbs=$ISOLCPUS"
echo "  irqaffinity=$HOUSEKEEPING"
if [[ $IDLE_POLL -eq 1 ]]; then
    echo "  idle=poll"
fi
echo ""
echo "Together these remove the isolated cores from the general SMP scheduler,"
echo "stop the periodic timer tick on them, offload RCU callbacks off them,"
echo "and steer the default IRQ routing onto the remaining housekeeping cores."
if [[ $IDLE_POLL -eq 1 ]]; then
    echo "idle=poll additionally disables CPU C-states system-wide so cores spin"
    echo "instead of sleeping, removing wake-from-idle latency at the cost of"
    echo "continuous power draw and heat (use --no-idle-poll to skip this)."
fi
echo ""
echo "Note: irqaffinity= only sets the DEFAULT affinity applied at boot. Some"
echo "drivers re-pin their own IRQs later at probe time, which this will not"
echo "override. If you need a hard guarantee, also steer"
echo "/proc/irq/*/smp_affinity_list at runtime after boot."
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
    EXTRA_ARGS=()
    [[ $IDLE_POLL -eq 0 ]] && EXTRA_ARGS+=(--no-idle-poll)
    exec sudo "$0" --count "$COUNT" "${EXTRA_ARGS[@]}"
fi

if [[ ! -f "$GRUB_FILE" ]]; then
    echo "Error: $GRUB_FILE not found. Is grub installed?"
    exit 1
fi

# Add isolcpus/nohz_full/rcu_nocbs/irqaffinity(/idle=poll) to GRUB_CMDLINE_LINUX,
# preserving any existing parameters. Skips any that are already present
# (e.g. if a previous partial edit was left in place) rather than duplicating.
python3 - "$GRUB_FILE" "$ISOLCPUS" "$HOUSEKEEPING" "$IDLE_POLL" <<'EOF'
import re, sys
path, cpus, housekeeping, idle_poll = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]

new_params = [
    f"isolcpus={cpus}",
    f"nohz_full={cpus}",
    f"rcu_nocbs={cpus}",
    f"irqaffinity={housekeeping}",
]
if idle_poll == "1":
    new_params.append("idle=poll")

content = open(path).read()

def inject(m):
    val = m.group(1)
    to_add = [p for p in new_params if p.split('=')[0] not in val]
    if not to_add:
        return m.group(0)  # all already present, leave it
    sep = ' ' if val else ''
    return f'GRUB_CMDLINE_LINUX="{val}{sep}{" ".join(to_add)}"'

new_content = re.sub(r'GRUB_CMDLINE_LINUX="([^"]*)"', inject, content)
if new_content == content and not all(p.split('=')[0] in content for p in new_params):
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
echo "  cat /proc/cmdline"
echo "  cat /sys/devices/system/cpu/nohz_full   # if present on your kernel"
if [[ $IDLE_POLL -eq 1 ]]; then
    echo "  cat /sys/devices/system/cpu/cpuN/cpuidle/state*/disable   # should show 1 (disabled) for all states"
fi
echo ""
echo "After rebooting, run ./set_cpu_performance.sh to pin the isolated cores'"
echo "cpufreq governor to performance (a runtime setting reapplied every boot)."