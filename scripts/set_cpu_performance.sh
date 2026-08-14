#!/bin/bash
# Pin the cpufreq governor to "performance" on the cores isolated by
# setup_rt_cpu.sh. This is a runtime sysfs setting, not a boot parameter,
# so it resets to the distro default on every reboot and must be rerun
# after each boot (e.g. from a login script, cron @reboot, or by hand).
#
# Usage: ./set_cpu_performance.sh [--restore]
#   --restore   reset all cpus back to a dynamic (non-performance) governor
set -e

RESTORE=0
while [[ $# -gt 0 ]]; do
    case $1 in
        --help|-h)
            echo "Usage: $0 [--restore]"
            echo "  --restore   reset all cpus back to a dynamic (non-performance) governor"
            echo "  --help, -h  show this help message"
            exit 0
            ;;
        --restore) RESTORE=1; shift ;;
        *) echo "Unknown argument: $1"; exit 1 ;;
    esac
done

if [[ $EUID -ne 0 ]]; then
    echo "Root required. Re-running with sudo..."
    EXTRA_ARGS=(); [[ $RESTORE -eq 1 ]] && EXTRA_ARGS+=(--restore)
    exec sudo "$0" "${EXTRA_ARGS[@]}"
fi

# Write $1 (governor name) to scaling_governor for each cpu number in the
# list $2 (comma-separated, may contain ranges like "6-7" as read back from
# /sys/devices/system/cpu/isolated). No-op per-cpu if cpufreq isn't exposed.
set_cpu_governor() {
    local governor="$1" cpus_csv="$2" part start end i f
    IFS=',' read -ra parts <<< "$cpus_csv"
    for part in "${parts[@]}"; do
        if [[ "$part" == *-* ]]; then
            start="${part%-*}"; end="${part#*-}"
        else
            start="$part"; end="$part"
        fi
        for ((i = start; i <= end; i++)); do
            f="/sys/devices/system/cpu/cpu${i}/cpufreq/scaling_governor"
            [[ -f "$f" ]] && echo "$governor" > "$f"
        done
    done
}

# Pick a sane non-performance governor to fall back to: prefer schedutil/
# ondemand (dynamic scaling) and fall back to whatever is available.
default_governor() {
    local avail="/sys/devices/system/cpu/cpu0/cpufreq/scaling_available_governors"
    local g
    if [[ -f "$avail" ]]; then
        for g in schedutil ondemand powersave; do
            grep -qw "$g" "$avail" && { echo "$g"; return; }
        done
        awk '{print $1}' "$avail"
    else
        echo "powersave"
    fi
}

if [[ $RESTORE -eq 1 ]]; then
    ALL_CPUS=$(seq -s, 0 $(($(nproc) - 1)))
    GOV=$(default_governor)
    set_cpu_governor "$GOV" "$ALL_CPUS"
    echo "Restored all cpus to the '$GOV' governor."
    exit 0
fi

ISOLATED=$(cat /sys/devices/system/cpu/isolated 2>/dev/null || true)
if [[ -z "$ISOLATED" ]]; then
    echo "No isolated cpus found (/sys/devices/system/cpu/isolated is empty)."
    read -p "Set the 'performance' governor on ALL cpus instead? [y/N] " -r
    echo ""
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        echo "Aborted."
        exit 1
    fi
    ISOLATED=$(seq -s, 0 $(($(nproc) - 1)))
fi

set_cpu_governor performance "$ISOLATED"
echo "Set 'performance' governor on cpus: $ISOLATED"
echo "Verify with: cat /sys/devices/system/cpu/cpuN/cpufreq/scaling_governor"
