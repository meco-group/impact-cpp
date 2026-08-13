#!/bin/bash
# Verify that the kernel cmdline parameters added by setup_rt_cpu.sh are
# actually active on the currently running kernel.
set -e

echo "=== /proc/cmdline ==="
cat /proc/cmdline
echo ""

echo "=== isolcpus / nohz_full (kernel-reported, cross-check vs cmdline) ==="
echo "isolated cpus:   $(cat /sys/devices/system/cpu/isolated 2>/dev/null || echo 'n/a')"
if [[ -f /sys/devices/system/cpu/nohz_full ]]; then
    echo "nohz_full cpus:  $(cat /sys/devices/system/cpu/nohz_full)"
else
    echo "nohz_full cpus:  n/a (not exposed by this kernel)"
fi
echo ""

echo "=== rcu_nocbs ==="
if grep -qo 'rcu_nocbs=[^ ]*' /proc/cmdline; then
    grep -o 'rcu_nocbs=[^ ]*' /proc/cmdline
else
    echo "rcu_nocbs not set on cmdline"
fi
echo ""

echo "=== irqaffinity (default IRQ affinity mask, hex) ==="
echo "default_smp_affinity: $(cat /proc/irq/default_smp_affinity)"
if grep -qo 'irqaffinity=[^ ]*' /proc/cmdline; then
    grep -o 'irqaffinity=[^ ]*' /proc/cmdline
else
    echo "irqaffinity not set on cmdline"
fi
echo ""

echo "=== idle=poll ==="
if grep -qo 'idle=poll' /proc/cmdline; then
    echo "idle=poll is set on cmdline (active for this boot)."
else
    echo "idle=poll is NOT set on cmdline."
fi
# With idle=poll the kernel never registers cpuidle C-states, so this
# directory is absent (or only lists the fake POLL state) when it's active.
if [[ -d /sys/devices/system/cpu/cpu0/cpuidle ]]; then
    echo "cpuidle states present (idle=poll likely NOT active):"
    for f in /sys/devices/system/cpu/cpu0/cpuidle/state*/name; do
        [[ -f "$f" ]] && echo "  $(cat "$f")"
    done
else
    echo "No cpuidle states registered for cpu0 (consistent with idle=poll)."
fi
echo ""

echo "=== cpufreq governor ==="
for f in /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor; do
    [[ -f "$f" ]] && echo "$(dirname "$(dirname "$f")" | xargs basename): $(cat "$f")"
done