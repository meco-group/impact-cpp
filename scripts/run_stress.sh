#!/bin/bash
# run_stress.sh — reproducible background load generator for RT jitter benchmarks.
#
# Run this IN PARALLEL with your control-loop executable, not instead of it.
# By default all workers are left UNPINNED on purpose: the OS scheduler
# decides where they land. In a baseline (no isolcpus) run they can land
# anywhere, including your control thread's core. In an isolated-cpu run,
# isolcpus mechanically excludes them from the isolated cores — that
# exclusion IS the mechanism under test, so don't taskset the load away
# from your RT core yourself; let isolation do it (or not, in baseline).
#
# Usage:
#   ./run_stress.sh [options]
#
# Options:
#   --duration SEC       How long to run (default: 300)
#   --cpu-workers N       Number of CPU-spin workers (default: 2 * nproc,
#                          i.e. oversubscribed — same value regardless of
#                          how many cores you isolate, so offered load is
#                          held constant across conditions)
#   --no-cpu               Disable CPU-spin stress
#   --no-mem                Disable cache/memory-bandwidth stress (stream + vm)
#   --no-io                 Disable disk I/O stress
#   --no-net                Disable network stress
#   --iodir DIR             Scratch dir for I/O stress (default: ./stress_io_tmp)
#   --net-target HOST        Run iperf3 client against HOST instead of local sock stress
#   --adversarial-core N     ALSO taskset one extra CPU worker onto core N.
#                             Use this to deliberately violate isolation as a
#                             robustness/limitations check — NOT for normal runs.
#   --label NAME              Free-text label written into the run log
#                              (e.g. "baseline" / "optimized")
#   --help, -h                Show this help
#
# Exits (and kills all children) after --duration seconds, or immediately on
# Ctrl-C / SIGTERM.

set -uo pipefail

DURATION=300
CPU_WORKERS=$(( $(nproc) * 2 ))
DO_CPU=1
DO_MEM=1
DO_IO=1
DO_NET=1
IODIR="./stress_io_tmp"
NET_TARGET=""
ADVERSARIAL_CORE=""
LABEL="unlabeled"

while [[ $# -gt 0 ]]; do
    case $1 in
        --help|-h)
            sed -n '2,30p' "$0" | sed 's/^# \{0,1\}//'
            exit 0
            ;;
        --duration) DURATION=$2; shift 2 ;;
        --cpu-workers) CPU_WORKERS=$2; shift 2 ;;
        --no-cpu) DO_CPU=0; shift ;;
        --no-mem) DO_MEM=0; shift ;;
        --no-io) DO_IO=0; shift ;;
        --no-net) DO_NET=0; shift ;;
        --iodir) IODIR=$2; shift 2 ;;
        --net-target) NET_TARGET=$2; shift 2 ;;
        --adversarial-core) ADVERSARIAL_CORE=$2; shift 2 ;;
        --label) LABEL=$2; shift 2 ;;
        *) echo "Unknown argument: $1"; exit 1 ;;
    esac
done

if ! command -v stress-ng &>/dev/null; then
    echo "Error: stress-ng not found. Install it first (e.g. apt install stress-ng)."
    exit 1
fi

mkdir -p "$IODIR"

TIMESTAMP=$(date -Iseconds)
LOGFILE="stress_run_${LABEL}_$(date +%Y%m%d_%H%M%S).log"

PIDS=()

cleanup() {
    echo ""
    echo "Stopping stress workers..."
    for pid in "${PIDS[@]}"; do
        kill "$pid" 2>/dev/null
    done
    wait 2>/dev/null
    rm -rf "$IODIR"
    echo "Done. Log: $LOGFILE"
}
trap cleanup EXIT INT TERM

{
    echo "=== run_stress.sh ==="
    echo "timestamp:        $TIMESTAMP"
    echo "label:             $LABEL"
    echo "duration_s:        $DURATION"
    echo "nproc:             $(nproc)"
    echo "cpu_workers:       $([[ $DO_CPU -eq 1 ]] && echo "$CPU_WORKERS (unpinned)" || echo "disabled")"
    echo "mem_stress:        $([[ $DO_MEM -eq 1 ]] && echo enabled || echo disabled)"
    echo "io_stress:         $([[ $DO_IO -eq 1 ]] && echo "enabled (dir=$IODIR)" || echo disabled)"
    echo "net_stress:        $([[ $DO_NET -eq 1 ]] && echo "enabled (target=${NET_TARGET:-local sock stress})" || echo disabled)"
    echo "adversarial_core:  ${ADVERSARIAL_CORE:-none}"
    echo "isolated_cpus:     $(cat /sys/devices/system/cpu/isolated 2>/dev/null || echo "n/a")"
    echo "cmdline:           $(cat /proc/cmdline)"
    echo "======================"
} | tee "$LOGFILE"

echo ""
echo "Starting stress workers (unpinned unless --adversarial-core is set)..."

# --- CPU spin load, deliberately oversubscribed and unpinned ---
if [[ $DO_CPU -eq 1 ]]; then
    stress-ng --cpu "$CPU_WORKERS" --cpu-method all --timeout "${DURATION}s" &
    PIDS+=($!)
    echo "  [cpu]  $CPU_WORKERS workers, unpinned, pid $!"
fi

# --- Cache / memory bandwidth pressure. This is NOT stopped by isolcpus —
# isolated cores still share LLC and memory bandwidth with housekeeping
# cores, so this is the axis that shows isolation's limits, not just its wins. ---
if [[ $DO_MEM -eq 1 ]]; then
    stress-ng --stream "$(nproc)" --vm 2 --vm-bytes 25% --timeout "${DURATION}s" &
    PIDS+=($!)
    echo "  [mem]  stream+vm workers, unpinned, pid $!"
fi

# --- Disk I/O load, to generate genuine block-device interrupts ---
if [[ $DO_IO -eq 1 ]]; then
    stress-ng --iomix 2 --iomix-bytes 512M --temp-path "$IODIR" --timeout "${DURATION}s" &
    PIDS+=($!)
    echo "  [io]   iomix workers, unpinned, pid $!"
fi

# --- Network load, to generate NIC interrupts (this is the axis that
# exercises irqaffinity= — CPU/mem stress alone barely touches it) ---
if [[ $DO_NET -eq 1 ]]; then
    if [[ -n "$NET_TARGET" ]] && command -v iperf3 &>/dev/null; then
        iperf3 -c "$NET_TARGET" -t "$DURATION" &
        PIDS+=($!)
        echo "  [net]  iperf3 client -> $NET_TARGET, pid $!"
    else
        [[ -n "$NET_TARGET" ]] && echo "  [net]  iperf3 not found, falling back to local sock stress"
        stress-ng --sock 2 --sock-domain ipv4 --timeout "${DURATION}s" &
        PIDS+=($!)
        echo "  [net]  local sock stress, unpinned, pid $!"
    fi
fi

# --- Optional deliberate isolation violation, for a robustness/limitations
# check. Off by default; only runs if you explicitly pass --adversarial-core. ---
if [[ -n "$ADVERSARIAL_CORE" ]]; then
    taskset -c "$ADVERSARIAL_CORE" stress-ng --cpu 1 --cpu-method all --timeout "${DURATION}s" &
    PIDS+=($!)
    echo "  [ADVERSARIAL] 1 worker forced onto core $ADVERSARIAL_CORE, pid $!"
fi

echo ""
echo "Running for ${DURATION}s. Start/observe your control-loop executable now."
echo "Ctrl-C to stop early."
echo ""

sleep "$DURATION"