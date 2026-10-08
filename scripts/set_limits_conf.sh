#!/bin/bash
# Add real-time resource limits for the current user to /etc/security/limits.conf
# This enables rootless podman/docker containers to use:
#   - memlock unlimited (for mlockall in real-time loops)
#   - rtprio 99         (for SCHED_FIFO real-time scheduling)
#
# Run with: sudo ./set_limits_conf.sh

set -euo pipefail

if [[ $EUID -ne 0 ]]; then
    echo "This script must be run as root (sudo)." >&2
    exit 1
fi

USER="${SUDO_USER:-$(whoami)}"
LIMITS_FILE="/etc/security/limits.conf"

if [[ -z "$USER" || "$USER" == "root" ]]; then
    echo "Could not determine the non-root user. Run with: sudo $0" >&2
    exit 1
fi

echo "Adding resource limits for user '$USER' to $LIMITS_FILE ..."

# Build the new entries block
NEW_ENTRIES=""
for entry in \
    "$USER soft memlock unlimited" \
    "$USER hard memlock unlimited" \
    "$USER soft rtprio 99" \
    "$USER hard rtprio 99"; do

    if grep -qF "$entry" "$LIMITS_FILE" 2>/dev/null; then
        echo "  Already present: $entry"
    else
        NEW_ENTRIES+="$entry"$'\n'
        echo "  Added: $entry"
    fi
done

# Insert before the "# End of file" marker if there are new entries
if [[ -n "$NEW_ENTRIES" ]]; then
    # Remove trailing newline
    NEW_ENTRIES="${NEW_ENTRIES%$'\n'}"
    # Use awk to insert before "# End of file"
    awk -v insert="$NEW_ENTRIES" '
        /^# End of file/ { print insert }
        { print }
    ' "$LIMITS_FILE" > "${LIMITS_FILE}.tmp" && mv "${LIMITS_FILE}.tmp" "$LIMITS_FILE"
fi

echo ""
echo "Done. Log out and back in for changes to take effect, then verify with: ulimit -l -r"
