#!/usr/bin/env bash
set -euo pipefail

TARGET_BIN="${1:-./build/double_integrator_example}"
OUTPUT_MASSIF="massif.out"
OUTPUT_REPORT="massif_report.txt"

if [ ! -f "$TARGET_BIN" ]; then
    echo "Error: Binary '$TARGET_BIN' not found."
    exit 1
fi

echo "=== Step 1: Running Valgrind Massif ==="
# Added --detailed-freq=1 to force Massif to record detailed stack info on every snapshot
valgrind --tool=massif \
         --stacks=yes \
         --detailed-freq=1 \
         --massif-out-file="$OUTPUT_MASSIF" \
         "$TARGET_BIN"

echo "=== Step 2: Generating Text Report ==="
ms_print "$OUTPUT_MASSIF" > "$OUTPUT_REPORT"
echo "Report written to $OUTPUT_REPORT"

echo "=== Step 3: Peak Stack Usage Across ALL Snapshots ==="
# Parse column 6 (stacks(B)) from the ms_print table in massif_report.txt
PEAK_STACK=$(awk '
    /^ *[0-9]+/ {
        # Clean comma formatting from numbers if present
        gsub(",", "", $6);
        if ($6 ~ /^[0-9]+$/ && $6 > max) {
            max = $6;
        }
    }
    END { print max+0 }
' "$OUTPUT_REPORT")

if [ "$PEAK_STACK" -gt 0 ]; then
    python3 -c "print(f'True Peak Stack Recorded: { $PEAK_STACK } bytes ({ $PEAK_STACK / 1024 :.2f} KB)')"
else
    echo "Warning: Stack usage was below Massif tracking threshold or recorded as 0."
fi