#!/bin/bash
# TRACK I topology sweep: all 12 directional pairs among isolated cores 2,3,4,5.
# Uses the validated slot2 binary. 24 trials per pair. 3 seeds each.
set -u
cd /root/slot2_pdn

TRIALS=24
SLOT_S=0.5
READ_HZ=4000
SEEDS="0 1 2"
OUTDIR="/root/topology_sweep"
mkdir -p "$OUTDIR"

PAIRS="2:3 2:4 2:5 3:2 3:4 3:5 4:2 4:3 4:5 5:2 5:3 5:4"

echo "=== TRACK I TOPOLOGY SWEEP ==="
date +%s
for pair in $PAIRS; do
  v="${pair%%:*}"
  s="${pair##*:}"
  for seed in $SEEDS; do
    T=$(cat /sys/class/hwmon/hwmon0/temp1_input 2>/dev/null)
    echo "--- v$v s$s seed=$seed T=${T}mC ---"
    out="$OUTDIR/v${v}_s${s}_seed${seed}.csv"
    ./slot2 --mode matrix --victim "$v" --sender "$s" --seed "$seed" \
            --trials "$TRIALS" --slot-s "$SLOT_S" --read-hz "$READ_HZ" \
            --out-csv "$out" 2>"$OUTDIR/v${v}_s${s}_seed${seed}.log"
    rc=$?
    rows=$(grep -vc '^#' "$out" 2>/dev/null || echo 0)
    echo "  rc=$rc rows=$rows"
    T2=$(cat /sys/class/hwmon/hwmon0/temp1_input 2>/dev/null)
    if [ "${T2:-0}" -gt 60000 ]; then echo "  cooling..."; sleep 20; fi
  done
done
date +%s
echo "=== TOPOLOGY SWEEP DONE ==="
wc -l "$OUTDIR"/*.csv
