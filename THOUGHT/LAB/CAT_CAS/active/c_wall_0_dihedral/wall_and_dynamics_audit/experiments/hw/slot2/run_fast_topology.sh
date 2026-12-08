#!/bin/bash
# Fast topology sweep: 12 pairs, 1 seed each, 12 trials.
set -u
cd /root/slot2_pdn
TRIALS=12 ; SLOT_S=0.5 ; READ_HZ=4000 ; SEED=42
OUTDIR=/root/topology_sweep ; mkdir -p $OUTDIR
PAIRS="2:3 2:4 2:5 3:2 3:4 3:5 4:2 4:3 4:5 5:2 5:3 5:4"
echo "FAST TOPOLOGY SWEEP pairs=[$PAIRS] seed=$SEED"
for pair in $PAIRS; do
  v="${pair%%:*}"; s="${pair##*:}"
  T=$(cat /sys/class/hwmon/hwmon0/temp1_input 2>/dev/null)
  out="$OUTDIR/v${v}_s${s}.csv"
  echo "  v$v s$s ..."
  ./slot2 --mode matrix --victim "$v" --sender "$s" --seed "$SEED" \
          --trials "$TRIALS" --slot-s "$SLOT_S" --read-hz "$READ_HZ" \
          --out-csv "$out" 2>$OUTDIR/v${v}_s${s}.log
  rc=$?; rows=$(grep -vc '^#' "$out" 2>/dev/null || echo 0)
  echo "    rc=$rc rows=$rows T=${T}mC"
done
echo DONE; wc -l "$OUTDIR"/*.csv
