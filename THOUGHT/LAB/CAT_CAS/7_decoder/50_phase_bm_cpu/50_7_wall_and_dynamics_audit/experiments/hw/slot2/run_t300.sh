#!/bin/bash
# SLOT 2 PDN DEFINITIVE run: trials=300/mode to power the rvp centroid gate.
# Both pairs x 6 seeds + null controls at matched trials. Fanless box: generous cooldowns.
set -u
cd /root/slot2_pdn
TRIALS=300
SLOT_S=0.5
READ_HZ=4000
SEEDS="0 1 2 3 4 5"
PAIRS="2:3 4:5"
OUTDIR=/root/slot2_pdn/matrix
mkdir -p "$OUTDIR"
echo "=== SLOT2 DEFINITIVE trials=$TRIALS pairs=[$PAIRS] seeds=[$SEEDS] start=$(date +%s) ==="
for pair in $PAIRS; do
  v="${pair%%:*}"; s="${pair##*:}"
  for seed in $SEEDS; do
    T=$(cat /sys/class/hwmon/hwmon0/temp1_input 2>/dev/null)
    echo "--- v$v:s$s seed=$seed preT=${T}mC $(date +%H:%M:%S) ---"
    out="$OUTDIR/matrix_v${v}s${s}_seed${seed}.csv"
    ./slot2 --mode matrix --victim "$v" --sender "$s" --seed "$seed" \
            --trials "$TRIALS" --slot-s "$SLOT_S" --read-hz "$READ_HZ" \
            --out-csv "$out" 2>"$OUTDIR/matrix_v${v}s${s}_seed${seed}.log"
    echo "  rc=$? rows=$(grep -vc "^#" "$out" 2>/dev/null)"
    # fanless cooldown: always rest, longer if warm
    T2=$(cat /sys/class/hwmon/hwmon0/temp1_input 2>/dev/null)
    if [ "${T2:-0}" -gt 58000 ]; then echo "  cooling hard (T=${T2}mC)"; sleep 45; else sleep 20; fi
  done
done
echo "=== sweep done; controls at trials=$TRIALS ==="
./slot2ctrl --mode matrix --victim 2 --sender 3 --seed 0 --trials "$TRIALS" --slot-s "$SLOT_S" \
  --read-hz "$READ_HZ" --silent --out-csv "$OUTDIR/control_silent.csv" 2>"$OUTDIR/control_silent.log"
echo "  silent rc=$? rows=$(grep -vc "^#" "$OUTDIR/control_silent.csv")"
sleep 30
./slot2ctrl --mode matrix --victim 2 --sender 3 --seed 0 --trials "$TRIALS" --slot-s "$SLOT_S" \
  --read-hz "$READ_HZ" --scramble-drive --out-csv "$OUTDIR/control_scramble.csv" 2>"$OUTDIR/control_scramble.log"
echo "  scramble rc=$? rows=$(grep -vc "^#" "$OUTDIR/control_scramble.csv")"
echo "ALL_DONE" > "$OUTDIR/all_done.marker"
echo "=== scoring ==="
for f in "$OUTDIR"/matrix_v*s*_seed*.csv; do
  b=$(basename "$f" .csv)
  python3 slot2_pdn_analyze.py "$f" "$OUTDIR/${b}.json" > /dev/null 2>&1
done
python3 aggregate.py "$OUTDIR" "$OUTDIR/aggregate.json" > "$OUTDIR/aggregate.txt" 2>&1
python3 finalize.py "$OUTDIR/aggregate.json" /root/slot2_pdn/result_slot2_pdn.json >> "$OUTDIR/aggregate.txt" 2>&1
rm -f /tmp/slot2_hs_* 2>/dev/null
echo "FINAL_AGG_DONE end=$(date +%s)" > "$OUTDIR/final_agg.marker"
echo "=== DEFINITIVE DONE ==="; cat "$OUTDIR/aggregate.txt"
