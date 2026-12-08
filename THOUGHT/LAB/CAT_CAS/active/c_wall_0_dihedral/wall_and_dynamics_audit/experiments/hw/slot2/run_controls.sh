#!/bin/bash
set -u
cd /root/slot2_pdn
OUTDIR=/root/slot2_pdn/matrix
SWEEP_PID="$1"
echo "=== CONTROLS: waiting for sweep pid $SWEEP_PID to finish ==="
while kill -0 "$SWEEP_PID" 2>/dev/null; do sleep 20; done
echo "=== sweep done; running negative controls ==="
# silent: sender drives nothing -> must sit at chance
./slot2ctrl --mode matrix --victim 2 --sender 3 --seed 0 --trials 48 --slot-s 0.5 \
  --read-hz 4000 --silent --out-csv "$OUTDIR/control_silent.csv" 2>"$OUTDIR/control_silent.log"
echo "  silent rc=$? rows=$(grep -vc "^#" "$OUTDIR/control_silent.csv")"
sleep 10
# scramble: sender drives a decoy schedule the receiver does not know -> must collapse
./slot2ctrl --mode matrix --victim 2 --sender 3 --seed 0 --trials 48 --slot-s 0.5 \
  --read-hz 4000 --scramble-drive --out-csv "$OUTDIR/control_scramble.csv" 2>"$OUTDIR/control_scramble.log"
echo "  scramble rc=$? rows=$(grep -vc "^#" "$OUTDIR/control_scramble.csv")"
echo "ALL_DONE" > "$OUTDIR/all_done.marker"
echo "=== CONTROLS DONE ==="
