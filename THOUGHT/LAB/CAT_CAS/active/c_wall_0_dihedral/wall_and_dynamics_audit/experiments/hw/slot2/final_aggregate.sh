#!/bin/bash
set -u
cd /root/slot2_pdn
echo "=== final aggregator: waiting for all_done.marker ==="
while [ ! -f /root/slot2_pdn/matrix/all_done.marker ]; do sleep 30; done
echo "=== marker found; scoring every run + controls ==="
# per-run analyze
for f in /root/slot2_pdn/matrix/matrix_v*s*_seed*.csv; do
  b=$(basename "$f" .csv)
  python3 slot2_pdn_analyze.py "$f" "/root/slot2_pdn/matrix/${b}.json" > /dev/null 2>&1
done
# aggregate (requires >=2 pairs, 6/6, null controls)
python3 aggregate.py /root/slot2_pdn/matrix /root/slot2_pdn/matrix/aggregate.json > /root/slot2_pdn/matrix/aggregate.txt 2>&1
python3 finalize.py /root/slot2_pdn/matrix/aggregate.json /root/slot2_pdn/result_slot2_pdn.json >> /root/slot2_pdn/matrix/aggregate.txt 2>&1
# cleanup /tmp
rm -f /tmp/slot2_hs_* 2>/dev/null
echo "FINAL_AGG_DONE" > /root/slot2_pdn/matrix/final_agg.marker
echo "=== AGGREGATE ==="; cat /root/slot2_pdn/matrix/aggregate.txt
