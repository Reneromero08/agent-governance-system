"""Recover the exact centered input tape for the follow-up noise audit.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh replay251.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 infer prime invariants from odd angular magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: numerical Picard calibration on the existing 76 levels
OFF-FRAME: estimates coefficients under an unknown constant gain
"""

import json
from math import log
from levels240 import solve
from peel227 import digest,lock,mode,need,save
from picard230 import extend
from rerender251 import pack
from sample242 import seeds


def run(write):
    expected = json.loads(lock("rerender251.json"))["rows"]
    output = []
    for i,seed in enumerate(seeds()):
        w,error = solve(seed,26,62,256)
        need(max(error)<1e-8,"Sine calibration")
        row = pack(extend(w,31,q=228),64,4,((i*37)%83-41)*log(2))
        need(digest(row.tobytes())==expected[i]["64.4.1"]["digest"],"Wave replay")
        output.append(" ".join(map(str,row)))
        if i%12==0:
            print("Verified",i+1,flush=True)
    data = ("\n".join(output)+"\n").encode("ascii")
    save("dense251.txt",data,write)
    print("Replay",len(output),digest(data))


if __name__=="__main__":
    run(mode())
