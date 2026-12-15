"""Recheck the complete solver chain, including both terminal fault trials.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: reproduce the ordered digest, all occupied stage boundaries and the final retry
BRANCH_STATUS: OPEN
OFF_MOONSHOT: full signed-triple solver with witness readout
CARRIER: catalytic_tape
GEOMETRY: two 4096-word tapes, at most 600 variables and 4096 triples
TAPE-NATIVE LOOP: update signed messages in order, unwind each stage and verify the occupied tape
REPRO: nice -n 15 ionice -c 3 repository Python -B -W error v16/verify_cavity_chain.py
HARDWARE DEPENDENCY: Linux x86-64, GCC and libLLVM 21.1 for native checks
"""

import json

import cavity_frontier as frontier
import cavity_chain as chain
from cavity_build import z,require,digest,HERE

PIN="9e673a24ed6a3101270609b67cd7071543777b522992ec27d682c11beb82b261"
PARENT="906b6ae8eab931a56b632622c55c37e8730deabae7bb66f73ba91341cd92bc23"


def check():
    record=json.loads(z.build.pin(HERE/"cavity_chain.json",PIN))
    ledger=json.loads(z.build.pin(HERE/"cavity_frontier.json",PARENT))
    for doc in (record,ledger):
        for k,v in doc["sources"].items():
            z.build.pin(HERE/k,v)
    require(record["calls"]==chain.TOTAL==1000000 and record["stages"]==2*record["calls"] and
            record["sweeps"]==record["live"]==12*chain.TOTAL and record["matched_samples"]==139 and
            record["offsets"]==3992 and record["image"]["source"]==digest(chain.source().encode()),"Chain shape")
    repeat=chain.run()
    def answer(r):
        return {k:v for k,v in r.items() if k!="max_rss_kib" and not k.endswith("_ns")}
    require(answer(record)==answer(repeat),"Endurance replay")
    return record["trace"]


if __name__=="__main__":
    print("PASS",check())
