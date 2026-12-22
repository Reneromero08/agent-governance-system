"""Compare frozen reader decisions as exact wire bytes, preserving its read guard.

FRAME: calibration
CARRIER: software_orbit
REPRO: taskset -c 8-11 nice -n 14 python -B -O -W error check.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: infer complex Euler factors before testing scalar reflection
OFF-FRAME: known primes, at most two exceptional masks, supplied degree cap and gamma family
"""
import compass as c
import json,sys
from pathlib import Path

if __name__=="__main__":
    name=sys.argv[1]
    c.need(name in ("requests","answers"),"stage")
    ask=name=="requests"
    c.guard(["gas",name]+([] if ask else ["reply"]),name)
    rows=c.read("gas")
    values=([c.plan(row)[0] for row in rows] if ask else
            [c.predict(row,reply) for row,reply in zip(rows,c.read("reply"),strict=True)])
    wire=(json.dumps(values,separators=(",",":"))+"\n").encode()
    c.need(wire==Path(name+".json").read_bytes(),"wire drift")
    print(name,len(wire),"bytes identical")
