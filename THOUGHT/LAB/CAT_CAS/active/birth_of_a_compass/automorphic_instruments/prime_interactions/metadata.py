"""Check that the only changes to both frozen inputs are corrected frame comments.

FRAME: calibration
CARRIER: software_orbit
REPRO: taskset -c 8-11 nice -n 14 python -B -O -W error fricke.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: compute the joint kernel on full cusp spaces
OFF-FRAME: even weight twelve, trivial character, Fricke sign fixed and known level
"""
from pathlib import Path
from hashlib import sha256

prefix=("OFF_MOONSHOT: infer and challenge unmeasured dilation directions across gas and space\n"
        "OFF-FRAME: one exceptional prime, bounded signed real copies and a quadratic base, gas and spatial oracles")
for pin in ("freeze","joint"):
    for line in Path(pin+".original").read_text().splitlines():
        digest,name=line.split()
        b=Path(name).read_bytes()
        if name in ("PLAN.md","JOINT.md","reader.py","source.py","corners.py","corners_source.py"):
            tag="OFF_MOONSHOT:" if pin=="joint" else "OFF-MOONSHOT:"
            b=b.replace(b"OFF_MOONSHOT:",(prefix+tag).encode(),1)
        if name=="JOINT.md":
            b=b.replace(b"No further tuning.\n",b"No further tuning. \n")
        if sha256(b).hexdigest()!=digest:
            raise ValueError("drift "+name)
