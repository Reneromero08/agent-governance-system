"""Compare two independently computed enclosures after spatial reconstruction.

FRAME: calibration
CARRIER: software_orbit
REPRO: taskset -c 8-11 nice -n 14 python -B -O -W error grade.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: one certified odd eigenline, spatial Mellin integral and critical axis
OFF-FRAME: theory using supplied inversion and chamber on a previously occupied window
"""
import hashlib
import json
from pathlib import Path
import sys

from rebuild import require


def pinned(path,digest):
    raw = Path(path).read_bytes()
    require(hashlib.sha256(raw).hexdigest()==digest,path)
    return json.loads(raw)


def grade():
    data = pinned("spatial.json","9080bed57d3227a2e230dcf44c4c9a6d393bb8cd8458e2852b88760746b1412e")
    old = pinned("../picard_transport/challenge.json",
                 "2157b9b00e1421e32e8e057acdd12e8a5c6751ee634324aa62951a0d5257c064")
    require(data["scale"]==old["scale"],"units")
    def reverse(rect):
        return [[-r,-l] for l,r in rect]
    labels = old["enclosures"]+list(map(reverse,old["enclosures"]))
    def gaps(rect):
        return [max(max(a-d,c-b) for (a,b),(c,d) in zip(rect,other,strict=True))
                for other in labels]
    def allowed(rect):
        return [i for i,g in enumerate(gaps(rect)) if g<=0]
    contained = all(a<=c<=d<=b for (a,b),(c,d) in zip(labels[0],data["gas"],strict=True))
    return dict(scale=data["scale"],worlds=allowed(data["gas"]),contained=contained,
                signed_clearance=gaps(data["gas"]),reversed=allowed(reverse(data["gas"])),
                upper_sum_only=allowed(data["upper_sum_only"]))


if __name__=="__main__":
    value = grade()
    if sys.argv[1:]==["--check"]:
        require(value==json.loads(Path("grade.json").read_bytes()),"grade drift")
        print("Spatial comparison reproduced")
    else:
        require(len(sys.argv)==1,"usage [--check]")
        print(json.dumps(value,indent=1))
