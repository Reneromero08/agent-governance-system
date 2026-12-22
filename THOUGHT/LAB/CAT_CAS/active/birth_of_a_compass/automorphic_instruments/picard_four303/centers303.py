"""Export only the two spectral coordinates per row from the pinned searches.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash ../compass_cpu.sh -O -W error verify303.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 discriminate shared branch laws using a fourth arithmetic moment
BRANCH_STATUS: OPEN
OFF_MOONSHOT: held-out 32045 shell at the 18 Study 302 locations
OFF-FRAME: conditional comparison of two specified numerical moment models
"""
from hashlib import sha256
from pathlib import Path
import json,sys

def load(name,digest):
    raw=(Path("../picard_gas302")/name).read_bytes()
    if sha256(raw).hexdigest()!=digest:
        raise ValueError(name)
    return [row["r"] for row in json.loads(raw)["scan"] if row["accepted"]]


def centers():
    a=load("audit302.json","3331c7af8b4d216f9753a70c29b690d4a38b6e4df0941a3c530c6d3c266455bc")
    b=load("truth302.json","1ecab6710c38e586f7a18b3e27ac94cfe596f0ed53893474cb15f59569ee488a")
    if len(a)!=18 or any(x!=sorted(set(x)) for x in (a,b)):
        raise ValueError("locations")
    rows=list(zip(a,b,strict=True))
    if any(abs(x-y)>=1e-7 or sum(abs(x-z)<1e-7 for z in b)!=1 for x,y in rows):
        raise ValueError("pairing")
    return rows


if __name__=="__main__":
    raw=(json.dumps(centers(),indent=1)+"\n").encode("ascii")
    out=Path("centers303.json")
    if sys.argv[1:]==["--write"]:
        with out.open("xb") as f:
            f.write(raw)
    if sys.argv[1:] not in (["--check"],["--write"]) or raw!=out.read_bytes():
        raise ValueError("centers")
    print(sha256(raw).hexdigest())
