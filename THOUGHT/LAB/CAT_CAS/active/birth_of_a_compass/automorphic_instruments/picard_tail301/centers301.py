"""Only the public coordinates pass from the committed Study 300 archive.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash ../compass_cpu.sh -O -W error verify301.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 can any admissible infinite odd expansion reverse the retained arithmetic pairing?
BRANCH_STATUS: OPEN
OFF_MOONSHOT: frozen Study 300 locations and all 48 relative reversals
OFF-FRAME: conditional analytic exclusion for bounded automorphic waves
"""
from pathlib import Path
from hashlib import sha256
from decimal import Decimal
import json,sys

def run():
    raw=Path("../picard_global300/audit300.json").read_bytes()
    digest=sha256(raw).hexdigest()
    if digest!="ba51a149554a0bacb77d38169d7bbfbfa8b5fd8e9d749b8d631a4d817e14f3e6":
        raise ValueError("primary archive")
    rows=json.loads(raw,parse_float=Decimal)["scan"]["free"]
    centers=[str(x["r"]) for x in rows if x["accepted"]]
    if len(centers)!=16 or centers!=sorted(set(centers)):
        raise ValueError("centers")
    out=Path("centers301.json")
    data=(json.dumps(centers,indent=1)+"\n").encode()
    if sys.argv[1:]==["--write"]:
        with out.open("xb") as f:
            f.write(data)
    if sys.argv[1:] not in (["--check"],["--write"]) or out.read_bytes()!=data:
        raise ValueError("replay")
    print(sha256(data).hexdigest())

if __name__=="__main__":
    run()
