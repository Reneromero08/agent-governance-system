"""Pass only the stable centers to the separate cosine reader.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash ../compass_cpu.sh locations294.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict even Hecke structure and local Euler factors from fresh odd Picard modes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: new numerical Picard candidates on 51.1 <= r < 54.1
OFF-FRAME: finite numerical spectral fits and three split primes
"""
import sys
from pathlib import Path
import json

sys.path.insert(0,str(Path(__file__).resolve().parent.parent/"one_digit"))
from design282 import check,save


if __name__=="__main__":
    rows = json.loads(Path("odd294.json").read_bytes())["rows"]
    r = [x["r"] for x in rows if "failure" not in x]
    check(r==sorted(set(r)) and all(51.1<=v<54.1 for v in r),"range")
    save("locations294.json",r)
    print(len(r),"stable odd centers")
