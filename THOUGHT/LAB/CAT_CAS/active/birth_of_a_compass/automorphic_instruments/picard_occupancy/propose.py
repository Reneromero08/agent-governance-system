"""Generate an untrusted candidate without loading any archived wave.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash ../compass_cpu.sh -O -W error verify.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: Dirichlet spectral inclusion at the first frozen Study 301 location
OFF-FRAME: one existence proof, no search, optimization or new training data
"""
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path("../one_digit").resolve()))
from levels240 import solve


def propose():
    center = json.loads(Path("../picard_tail301/centers301.json").read_text())[0]
    wave, _ = solve(center, 34, 76, 448)
    coefficients = wave.coef[wave.u**2 + wave.v**2 <= 30**2]
    return dict(r=format(wave.k.r, ".16f"),
                coefficients=[format(v, ".18f") for v in coefficients])


if __name__ == "__main__":
    print(json.dumps(propose(), indent=1))
