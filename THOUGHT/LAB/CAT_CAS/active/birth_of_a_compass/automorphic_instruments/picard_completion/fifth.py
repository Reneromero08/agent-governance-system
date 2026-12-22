"""The same odd certificate at the next index.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: infer the completion shift from independent gas and unfolded spatial measurements
OFF-FRAME: full Gaussian inputs, fixed pure harmonic, certified cusp windows
"""
from pathlib import Path
import sys
sys.path.insert(0,str(Path("../picard_clock").resolve()))
import occupy
occupy.INDEX=4
if __name__=="__main__":
    if "--propose" in sys.argv:
        occupy.propose()
    else:
        occupy.certify()
