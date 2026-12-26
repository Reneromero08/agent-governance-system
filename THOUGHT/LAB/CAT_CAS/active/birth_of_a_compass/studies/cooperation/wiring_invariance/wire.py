"""Load the registered anonymous panel, instruments and deployment compiler.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 recover the addressed setting without decoding the hidden wiring
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synthetic binary hierarchies with local frequency lists and reliable calibration
OFF-FRAME: resolves the addressed private setting
"""
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
PREV = HERE.parent/"blind_deployment"
sys.path[:0] = [str(PREV), str(HERE.parent/"unknown_geometry")]

from groups import Panel, bits, insist
from calibrate import Calibration
from execution import Answer, Instruments, calibration_leaves, compile_policy, compiler, synthesize
from limits import exclude_calibration
from panels import Bench, bench, pop


def restricted(binary, mode):
    """Compile from the pinned solver in memory, adding one admissibility test."""
    field = {"clean": "s.clean", "equal": "live"}[mode]
    at = "let yes = live & mask;"
    original = (PREV/"deploy.rs").read_text(encoding="utf-8")
    insist(original.count(at) == 1, "Unexpected Rust question loop")
    code = original.replace(at, f"""
                if self.labels({field} & mask) & self.labels({field} & !mask) != 0 {{
                    continue;
                }}
                {at}""")
    dest = binary.with_name(mode)
    subprocess.run(["rustc", "--edition=2021", "-O", "-", "-o", str(dest)],
                   input=code.encode(), check=True)
    return dest
