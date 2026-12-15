"""Replay both resolutions, signed and directional grades and offset challenges.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh replay263.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 isolate every recoverable finite wave zero from log magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves locations for finite waves under bounded observation error
"""

import os
from pathlib import Path
import subprocess
import sys
from peel227 import HERE,need,mode

# One worker at a time. All subprocesses inherit the launcher's disk
# allocation, reduced priority, single-thread BLAS and CPU affinity.
STAGES = ("stimulus260","double261","pack262","pilot262","scout262","coarse263",
          "centroid262","posterior260","fine262","fine263","truth260","grade261","grade263",
          "gain263","opt263","challenge263","tilt263","check263","verify263","plot263")


def run():
    need(set(os.sched_getaffinity(0))<={8,9,10,11} and os.nice(0)>=14,
         "Use bash ../compass_cpu.sh replay263.py --check")
    need(os.getenv("OPENBLAS_NUM_THREADS")=="1" and Path(os.environ["TMPDIR"]).is_dir(),
         "Managed Scratch environment")
    def call(*args):
        subprocess.run([sys.executable,"-B",*args],check=True,cwd=HERE)
    for stage in STAGES:
        print("Study 263 replay",stage,flush=True)
        call(stage+".py","--check")
    call("../../../../../FORMALGEN/cli.py","audit","../precision_limits263",
         "--strict","--verify-lean")
    print("Verified numerical archive, controls, formal witnesses and charts.",flush=True)


if __name__=="__main__":
    need(not mode(),"Read-only replay")
    run()
