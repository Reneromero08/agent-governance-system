"""Regenerate the anonymized data, forecasts, refusal history, labels and checks in order.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh replay260.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 certify a finite wave zero count from bounded log magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves a count of zeros on a selected contour
"""

import os
from pathlib import Path
import subprocess
import sys
from peel227 import HERE,need,mode

# One worker at a time. All subprocesses inherit the launcher's disk
# allocation, reduced priority, single-thread BLAS and CPU affinity.
STAGES = ("stimulus","posterior","contour","tight","local","truth","grade",
          "boundary","robust","test","plot","verify","margin","price")


def run():
    need(set(os.sched_getaffinity(0))<={8,9,10,11} and os.nice(0)>=14,
         "Use bash ../compass_cpu.sh replay260.py --check")
    need(os.getenv("OPENBLAS_NUM_THREADS")=="1" and Path(os.environ["TMPDIR"]).is_dir(),
         "Managed Scratch environment")
    def call(*args):
        subprocess.run([sys.executable,"-B",*args],check=True,cwd=HERE)
    for stage in STAGES:
        print("Study 260 replay",stage,flush=True)
        call(stage+"260.py","--check")
    call("../../../../../FORMALGEN/cli.py","audit","../precision_limits260",
         "--strict","--verify-lean")
    print("Verified numerical archive, controls, formal witnesses and charts.",flush=True)


if __name__=="__main__":
    need(not mode(),"Read-only replay")
    run()
