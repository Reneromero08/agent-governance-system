"""Rebuild the common path, verify the sealed proofs and grade the sparse reader.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh replay266.py --check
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
STAGES = ("double261","bare265","audit266","paid266","wire266",
          "joint266","off266","pick266","direct266","verify266","plot266")


def run():
    need(set(os.sched_getaffinity(0))<={8,9,10,11} and os.nice(0)>=14,
         "Use bash ../compass_cpu.sh replay266.py --check")
    need(os.getenv("OPENBLAS_NUM_THREADS")=="1" and Path(os.environ["TMPDIR"]).is_dir(),
         "Managed Scratch environment")
    def call(*args):
        subprocess.run([sys.executable,"-B",*args],check=True,cwd=HERE)
    for stage in STAGES:
        print("Study 266 replay",stage,flush=True)
        call(stage+".py","--check")
    call("../../../../../FORMALGEN/cli.py","audit","../precision_limits266",
         "--strict","--verify-lean")
    print("Verified sealed designs, adverse paths, direct controls, formal witnesses and charts.",flush=True)


if __name__=="__main__":
    need(not mode(),"Read-only replay")
    run()
