"""Reproduce a shared solver failure without using any wave data.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh isolate264.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 isolate every recoverable finite wave zero from log magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves locations for finite waves under bounded observation error
"""

import json
import subprocess
import sys

from peel227 import mode,save,encoded,need,HERE


PROBE = """
import json
from scipy.optimize import linprog,OptimizeWarning
from warnings import catch_warnings,simplefilter
import sys

def test(first):
    with catch_warnings():
        simplefilter("ignore",OptimizeWarning)
        t = linprog([1.0],bounds=[(0,1)],method="highs" if first else "highs-ipm",
                    options={} if first else dict(threads=1,parallel=False))
        return [t.status,t.message]
print(json.dumps([test(v=="default") for v in sys.argv[1:]]))
"""


def run():
    def trial(*args):
        return json.loads(subprocess.check_output([sys.executable,"-B","-c",PROBE,*args],
                                                 cwd=HERE,text=True))
    mixed = trial("default","one")
    separate = trial("one","one")
    need(all(p[0]==0 for p in separate),"Isolated one-thread test failed")
    print(mixed,separate)
    return dict(mixed=mixed,separate=separate,reader_rejections_before_isolation=3,
                earlier_verifier="9fee8dc5e",format="solver status and message")


if __name__=="__main__":
    write = mode()
    save("isolate264.json",encoded(run()),write)
