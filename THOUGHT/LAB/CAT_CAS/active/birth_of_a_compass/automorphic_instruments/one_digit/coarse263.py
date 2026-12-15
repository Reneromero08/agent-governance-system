"""Freeze the refinement policy from the paid coarse log measurements alone.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh coarse263.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 isolate every recoverable finite wave zero from log magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves locations for finite waves under bounded observation error
"""

from signed263 import run,SRC
from peel227 import need,lock,digest,save,encoded,mode

INPUTS = SRC+("coarse263.py","pilot262.json","scout262.json","pack262.json")


if __name__=="__main__":
    write = mode()
    src = {f:digest(lock(f)) for f in INPUTS}
    save("coarse263.json",encoded(dict(inputs=src,**run(24))),write)
