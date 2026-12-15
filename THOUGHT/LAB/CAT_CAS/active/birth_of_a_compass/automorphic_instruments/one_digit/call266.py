"""Run the unchanged reader on the single shared column alone.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh call266.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 isolate every recoverable finite wave zero from log magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves locations for finite waves under bounded observation error
"""

from pick266 import decide
from grade254 import load
from peel227 import mode,save,encoded,lock,digest

SRC = tuple("""
shared266.json call266.py pick266.py joint266.py wire266.py codec265.py
pick264.py pick263.py prices264.py angle264.py grade254.py peel227.py
""".split())


if __name__=="__main__":
    write = mode()
    src = {k:digest(lock(k)) for k in SRC}
    save("call266.json",encoded(dict(inputs=src,**decide(load("shared266.json")))),write)
