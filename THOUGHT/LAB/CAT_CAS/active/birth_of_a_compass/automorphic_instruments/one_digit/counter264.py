"""Oppose the six mandatory-mask hits on the same baseline.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh counter264.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 isolate every recoverable finite wave zero from log magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves locations for finite waves under bounded observation error
"""

from attacks264 import adversary,model,SRC as BASE
from grade254 import load
from peel227 import lock,need,digest,encoded,save,mode

SRC = BASE+("SIX264.md","counter264.py","reuse264.json")


def run():
    ids = load("reuse264.json")["summary"]["answer"]
    need(len(set(ids))==6,"Binding")
    test = adversary(*model(),ids)
    print("Opposition",ids,test["trace"],flush=True)
    return dict(ids=ids,**test)


if __name__=="__main__":
    write = mode()
    src = {name:digest(lock(name)) for name in SRC}
    save("counter264.json",encoded(dict(inputs=src,**run())),write)
