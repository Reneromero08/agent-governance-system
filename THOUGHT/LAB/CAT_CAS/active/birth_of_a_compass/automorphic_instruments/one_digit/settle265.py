"""Rebuild the intersection certificate and enclose every added root pair.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh settle265.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 isolate every recoverable finite wave zero from log magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves locations for finite waves under bounded observation error
"""

from meet265 import previous,SRC as BASE
from judge265 import Frame,integer
from grade254 import load,check
from confirm265 import rebuild
from peel227 import mode,save,encoded,need,digest,lock

SRC = BASE+("meet265.json","settle265.py")


def run():
    p = load("meet265.json")
    check(p["inputs"])
    f = Frame()
    A = integer(f)
    h = digest(A.tobytes())
    bank = previous(A)
    out = rebuild(p,bank,f,A)
    need(h==digest(A.tobytes()),"Restoration")
    depth = 7
    waves = 0
    verified = []
    for t in out:
        waves += len(t["oppositions"])
        for r in t["oppositions"]:
            verified.append(dict(ok=r["ok"],size=r["size"],lower=r["direct"].get("lower")))
        if t["proof"] and all(r["ok"] for r in verified):
            depth = max(depth,t["proof"]["lower"])
    small = min((r["lower"] for r in verified if r["ok"]),default=None)
    sizes = [r["size"] for r in verified if r["ok"]]
    summary = dict(lower=depth,verified=sum(r["ok"] for r in verified),total=waves,
                   smallest=small,unique=len(set(bank)),min_size=min(sizes,default=0),
                   max_size=max(sizes,default=0),bank=len(bank))
    print("Independent pairs",summary,flush=True)
    return dict(trials=out,summary=summary,groups=digest(encoded(bank)))


if __name__=="__main__":
    write = mode()
    pins = {k:digest(lock(k)) for k in SRC}
    save("settle265.json",encoded(dict(inputs=pins,**run())),write)
