"""Enumerate small admissible spaces and check the native programs against all possible distinctions.

FRAME: readout
OFF-FRAME: verification of frozen sensors on reserved observations
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, let the reader construct a stable measurement from imperfect access and its own counterexamples
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite linear measurement families, synthetic development and classical simulator transfer
"""
from collections import Counter
from itertools import combinations

from spaces import check,combine,parity,read
from memory import reopen,decode,previous,main as reconstruct
from construct import PARENT
from seek import closure,quiet,exercise,environments,challenge


def sweep(n,expr,period):
    spaces = sorted({tuple(closure(choice)) for m in range(n+1)
                     for choice in combinations(range(1,1<<n),m)})
    hits = Counter()
    for D in spaces:
        for N in spaces:
            if not all(quiet(D,u) for u in N):
                continue
            for A in spaces:
                case = read(n,list(D),list(N),list(A),expr,period)
                stable = [x for x in A if quiet(N,x)]
                extra = [combine(A,int(b["taps"],16)) for b in case["basis"]]
                check(all(x in stable for x in extra),"Unsound")
                check(closure(list(D)+extra)==closure(list(D)+stable),"Forgot a measurement")
                total = [x for x in range(1<<n) if quiet(N,x)]
                expected = ("already_visible" if len(total)==len(D) else
                            "missing_access" if len(closure(list(D)+stable))<len(total) else
                            "multiple" if len(total)>2*len(D) else "ready")
                check(case["status"]==expected,"Diagnosis error")
                hits[expected] += 1
    return hits


if __name__=="__main__":
    reconstruct("check")
    native = reopen(PARENT)
    _,period = previous.decode(native)
    first,last = decode(native)
    systems = list(environments())
    cases = systems+list(challenge(systems))
    for i,expr in enumerate((first,last)):
        check(all(exercise(*s)(expr) is None for s in (systems,cases)[i]),"Retention failure")
    print("all three-bit configurations",sweep(3,last,period),flush=True)
