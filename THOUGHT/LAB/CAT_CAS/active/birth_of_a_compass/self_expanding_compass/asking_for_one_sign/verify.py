"""Verify the exact lower-bound witness, sign comparisons and the assumptions used by the finite audit.

FRAME: readout
OFF-FRAME: independent scoring of previously frozen predictions
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, find how many readings determine a target sign when other coefficients stay unknown
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite classical measurement models, with phase access supplied before folding
"""
from copy import deepcopy
import sys

from measure import PIN,assess,reopen,probe,np
from one_sign import ROOT,digest,check,keep,pack,open_record,KIND
from CAT_CAS._lib.compass_verification import proof
from FORMALGEN.formalgen import extract_locked_skeleton,verify_repair_preserves_lock

LAW = "20bba5e6715ac1f119aed4adcc9d015450702f39d489dcf889593172d9a815d3"
SCORES = "ab596c9961ecc91de879f73e4d70350682b925087096e388d58a9a826fedf764"


def reject(fn,*args):
    try:
        fn(*args)
    except ValueError:
        return 1
    raise ValueError("Accepted a false certificate")


def attacks():
    plans = reopen(PIN)["plans"]
    total = 0
    rng = np.random.default_rng(4811)
    for m in (1,2,3,4,8,63,64,127,128):
        plan = plans[m-1]
        small = deepcopy(plan)
        small["cost"] -= 1
        small["sites"] = small["sites"][:-1]
        total += reject(probe,small,rng)
        other = deepcopy(plan)
        other["rival"] = dict(kind="sine",frequencies=[1])
        total += reject(probe,other,rng)
    # Independent rational adversary for one-site access. Given any
    # nonzero denominator d, gain y*d produces the same report y.
    from fractions import Fraction
    y = Fraction(11,7)
    for a,b in ((2,3),(117,132),(125,126)):
        check(y*a/a==y*b/b and y*a!=y*b,"Gain alias")
    raw = (ROOT/"designs.holo").read_bytes()
    total += reject(open_record,raw+b" ",PIN,KIND)
    check(total==19,"Lost rejection")
    return total


def main(mode):
    source = ROOT/"OneSign.lean"
    text = source.read_text()
    frozen,lock = extract_locked_skeleton(text)
    check(frozen.count("PROOF_SLOT:")==4 and verify_repair_preserves_lock(frozen,text)[0] and
          digest(text.encode())==LAW,"Changed statement")
    vote = proof(source,["OneSign."+k for k in ("compare","folded","aliases","kernel")])
    check(vote["status"]=="lean_kernel_verified" and vote["sha256"]==LAW,"Missing kernel check")
    result = assess()
    check(digest(pack(result)+b"\n")==digest((ROOT/"results.json").read_bytes())==SCORES,
          "Unreproducible results")
    receipt = dict(lean=vote,locked=lock,input=PIN,output=SCORES,rejections=attacks(),
                   scripts={k:digest((ROOT/k).read_bytes()) for k in ("measure.py","verify.py","run.py")})
    keep("verified.json",mode,pack(receipt)+b"\n")


if __name__=="__main__":
    main(*sys.argv[1:])
