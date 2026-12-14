"""Check the independent rank argument, exact combinatorial counts and representative permutations.

FRAME: readout
OFF-FRAME: independent evaluation of previously frozen search decisions
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn what makes a partial search informative and use that model to change the search order
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite search orders in a binary measurement language
"""
from fractions import Fraction
from hashlib import sha256
from itertools import combinations,islice
from math import comb
import json
from pathlib import Path
import sys

from rank_orders import ROOT,check,order
from coverage_counts import audit

sys.path.insert(0,str(ROOT.parents[4]))
from CAT_CAS._lib.compass_verification import proof
from FORMALGEN.formalgen import extract_locked_skeleton,verify_repair_preserves_lock

PIN = "f3f8767fa094496e129c50c21e05213d70df383c017c00babbbc9e16a8d1dcf5"


def test_permutations():
    # Rank identities and absence of repeats are checked separately
    # from the solver. This auditor may allocate a full reference table.
    reviewed = 0
    for m in (96,111,112,129):
        for k,num in ((2,4096),(3,43000)):
            n = comb(m,k)
            fragments = list(combinations(range(m),k))
            colex = sorted(fragments,key=lambda seq:seq[::-1])
            for p in (0,1,3,5,8):
                sl = list(order(m,k,p,num,7712887+m))
                check(len(set(sl))==num,"Repeated subset")
                if p==0:
                    check(sl==fragments[:num],"Lex disagreement")
                elif p==1:
                    check(sl==fragments[::-1][:num],"Reverse disagreement")
                elif p==3:
                    check(sl==colex[:num],"Colex disagreement")
                else:
                    check(all(len(set(z))==k and z==tuple(sorted(z)) and
                              0<=z[0]<=z[-1]<m for z in sl),"Invalid subset")
                reviewed += len(sl)
    return reviewed


def verify():
    path = ROOT/"Placement.lean"
    source = path.read_text()
    check(sha256(source.encode()).hexdigest()==PIN,"Changed rank proof")
    frozen,lock = extract_locked_skeleton(source)
    check(frozen.count("PROOF_SLOT:")==3 and verify_repair_preserves_lock(frozen,source)[0],
          "Changed statement")
    vote = proof(path,["Placement.extremal","Placement.cap","Placement.limit"])
    check(vote["sha256"]==PIN and vote["status"]=="lean_kernel_verified","Failed proof")
    out = audit()
    first = min(int(m) for m,v in out["widths"].items() if v["pick_fixed"])
    better = [int(m) for m,v in out["widths"].items() if Fraction(v["fixed"])>Fraction(v["uniform"])]
    check(better==list(range(125,130)) and first==112,"Changed diagnostic")
    return dict(proof=vote,lock=lock,comparisons=out["tiny"],permutations=test_permutations(),
                first=first,better=better)


if __name__=="__main__":
    check(sys.argv[1:] in (["check"],["record"]),"Specify action")
    raw = (json.dumps(verify(),sort_keys=True,indent=2)+"\n").encode()
    path = ROOT/"placement.json"
    if sys.argv[1]=="record" and not path.exists():
        with path.open("xb") as out:
            out.write(raw)
    check(path.read_bytes()==raw,"Evidence mismatch")
    print(path.name,sha256(raw).hexdigest())
