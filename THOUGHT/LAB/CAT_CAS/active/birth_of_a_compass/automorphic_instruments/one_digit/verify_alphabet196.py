"""Check the ordered-message proof and reconstruct the limiting alphabets from exact centers.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B verify_alphabet196.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from fractions import Fraction as F
from itertools import product
import subprocess

from band196 import pins, check, finish, options, require
from digitbase import check as prior, pins as hashes
from theory194 import find_lean_binary, proof
from questions196 import SOURCE, problem, interval
from mixed196 import sensor


def chain(L,U,G,A,B,m):
    # The m-1 required pairs are equally spaced when the width bound is sharp.
    step = (U-L-G)/m
    x = L
    for j in range(1,m):
        y = L+j*step
        require(y+G-x==G+step,"Nonuniform link")
        if not A<=y+G/2<=B:
            return False
        x = y
    require(U-x==G+step, "Terminal link")
    return True


def prior_example():
    i = 16
    form = prior("t194_box_score.json")["rows"][i]["index"]
    require(form==22,"Changed reference example")
    initial = prior("t194_predictions.json")["rows"]["moving"][i]["fit"]["wide"]
    shared = prior("t194_shared.json")["rows"][i]["values"]["shared"]
    packet = prior("t194_public.json")["packets"][i]
    X,B,y,c,_ = problem(packet,initial,shared)
    L,U = interval(prior("t194_box.json")["rows"][i])
    single = prior("t194_bit.json")["records"][str(i)]["rows"]
    require(len(single)==12 and all(t["unlimited_fails"] for t in single.values()),"Wrong comparison")
    mix = sensor(X,B,y,L,U,c)
    return dict(packet=i,state=form,sensor=mix)


def verify(write):
    src = pins(*SOURCE,"verify_alphabet196.py","verify188.py","alphabet196.py","ALPHABET196.md",
               "theory194.py","budget192.py","Alphabet.lean","alphabet.json","questions.json")
    src.update(hashes(*("t194_"+k+".json" for k in
               ("predictions","public","shared","box_score","box","bit"))))
    theorem = proof("Alphabet",("ranks","cell","spread","diamond","strict"))
    version = subprocess.check_output([find_lean_binary(),"--version"],text=True).strip()
    require("version 4.35.0," in version,"Wrong kernel")
    rows = check("questions.json")["rows"]
    data = check("alphabet.json")
    require(set(data["records"])=={str(i) for i,r in enumerate(rows) if r["mixed"]},"Incomplete panel")
    counts = {m:0 for m in data["counts"]}
    for i,v in data["records"].items():
        L,U = interval(rows[int(i)]["boxes"][2])
        G,A,B = (F(v[k]) for k in ("gap","lower","upper"))
        m = v["maximum"]
        require(m is not None and chain(L,U,G,A,B,m) and not chain(L,U,G,A,B,m+1),"Boundary")
        for k in counts:
            counts[k] += int(chain(L,U,G,A,B,int(k)))
    require(counts==data["counts"],"Wrong totals")
    # A concrete finite restriction of the diamond has the same 3-message optimum.
    ys = [(-10,-10),(-6,2),(-2,6),(10,10)]
    def width(code):
        return max(b-c for i,(_,b) in enumerate(ys) for j,(c,_) in enumerate(ys) if code[i]==code[j])
    limits = [min(width(code) for code in product(range(k),repeat=4)) for k in (1,2,3,4)]
    require(limits==[20,12,12,8],"Unexpected finite restriction")
    known = prior_example()
    print(theorem["status"],counts,limits,known["sensor"]["reduced"]["primes"])
    finish("alphabet_audit.json",src,write,theorem=theorem,version=version,counts=counts,
           finite_diamond=limits,known=known)


if __name__=="__main__":
    verify(options(__doc__).write)
