"""Post-score control. Drop impossible basis members of the first program without recombining them.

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
from hashlib import sha256
import json

from audit import Eliminate
from score import PIN,ROOT
from ports import banks,unpack
from spaces import check,interpret


def main():
    sealed = (ROOT/"sensors.holo").read_bytes()
    check(sha256(sealed).hexdigest()==PIN,"Altered transfer")
    bundle = json.loads(sealed)["geometry"]["coordinates"]
    score = json.loads((ROOT/"scores.json").read_bytes())
    first = bundle["programs"][0]
    count = Counter()
    details = []
    for i,(row,trial) in enumerate(zip(bundle["cases"],score["rows"],strict=True)):
        n = row["n"]
        D = unpack(row["detectors"],n)
        N = unpack(row["changes"],n)
        A = banks(i,n,D)["partial"]
        public = Eliminate(D)
        taps = Eliminate(A)
        size = public.rank()
        used = []
        candidates = interpret(first,n,dict(D=D,N=N,A=A))
        for x in sorted(candidates,key=lambda t:(t.bit_count(),t)):
            r,mask = taps.reduce(x)
            if r:
                continue
            v,_ = public.reduce(x)
            if v:
                public.rows[v&-v] = v,0
                used.append(mask.bit_count())
        k = public.rank()-size
        optimal = trial["panels"]["partial"]["exact_dimension"]
        check(k<=optimal,"Invalid fallback")
        details.append([i,k,optimal,used])
        count[(optimal,k)] += 1
    print("Filtered first basis by index, found, required, costs",details)
    print("Required and found dimensions",dict(count))
    check(count=={(1,0):20,(1,1):3,(2,0):1},"Fallback changed")


if __name__=="__main__":
    main()
