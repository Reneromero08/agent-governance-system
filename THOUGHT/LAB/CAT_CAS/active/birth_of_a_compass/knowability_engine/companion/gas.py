"""Recover the invariant from the two CatOS gas harmonics alone.
FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
"""
import json
import math
import sys
from pathlib import Path
import numpy as np
from transport import shells

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]/"neon_compass_aids/catos/v4/python"))
from arithmetic_lfunc_v42 import ppf


def gas_only(p,log_terms):
    one = log_terms[p]/math.log(p)
    two = log_terms[p*p]/math.log(p)
    return (two-one*one)/2


def compare(p):
    _,a,b = shells((1,1,6),p)
    _,c,d = shells((2,1,3),p)
    result = []
    for first,second in ((a,c),(b,d)):
        terms = ppf.log_derivative(np.subtract(first,second,dtype=float))
        result.append(gas_only(p,{i:terms[i] for i in (p,p*p)}))
    return result


if __name__=="__main__":
    errors = []
    for row in json.loads((HERE/"transport.json").read_text())["rows"]:
        p = row["p"]
        x,y = compare(p)
        errors.extend([abs(x-row["base"]),abs(y-row["transferred"]),abs(y-x-p)])
    if any(not math.isfinite(e) or e>1e-11 for e in errors):
        raise ArithmeticError(errors)
    print("CatOS two-harmonic extraction",len(errors)//3,"primes; worst absolute error",max(errors))
