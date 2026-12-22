"""Rational outer bounds and feasible inner witnesses for the missing counts.

FRAME: readout
OFF-FRAME: exact price of missing joint information in archived banks
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_tension.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, separate decision necessity from failure to certify
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software evidence on fixed aggregate records
"""
from base64 import b64decode,b64encode
from fractions import Fraction as F
from math import lcm
from time import monotonic,process_time
import sys
import warnings
import zlib

from audit_marquetry import ROOT,seal,digest,pack,open_record,KIND,json,np
from marquetry import LOW,TRI,MATRIX,FIXED,linprog,OptimizeWarning
from marquetry_bound import PIN

PLAN = '2438a52bd4523aed6699e46ec8d9cd83fde8054c16fccb2140aa09c4834c6868'
KEYS = ('marquetry-code','marquetry-prose')
D = 10**9


def packet():
    assert digest((ROOT/'TENSION_TEST.md').read_bytes())==PLAN
    return open_record((ROOT/'marquetry.holo').read_bytes(),PIN,KIND)


def deletions(case):
    known = {int(k):v for k,v in case['initial'].items()}
    scans = case['arms']['fixed']['trace']
    assert [tuple(s['q']) for s in scans]==FIXED
    full = known.copy()
    for s in scans:
        full.update({int(k):v for k,v in s['reply'].items()})
    assert set(full)==set(LOW+TRI)
    for m in TRI:
        yield f'm{m}',{t:p for t,p in full.items() if t!=m}
    for j in range(6):
        retained = known.copy()
        for i,s in enumerate(scans):
            if i!=j:
                retained.update({int(k):v for k,v in s['reply'].items()})
        yield f's{j}',retained


def encode(nums):
    return b64encode(zlib.compress(pack(nums))).decode()


def decode(blob):
    return json.loads(zlib.decompress(b64decode(blob)))


def vector(nums):
    denomin = lcm(*(z.denominator for z in nums))
    return [denomin]+[int(z*denomin) for z in nums]


def positive(primal,known,inventory):
    denom,*counts = primal
    assert denom>0 and len(counts)==256 and all(type(v) is int for v in primal)
    assert all(0<=v<=denom*n for v,n in zip(counts,inventory,strict=True))
    # Exact zeta transform on the proposed positive mass.
    for i in range(8):
        for w in range(256):
            if not w>>i&1:
                counts[w] += counts[w|1<<i]
    assert all(counts[m]==denom*n for m,n in known.items())
    return {m:F(counts[m],denom) for m in TRI if m not in known}


def dual_bound(dual,known,inventory,mask,sign):
    denom,*coeffs = dual
    assert denom>0 and len(coeffs)==len(known) and all(type(v) is int for v in dual)
    weights = [0]*256
    total = 0
    for m,k in zip(sorted(known),coeffs,strict=True):
        weights[m] = k
        total += k*known[m]
    for i in range(8):
        for w in range(256):
            if w>>i&1:
                weights[w] += weights[w^(1<<i)]
    # For a minimization bound add the worst possible residual over the box.
    for w,n in enumerate(inventory):
        r = (sign*denom if w&mask==mask else 0)-weights[w]
        total += min(0,r)*n
    return F(sign*total,denom)


def solve(inv,known):
    a = MATRIX[sorted(known)].astype(float)
    b = [known[m] for m in sorted(known)]
    bounds = [(0,v) for v in inv]
    result = {}
    for m in TRI:
        if m in known:
            continue
        sides = []
        for sign in (1,-1):
            with warnings.catch_warnings():
                warnings.filterwarnings('ignore',message='Unrecognized options detected.*threads',category=OptimizeWarning)
                fit = linprog(sign*MATRIX[m].astype(float),A_eq=a,b_eq=b,bounds=bounds,
                              method='highs-ds',options={'threads':1})
            if not fit.success:
                sides.append(dict(error=int(fit.status)))
                continue
            ys = fit.eqlin.marginals
            dual = vector([F(float(v)).limit_denominator(10**6) for v in ys])
            if dual[0].bit_length()>90:
                dual = [D]+[round(float(v)*D) for v in ys]
            bound = dual_bound(dual,known,inv,m,sign)
            xs = [F(float(v)).limit_denominator(10**6) for v in fit.x]
            primal = vector(xs)
            try:
                w = positive(primal,known,inv)
            except AssertionError:
                form = None
            else:
                assert sign*(w[m]-bound)>=0
                form = encode(primal)
            sides.append(dict(dual=encode(dual),bound=str(bound),primal=form))
        result[str(m)] = sides
    return result


def generate():
    assert __debug__ and sys.argv[1]=='record'
    start = monotonic()
    data = packet()
    out = dict(plan=PLAN,pin=PIN)
    for key in KEYS:
        out[key] = []
        for i,case in enumerate(data[key]):
            out[key].append({tag:solve(case['inventory'],known) for tag,known in deletions(case)})
            if i%4==3:
                print(key,i+1,monotonic()-start,flush=True)
    seal('tension_bounds.json',pack(out)+b'\n',True)
    print('solver wall',monotonic()-start,'CPU',process_time())


if __name__=='__main__':
    generate()
