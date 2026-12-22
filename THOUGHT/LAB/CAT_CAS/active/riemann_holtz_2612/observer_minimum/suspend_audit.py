"""Independent tuple evaluation, field folding, interval and call checks.

FRAME: calibration
CARRIER: catalytic_tape
MOONSHOT_BRANCH: coordinate_suspension
CORE_TARGET: balanced_s5_pingpong
BRANCH_STATUS: PRUNED
REPRO: python3 -B -W error suspend_audit.py
"""
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from random import Random
from endpoint_audit import E, P, step

if not __debug__:
    raise RuntimeError('require assertions')
R = json.loads(Path(__file__).with_name('suspend_receipt.json').read_text())


def sweep(x):
    a = list(x)
    q = E
    for i in range(len(x)):
        for j in (reversed(range(len(x))) if i%2 else range(len(x))):
            q,a[j] = step(q,a[j],i%2)
    return P.index(q),a


def dot(a,b,x):
    return (a+x*(b-a))%257


def fold(levels,v,coupled,reverse=False):
    n = len(v)
    for h,row in enumerate(levels,1):
        w = len(row)
        raw = [a^b for a,b in zip(row,v)] if coupled else row
        _,table = sweep(raw)
        out = []
        pos = h%n
        for _ in range(n):
            weights = table
            j = pos
            while len(weights)>1:
                weights = [dot(a,b,v[j%n]) for a,b in zip(weights[::2],weights[1::2])]
                j += 1
            choice = 1-weights[0] if reverse else weights[0]
            out.append(dot(v[j%n],v[(j+1)%n],choice))
            pos = (pos+2*h+1)%n
        v = out
    return v[0]


def cost(row,mode):
    w,h = row['w'],row['h']
    k = w.bit_length()-1
    q = k+dict(held=2,shared=2,shortcut=1,coupled=w+1,lazy=2*w+1)[mode]
    rows = (q**h-1)//(q-1)
    d = row['costs'][mode]
    assert d['leaf']==q**h and d['rows']==rows
    assert d['products']==rows*w*(w+int(mode=='lazy'))
    assert d['public_reads']==rows*w*(1+int(mode=='lazy'))
    assert d.get('field_products',0)==rows*(w*k+2)*int(mode in ('shared','held'))
    # Maximum outstanding prefix follows the last input query of
    # the deepest reconstruction, not the width of the rolled vector.
    peak = w
    for _ in range(h-1):
        prefix = w if mode=='held' else w-1 if mode in ('coupled','lazy') else 0
        peak = max(w,peak+prefix)
    assert d['pool_peak']==peak
    j = max(w*w,h).bit_length()
    assert d['charged']==peak+(h+1)*8*j+h*(9*k+80)+48


def verify_instances():
    rng = Random(22062004)
    groups = []
    small = [((u[:2],u[2:4]),u[4:]) for u in product(range(2),repeat=8)]
    groups.append((True,small))
    for w,h in ((2,3),(4,4),(8,5),(16,4)):
        for bo in (True,False):
            group = []
            for _ in range(2):
                words = [[rng.randint(0,1) for _ in range(w)] for _ in range(h)]
                vec = [rng.randint(0,1) if bo else rng.randint(2,256) for _ in range(w*w)]
                group.append((words,vec))
            groups.append((bo,group))
    for name in ('public','coupled'):
        selected = [(bo,g) for bo,g in groups if bo or name=='public']
        for row,(bo,g) in zip(R[name],selected,strict=True):
            assert row['boolean']==bo
            values = [fold(words,v,name=='coupled') for words,v in g]
            assert values==row['answers']
            if name=='public':
                assert sum(fold(words,v,False,True)!=y
                           for (words,v),y in zip(g,values))==row['faults']
            for mode in row['costs']:
                cost(row,mode)


def main():
    for r in R['general']['bills']:
        exponent = 0
        q = r['w']
        while q>1:
            exponent += r['r']+1
            q //= 2
        assert (exponent,exponent*r['w'])==(r['log2_local'],r['log2_nested'])
    for d,avg,longest in R['general']['restoration']:
        assert avg==2 and longest==1+2**d
    verify_instances()
    rng = Random(20261207)
    for h,r in zip(R['harness']['records'],R['boundary'],strict=True):
        w = r['w']
        digest = sha256()
        for _ in range(2):
            x = [rng.randint(0,1) for _ in range(w)]
            q,tape = sweep(x)
            digest.update(bytes(x+[q]+tape))
        assert digest.hexdigest()==r['digest']
        assert r['direct_prefix']==w-1 and r['cursor_prefix']==7*w
        assert r['cursor']==h['peak_bits']==7*w+6*w.bit_length()+68
    print('PASS independent branch counts, interpolation, sweep outputs and peaks')


if __name__ == '__main__':
    main()
