"""Independent scalar cover checks, point deletions and extension witnesses.

FRAME: readout
OFF-FRAME: binary switch settings and a unate residual alarm
CARRIER: catalytic_tape
REPRO: python3 -B slope_check.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, using acquired order to generate the next audit
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software controllers, no hardware claim
"""
from functools import lru_cache
from pathlib import Path
import json


def directions(n,values):
    # Track counts of each type of signed edge. A single flip changes
    # exactly one edge per dimension.
    counts = [[0,0] for _ in range(n)]
    for i,c in enumerate(counts):
        step = 1<<i
        for x,v in enumerate(values):
            if not x&step and v!=values[x+step]:
                c[v] += 1
    return counts


def essential(n,values,counts):
    required = set()
    for x,v in enumerate(values):
        for i,c in enumerate(counts):
            other = values[x^(1<<i)]
            if other==v and c[v^(x>>i&1)]:
                break
        else:
            required.add(x)
    return required


def extension(n,values,x,sign,answer):
    # Relabel the cube so that 0 is least. Build an actual monotone
    # completion using only cheaper values and the requested bit.
    flip = (1<<n)-1-sign
    w = x.bit_count()
    bits = [int(v and i.bit_count()<w) for i,v in enumerate(values)]
    bits[x] = answer
    for i in range(n):
        h = 1<<i
        for j in range(0,1<<n,2*h):
            for y in range(j,j+h):
                if bits[y^flip]:
                    bits[(y+h)^flip] = 1
    assert bits[x]==answer
    assert all(y.bit_count()>=w or bits[y]==v for y,v in enumerate(values))
    return bits


def check(n,values,run,prior=(),fresh=True):
    assert [int(y) for y in values]==[(int(run['truth'],16)>>x)&1 for x in range(1<<n)]
    counts = directions(n,values)
    assert not any(a and b for a,b in counts)
    inc,dec = [sum(1<<i for i,c in enumerate(counts) if c[k]) for k in (0,1)]
    assert (inc,dec)==(run['inc'],run['dec'])
    must = essential(n,values,counts)
    core = int(run['core'],16)
    assert must=={x for x in range(1<<n) if core>>x&1}
    width = max(x.bit_count() for x in must)
    paid = list(prior)+run['paid']
    seen = dict(paid)
    assert len(seen)==len(paid) and must<=seen.keys()
    assert all(values[x]==y for x,y in paid)
    assert run['peak']==max(x.bit_count() for x in seen)
    if fresh:
        assert run['peak']==width
    for k,x,s,t in run['rises']:
        assert run['paid'][k][0]==x
        a = extension(n,values,x,s,0)
        b = extension(n,values,x,t,1)
        assert all(a[y]==b[y]==v for y,v in list(prior)+run['paid'][:k])
    audit = dict(run['audit'])
    assert must<=audit.keys() and all(values[x]==v for x,v in audit.items())
    assert max(x.bit_count() for x in audit)==width
    simple = set(must)
    for i,(u,v) in enumerate(counts):
        if u or v:
            h = 1<<i
            z = min((x for x,y in enumerate(values) if not x&h and y!=values[x+h]),
                    key=lambda x:(x.bit_count(),x))
            simple.update([z,z+h])
    return dict(width=width,must=len(must),simple=len(simple),
                limited=width<=3,free=n-(inc|dec).bit_count())


@lru_cache(None)
def census():
    valid = []
    for t in range(65536):
        ys = [(t>>i)&1 for i in range(16)]
        if not any(a and b for a,b in directions(4,ys)):
            valid.append(t)
    return valid


def certify_small(t,run):
    core = int(run['core'],16)
    mask = sum(1<<x for x,_ in run['audit'])
    alt = None
    for other in census():
        if other==t:
            continue
        gap = other^t
        assert gap&mask
        if not gap&core and alt is None:
            alt = other
    return alt


def replay():
    from audit_slope import stream
    trace = json.loads(Path(__file__).with_name('slope_stream.json').read_bytes())
    for row,(tag,n,values,prior,reset) in zip(trace,stream(),strict=True):
        assert row['tag']==tag
        assert check(n,values,row['live'],prior,reset)==row['oracle']
        if tag.startswith('all'):
            assert certify_small(int(row['live']['truth'],16),row['live'])==row['rival']
    print('checked instruments',len(trace))


if __name__=='__main__':
    assert __debug__
    replay()
