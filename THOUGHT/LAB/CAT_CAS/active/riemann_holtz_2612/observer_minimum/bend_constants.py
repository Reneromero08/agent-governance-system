"""Fixture-independent block costs, coordinate permutations and reduced endpoint.

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B bend_constants.py
"""
from pathlib import Path
import sys


def combine(left,right):
    a,b=left
    c,d=right
    return min(a+c,b+d+2),min(b+d,a+c+2)


def costs(leaf,k):
    q=[p[::-1] if (j&k).bit_count()%2 else p for j,p in enumerate(leaf)]
    while len(q)>1:
        q=[combine(u,v) for u,v in zip(q[::2],q[1::2])]
    return q[0]


def local(x):
    leaf=[((x>>i)&1,1-((x>>i)&1)) for i in range(8)]
    return [costs(leaf,k) for k in range(8)]


def short_code(key,n):
    digits=((0,2),(0,0),(2,0))
    q=[digits[key//(3**i)%3] for i in range(n)]
    return min(256*c+16*k+b for k in range(n) for b,c in enumerate(costs(q,k)))


def swaps(n):
    # Assignment from 2j+r to j+r*n/2 with only one temporary pair.
    a=list(range(n))
    target=a[::2]+a[1::2]
    result=[]
    for i,v in enumerate(target):
        j=a.index(v)
        if j!=i:
            a[i],a[j]=a[j],a[i]
            result.extend((i,j))
    assert a==target
    return result


def generate():
    out=[]
    def array(kind,name,values,width):
        out.append(f'static const {kind} {name}[{len(values)}]={{')
        for i in range(0,len(values),width):
            out.append('    '+','.join(map(str,values[i:i+width]))+',')
        out.append('};')
    pairs=[p for x in range(256) for p in local(x)]
    assert all(a-b in (-2,0,2) for a,b in pairs)
    array('word','octets',[a+256*b for a,b in pairs],8)
    array('byte','trits',[4*min(a,b)+1+(a-b)//2 for a,b in pairs],16)
    for n in (4,8):
        array('word','top'+str(n),[short_code(i,n) for i in range(3**n)],16)
        array('byte','route'+str(8*n),swaps(8*n),16)
    return '\n'.join(out)+'\n'


if __name__=='__main__':
    p=Path(__file__).with_name('bend_data.inc')
    if sys.argv[1:]==['--write']:
        content=generate()
        with p.open('x') as stream:
            stream.write(content)
    elif sys.argv[1:] or p.read_text()!=generate():
        raise SystemExit('mismatched constants')
    print('Generated local and ternary tables checked')
