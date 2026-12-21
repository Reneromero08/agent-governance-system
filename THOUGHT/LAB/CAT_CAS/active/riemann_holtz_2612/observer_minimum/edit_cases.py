"""Frozen raw byte inputs and grader, separate from the solver.

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B edit.py --verify
"""
from random import Random
from difflib import SequenceMatcher
from functools import lru_cache
from pathlib import Path

HERE=Path(__file__).resolve().parent
FILES=[HERE/(name+suffix) for name in ('discover','source','silence','future')
       for suffix in ('.py','.c','_guest.c','_audit.py','_run.py','_cases.py')]
FAMILIES=('short','wide','unrelated','near','repeat')
ARMS=('field','row','shift','packed','trimfield','trimpack','path','broken')
SEEDS=range(33701,33707)


@lru_cache(None)
def pools():
    groups=[set(),set()]
    lines=set()
    sources=[p.read_bytes().splitlines() for p in FILES]
    for v in sources:
        lines.update(s for s in v if 33<=len(s)<=64)
    for left,right in ((0,1),(2,3),(0,2),(1,3)):
        for j in range(6):
            a,b=sources[6*left+j],sources[6*right+j]
            for op,u,v,x,y in SequenceMatcher(None,a,b,autojunk=False).get_opcodes():
                if op=='replace':
                    for p,q in zip(a[u:v],b[x:y]):
                        if p!=q and 8<=min(len(p),len(q)) and max(len(p),len(q))<=64:
                            groups[int(max(len(p),len(q))>32)].add((p,q))
    rng=Random(33700)
    short,wide,all_lines=map(sorted,(*groups,lines))
    for v in (short,wide,all_lines):
        rng.shuffle(v)
    assert min(len(short),len(wide))>=96 and len(all_lines)>=288
    return short,wide,all_lines


def cases(seed):
    rng=Random(seed)
    short,wide,lines=pools()
    start=(seed-SEEDS.start)*16
    yield from short[start:start+16]
    yield from wide[start:start+16]
    for i in range(start,start+16):
        yield lines[i],lines[96+i]
    for i in range(start,start+16):
        a=lines[192+i]
        b=bytearray(a)
        for j in rng.sample(range(len(a)),1+i%4):
            b[j]=ord('X') if b[j]!=ord('X') else ord('Y')
        yield a,bytes(b)
    for i in range(16):
        def repeated():
            return bytes(rng.randrange(2+i%3)+65 for _ in range(64))
        yield repeated(),repeated()
    seq=bytes(range(64))
    yield from [(b'',b''),(b'',seq),(seq,b''),(seq,seq),(seq,bytes(range(64,128))),
                (seq[:31],seq[1:33]),(seq[:33],seq[1:]),(seq,seq[::-1]),
                (b'A'*31+b'B'*33,b'B'*32+b'A'*32),(bytes([255,0])*32,bytes([0,255])*32)]


def distance(a,b):
    row=list(range(len(b)+1))
    for i,x in enumerate(a):
        prev=row
        row=[i+1]
        for j,y in enumerate(b):
            row.append(prev[j] if x==y else min(prev[j+1],row[-1])+1)
    return row[-1]


def header(pairs):
    def slot(s,k):
        data=s+bytes([k])*(96-len(s))
        return '{'+','.join(map(str,data))+'}'
    def item(a,b,k):
        return '{{%s,%s,%d,%d},%d}'%(slot(a,k),slot(b,k),len(a),len(b),distance(a,b))
    return 'static const Pair inputs[90][2]={\n'+',\n'.join(
        '{'+item(a,b,0)+','+item(a[::-1],b[::-1],255)+'}' for a,b in pairs)+'\n};\n'
