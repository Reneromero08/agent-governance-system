"""Check the two families of alternatives to an always-dark sensor.

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B source_silence.py
"""
from itertools import product
import json
from source_run import RAW
from source_audit import replay,run,LETTERS


def alternatives(w):
    # Short words light exactly once. For length six, remember the
    # longest prefix of w that is a suffix of what has been seen.
    n=len(w)
    if n<6:
        rows=[[i+1 if a==v else n+1 for a in LETTERS] for i,v in enumerate(w)]
        return rows+[[n+1]*4]*2
    def state(s):
        return max(j for j in range(n+1) if s[len(s)-j:]==w[:j])
    return [[state(w[:j]+(a,)) for a in LETTERS] for j in range(n+1)]


def check():
    words={w for n in range(7) for w in product(LETTERS,repeat=n)}
    for w in words:
        # On each reachable matched prefix the next letter must follow
        # the exact-word rule or the longest surviving overlap.
        table=alternatives(w)
        n=len(w)
        assert len(table)<=7 and run(table,0,w)==n
        for j,row in enumerate(table):
            for a,v in enumerate(row):
                if n==6:
                    z=w[:j]+(a,)
                    while z!=w[:len(z)]:
                        z=z[1:]
                    assert v==len(z)
                else:
                    assert v==(j+1 if j<n and a==w[j] else n+1)
    raw=json.loads(RAW.read_text())
    for mode in range(4):
        trace=[]
        meta,_,_,_=replay([[0]*4],[0],mode,trace)
        assert len(trace)==len(words)==5461 and meta[2]==30948
        assert {p+q for p,q,b in trace if not b}==words
        for boot in raw['boots']:
            rows=[list(map(int,line.split())) for line in boot['serial'].splitlines()[1:-1]]
            hits=[r for r in rows if r[0]==25 and r[2]==mode]
            assert len(hits)==3 and all(r[3:7]==meta for r in hits)
    print('5461 alternative machines and 72 dark transcripts checked')
    for m in (7,8,17):
        print(m,sum(4**i for i in range(m)),sum(i*4**i for i in range(m)))


if __name__=='__main__':
    assert __debug__
    check()
