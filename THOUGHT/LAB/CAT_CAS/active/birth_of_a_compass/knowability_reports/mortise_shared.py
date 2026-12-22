"""Synthesize one static program across the entire list of strict targets.

FRAME: readout
OFF-FRAME: exact access under deletion of previously discovered relations
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B -W error mortise_shared.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, test necessity of an observed relation after recompilation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: anonymous software measurement, no hardware claim
"""
from random import Random
from time import monotonic
import json
import sys

from mortise import ROOT,blocks,digest,swap,edges,scan,seal,pack,basis

PIN = '89560e42e576c6a177fb9f8e6f318c4f760a15701e92be43799f4d07b14f3723'
BASE = 256+256**2


def expand(k):
    if k<256:
        return bytes([k])
    if k<BASE:
        return bytes(divmod(k-256,256))
    a,b = divmod(k-BASE,BASE)
    return expand(a)+expand(b)


def allowed(a,b,ban):
    word = expand(a)+expand(b)
    return not any(s in word for s in ban)


def run(rows,left,ban,stage):
    # No receiver, fitted coefficients or archive-specific type dictionary.
    base = 256 if stage==1 else BASE
    out = []
    for r in rows:
        buf = []
        i = 0
        while i<len(r):
            a = r[i]
            if i+1<len(r) and a in left and r[i+1] not in left and allowed(a,r[i+1],ban):
                buf.append(base+a*base+r[i+1])
                i += 2
            else:
                buf.append(a)
                i += 1
        out.append(buf)
    return out


def partitions():
    for bit in range(8):
        for side in (1,0):
            yield {i for i in range(256) if (i>>bit)&1==side}
    rng = Random(62013)
    for _ in range(256):
        yield {i for i in range(256) if rng.getrandbits(1)}


def design(tasks,ban):
    ledger = []
    for first in partitions():
        clauses = []
        for a,b in tasks:
            u,v = run(a,first,ban,1),run(b,first,ban,1)
            assert edges(u)==edges(v)
            options = [c for c in basis(u,v) if all(allowed(x,y,ban) for x,y in c)]
            clauses.append(options)
            if not options:
                break
        attempts = 0
        clauses.sort(key=len)
        def search(i,left,right):
            nonlocal attempts
            if i==len(clauses):
                return left
            for c in clauses[i]:
                if attempts>=10000:
                    break
                attempts += 1
                l = left|{x for x,y in c}
                r = right|{y for x,y in c}
                if not l&r:
                    possible = search(i+1,l,r)
                    if possible is not None:
                        return possible
            return None
        second = search(0,set(),set()) if clauses[0] else None
        ledger.append(attempts)
        if second is not None:
            return ledger,[sorted(first),sorted(second)]
    return ledger,None


def blind(raw,program,ban):
    hist = []
    r = raw
    for stage,left in enumerate(program,1):
        r = run(r,set(left),ban,stage)
        words = {t:expand(t) for row in r for t in row}
        assert all(not any(b in w for b in ban) for w in words.values())
        assert [b''.join(words[t] for t in row) for row in r]==list(map(bytes,raw))
        hist.append(scan(r))
    return hist


def main(mode):
    assert __debug__ and mode in ('record','check')
    start = monotonic()
    blob = (ROOT/'mortise_spans.json').read_bytes()
    assert digest(blob)==PIN
    rows = json.loads(blob)
    ban = {bytes.fromhex(w) for p in rows for w in p['ban']}
    seen = set()
    data = {k:blocks(ext,seen) for k,ext in [('splice-python',b'.py'),('splice-lean',b'.lean')]}
    tasks = []
    for p in rows:
        raw = data[p['group']][p['index']][1]
        other = swap(raw,(2,*p['target']))
        tasks.append((raw,other))
    ledger,program = design(tasks,ban)
    result = dict(attempts=ledger,program=program,ban=sorted(b.hex() for b in ban))
    if program is not None:
        tables = [(blind(a,program,ban),blind(b,program,ban)) for a,b in tasks]
        hits = []
        for (a,b),(s,t) in reversed(list(zip(tasks,tables))):
            assert blind(b,program,ban)==t and blind(a,program,ban)==s
            assert s[0]==t[0] and s[1]!=t[1]
            x,y = min(c for c in s[1].keys()|t[1].keys() if s[1][c]!=t[1][c])
            hits.append(dict(cell=[x,y],counts=[s[1][x,y],t[1][x,y]]))
        result['hits'] = hits[::-1]
    print(len(tasks),len(ledger),sum(ledger),len(ban),program and program[1],flush=True)
    seal('mortise_shared.json',pack(result)+b'\n',mode=='record')
    print('wall',monotonic()-start)


if __name__=='__main__':
    main(sys.argv[1])
