"""Post-run observational lower bound. No proposals return to the learner.

FRAME: readout
OFF-FRAME: prediction on an opaque strict text decoding service
CARRIER: catalytic_tape
REPRO: python3 -B audit_glyph.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, generating reusable tests from paid corrections
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software model, no hardware claim
"""
from collections import defaultdict,deque
import json
import sys

from audit_vantage import ROOT,pack,digest
from audit_graft import seal
from glyph_check import LETTERS,prepare,answer,apply,product

PIN = '2e77a4b9fa3f1227a9def3fec4acb704837241e1bab753fbdbb30317742289e2'


def inserted(m,key,exit_to,dead):
    i,c,x = key
    t = [row[:] for row in m['transitions']]
    assert i!=dead and t[i][c]==dead and exit_to!=dead
    t[i][c] = len(t)
    t.append([dead]*len(LETTERS))
    t[-1][x] = exit_to
    return dict(outputs=m['outputs']+[0],transitions=t)


def mistake(m,w):
    s = 0
    for j,c in enumerate(w):
        k = LETTERS.index(c)
        nxt = m['transitions'][s][k]
        if nxt==2:
            return (s,k),w[j+1:]
        s = nxt
    return None


def reach(m,origin,goal):
    seen = {origin}
    todo = deque([(origin,b'')])
    while todo:
        i,w = todo.popleft()
        if goal(i):
            return w
        for c,j in zip(LETTERS,m['transitions'][i]):
            if j not in seen:
                seen.add(j)
                todo.append((j,w+bytes([c])))
    raise AssertionError('missing witness')


def audit(record):
    raw = (ROOT/'glyph_stream.json').read_bytes()
    assert digest(raw)==PIN
    data = json.loads(raw)
    rows = data['rows']
    m = rows['eager']['machine']
    ref = data['reference']
    t = m['transitions']
    dead = 2
    assert not m['outputs'][dead] and set(t[dead])=={dead}
    routes,ws,hold = prepare()
    all_words = set(ws+hold)
    for row in rows.values():
        all_words.update(bytes.fromhex(w) for _,w,_ in row['queries'])
    assert all(answer(m,w)==answer(ref,w)==int(decodes(routes,w)) for w in all_words)
    # Every recorded assignment including the bought readings is shared.
    # Compare every learner's compiled model against its own observations.
    conflicts = {}
    for mode,row in rows.items():
        bought = {bytes.fromhex(w) for _,w,_ in row['queries']}
        conflicts[mode] = [sum(answer(row['machine'],w)!=answer(ref,w) for w in part)
                           for part in (set(ws),bought)]
    # Map learned representatives to true residuals, without search.
    labels = [0]+[apply(ref,bytes.fromhex(e['new'])) for e in rows['eager']['events']]
    missing, = set(range(len(ref['outputs'])))-set(labels)
    assert len(set(labels))==len(t)==15
    gaps = [(i,k) for i,row in enumerate(t) for k,z in enumerate(row)
            if labels[z]!=ref['transitions'][labels[i]][k]]
    (origin,letter), = gaps
    nxt, = [(k,labels.index(u)) for k,u in enumerate(ref['transitions'][missing])
            if u!=labels[dead]]
    j,exit_to = nxt
    hidden = (origin,letter,j)
    true = inserted(m,hidden,exit_to,dead)
    assert not product(ref,true)['wrong']
    visits = [tail for w in ws if (f:=mistake(m,w)) and f[0]==gaps[0]
              for tail in [f[1]]]
    print('hidden',hidden,exit_to,len(visits),sum(v.startswith(LETTERS[j:j+1]) for v in visits))
    print('observed disagreements',conflicts)
    # A word touches at most one possible edge and next-letter key.
    # A live extension must accept some continuation to change any label.
    buckets = defaultdict(set)
    for w in all_words:
        f = mistake(m,w)
        if f and f[1]:
            buckets[f[0]+(LETTERS.index(f[1][0]),)].add(w)
    keys = [(i,k,x) for i,row in enumerate(t) if i!=dead
            for k,z in enumerate(row) if z==dead for x in range(len(LETTERS))]
    prior = [reach(m,0,lambda v:v==i) for i in range(len(t))]
    destinations = [i for i in range(len(t)) if i!=dead]
    end = {i:reach(m,i,lambda v:m['outputs'][v]) for i in destinations}
    keep = []
    for key in keys:
        i,k,x = key
        accepting = []
        for r in destinations:
            world = inserted(m,key,r,dead)
            if any(answer(world,w) for w in buckets.get(key,())):
                continue
            witness = prior[i]+bytes([LETTERS[k],LETTERS[x]])+end[r]
            assert answer(world,witness) and not answer(m,witness)
            assert witness not in all_words
            accepting.append(r)
        if accepting:
            keep.append([key,accepting])
    fixed = [key for key,allowed in keep if exit_to in allowed]
    assert hidden in fixed
    print('union',len(all_words),'all keys',len(keys),'touched',len(buckets),
          'surviving keys',len(keep),'surviving models',sum(len(v) for k,v in keep),
          'fixed exit keys',len(fixed))
    result = dict(conflicts=conflicts,hidden=hidden,exit=exit_to,keys=len(keys),
                  unique=len(all_words),touched=len(buckets),remaining=keep,fixed=len(fixed),
                  shortest=product(m,true)['first'])
    seal('glyph_exit.json',pack(result)+b'\n',record)


def decodes(routes,w):
    if not w:
        return False
    try:
        w[1:].decode(routes[w[0]],errors='strict')
    except UnicodeDecodeError:
        return False
    return True


if __name__=='__main__':
    assert __debug__ and sys.argv[1] in ('record','check')
    audit(sys.argv[1]=='record')
