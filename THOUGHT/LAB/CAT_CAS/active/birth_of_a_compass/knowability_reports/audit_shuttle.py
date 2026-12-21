"""Blind table learning and sealed universal register translations.

FRAME: readout
OFF-FRAME: finite opaque operations and one writable register
CARRIER: catalytic_tape
REPRO: python3 -B audit_shuttle.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, synthesizing reusable updates from conflicting histories
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software service, no hardware claim
"""
from collections import Counter
from itertools import product,permutations
from random import Random
from resource import getrusage,RUSAGE_SELF
from time import process_time
import json
import sys

from audit_vantage import ROOT,pack,digest,transition,envelope,open_record
from audit_graft import seal
from shuttle import infer,compile_tree,Bound
from shuttle_check import evaluate,play,verify,closure

KIND = 'compass.shuttle.v1'
CLASP = 'd9d9d1d48ffec5e0452a8119fbd40e2c27740fe28c42ad59f34cfc494d0d4389'
HINGE = '20c99e251882869ed78f5fa4782d950d0745399e46b05745388bd27ffd8cafdf'


def devices():
    previous = open_record((ROOT/'clasp.holo').read_bytes(),CLASP,'compass.clasp.v1')
    prior = open_record((ROOT/'hinge.holo').read_bytes(),HINGE,'compass.hinge.v1')
    assert prior['prior']
    yield 'prior',2,[previous['table'][x+8*(x&1)] for x in range(8)]
    for t in range(256):
        yield 'bit'+str(t),2,[t>>x&1 for x in range(8)]
    rng = Random(1005101)
    perms = list(permutations(range(3)))
    for j,q in enumerate([3,5,6]+[3]*12):
        f = {}
        for c,b,a in product(range(q),repeat=3):
            if j<2:
                z = (a-b+c)%q
            elif j==2:
                z = perms.index(tuple(perms[a][perms[b][perms[c][i]]] for i in range(3)))
            else:
                z = rng.randrange(q)
            f[a,b,c] = z
        symbols = rng.sample(range(q),q)
        ports = rng.sample(range(3),3)
        encoded = [None]*q**3
        for v,z in f.items():
            ix = sum(symbols[v[p]]*(q**i) for i,p in enumerate(ports))
            encoded[ix] = symbols[z]
        yield 'fresh'+str(j),q,encoded


def measure(f,q):
    tape = bytearray([211])
    answers = {}
    for v in product(range(q),repeat=3):
        idx = v[0]+q*v[1]+q*q*v[2]
        tape[0] ^= f[idx]
        answers[v] = tape[0]^211
        tape[0] ^= f[idx]
        assert tape[0]==211
    return answers


def failure_of_shrinking(f):
    # Hinge needs correcting any one disagreement to preserve success.
    for v,y in f.items():
        for i in range(3):
            u = list(v)
            u[i] = y
            if f[tuple(u)]!=y:
                return [list(v),y,i,f[tuple(u)]]
    return None


def balanced(depth,offset=0):
    if depth==0:
        return offset
    return [balanced(depth-1,offset+i*3**(depth-1)) for i in range(3)]


def main(mode):
    assert __debug__ and mode in ('record','check')
    record = mode=='record'
    bank,history,events = {},[],[]
    cpu,states = Counter(),Counter()
    rng = Random(1005201)
    start = process_time()
    for label,q,f in devices():
        table = measure(f,q)
        e = dict(label=label,q=q,f=f,broken=failure_of_shrinking(table),jobs=[])
        cpu['setup'] += process_time()-start
        for m in ('live','cold','restricted'):
            start = process_time()
            incoming = bank if m=='live' else {}
            updated = {key:words[:] for key,words in incoming.items()}
            e[m] = infer(table,q,updated,remember=m=='live',expose=m!='restricted')
            cpu[m] += process_time()-start
            start = process_time()
            verify(f,q,e[m])
            cpu['verify'] += process_time()-start
            if m=='live':
                start = process_time()
                history.append(transition(bank,updated,'induce',len(history)))
                packet = envelope(KIND,updated,history,'compile single register')
                e['pin'] = digest(packet)
                e['bytes'] = len(packet)
                bank = open_record(packet,e['pin'],KIND)
                cpu['holo'] += process_time()-start
        cert = e['live']['cert']
        if q==2:
            start = process_time()
            e['closure'] = closure(f)
            if cert:
                assert e['closure']['first_missing'][cert[0]['k']] is None
            cpu['closure'] += process_time()-start
        if cert:
            for depth in range(1,6):
                expr = balanced(depth)
                start = process_time()
                try:
                    base,word = compile_tree(expr,cert)
                except Bound:
                    e['jobs'].append(dict(depth=depth,cap=True))
                    break
                cpu['compile'] += process_time()-start
                start = process_time()
                samples = [[rng.randrange(q) for _ in range(3**depth)] for _ in range(8)]
                for x in samples:
                    assert evaluate(f,q,expr,x)==play(f,q,cert[0]['k'],x,base,word)
                cpu['deploy_check'] += process_time()-start
                e['jobs'].append(dict(expr=expr,base=base,word=word,assignments=samples))
        events.append(e)
        states['certified' if cert else 'unresolved'] += 1
        if q!=2 or label in ('prior','bit150'):
            print(label,cert or [r['status'] for r in e['live']['log']],flush=True)
        start = process_time()
    seal('shuttle.holo',packet,record)
    seal('shuttle_stream.json',pack(events)+b'\n',record)
    cpu['archive'] += process_time()-start
    print(dict(states),dict(cpu),getrusage(RUSAGE_SELF).ru_maxrss)


if __name__=='__main__':
    main(sys.argv[1])
