"""Parity matching and a final-answer certificate on the fixed S5 machine.

FRAME: bridge
MOONSHOT_BRANCH: global_consistency_moments
CORE_TARGET: balanced_s5_pingpong, final bit zero
BRANCH_STATUS: PRUNED
CARRIER: catalytic_tape
OFF_MOONSHOT: necessary condition and positive control, no new whole solver
Research-Gate: diagnostic proof checks, no optimization
REPRO: python3 -B global_consistency.py --check
CONSTRUCTION INPUTS: S5 law, public width, immutable input, one dirty bit
VERIFICATION INPUTS: immutable full oracle and seed snapshot
"""
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
CORE = HERE.parent/'moonshot_core'
sys.path.insert(0,str(CORE))
import core_wall2_harness as h

S = h.S5
OUT = HERE/'global_consistency.json'


def need(p,label):
    if not p:
        raise ValueError(label)


def pull(v):
    return tuple(v[r[S.gR0]] ^ v[r[S.gR1]] for r in S.mul)


def orbit():
    v = tuple(S.nlR)
    states = []
    while v not in states:
        states.append(v)
        v = pull(v)
    a = states.index(v)
    need(a == 4 and len(states) == 32 and all(any(row) for row in states[2:]),'orbit')
    return states,a


def multiply(out,x,y,bank):
    # XOR x*y into out, via the difference between two observations.
    out ^= bank[0] & y
    bank[0] ^= x
    out ^= bank[0] & y
    bank[0] ^= x
    return out


def positive(w):
    # One entry of a time-ordered product of indexed 2x2 matrices.
    # State (running parity, 1). For each i toggle parity by source[i].
    x = tuple(int(i % 3 == 1 or i == w-1) for i in range(w))
    def entry(lo,hi,i,j):
        if hi-lo == 1:
            counts[0] += 1
            return int(i == j) if (i,j) != (0,1) else x[lo]
        mid = (lo+hi)//2
        ans = 0
        for t in range(2):
            left = entry(mid,hi,i,t)
            right = entry(lo,mid,t,j)
            ans = multiply(ans,left,right,bank)
            counts[1] += 1
        return ans
    for seed in (0,1):
        bank,counts = [seed],[0,0]
        ans = entry(0,w,0,1)
        need((ans,bank[0]) == (sum(x)%2,seed),'linear transfer')
    return dict(answer=ans,leaves=counts[0],products=counts[1])


def bit(q,word):
    for x in reversed(word):
        q,b = S.step_rl(q,x)
    return b


def test(w,v):
    # The cut's head really occurs on a balanced instance.
    for ix,source in enumerate(product(range(2),repeat=w)):
        q,y = h.oracle_balanced_s5_pingpong(source,w-1)
        if v[q]:
            break
    need(v[q] == 1,'no reachable witness')
    ans = h.oracle_balanced_s5_pingpong(source,w)[1][0]
    need(bit(q,y) == ans,'cut')
    # One extra full cube at that head. XORing y back removes it.
    # Evaluate both the counterfeit and its repair without using ans.
    calls = 0
    for seed in (0,1):
        bank = [seed]
        fake = corrected = pos = 0
        for x in product(range(2),repeat=w):
            if x == y:
                continue
            raw = bit(q,x)
            fake ^= raw
            pos ^= sum(x)%2
            corrected = multiply(corrected,int(all(x)),v[q],bank)
            calls += 1
        actual_check = multiply(0,int(all(y)),v[q],bank)
        repaired = fake ^ corrected ^ actual_check
        need(bank == [seed] and fake != ans and repaired == ans,'repair')
        need(pos == sum(y)%2,'linear control')
    return dict(w=w,input_number=ix,source=''.join(map(str,source)),head=q,
                cut=''.join(map(str,y)),answer=ans,spurious=fake,repaired=repaired,
                complement_terms_per_seed=calls//2,heads_with_odd_parity=sum(v),
                full_coordinates=120*(1<<w),proper_coordinates=120*((1<<w)-1),
                positive=positive(w))


def main():
    need(sys.argv[1:] in (['--record'],['--check']),'use --record or --check')
    states,a = orbit()
    files = (Path(__file__),Path(h.__file__))
    data = dict(sha256={p.name:sha256(p.read_bytes()).hexdigest() for p in files},
                cycle_start=a,period=len(states)-a,
                orbit_hex=[format(sum(x<<i for i,x in enumerate(row)),'030x')
                           for row in states],
                tests=[test(w,states[w]) for w in range(2,17,2)])
    encoded = json.dumps(data,sort_keys=True,indent=2)+'\n'
    if sys.argv[1:] == ['--record']:
        with OUT.open('x',encoding='ascii') as f:
            f.write(encoded)
    else:
        need(OUT.read_text(encoding='ascii') == encoded,'drift')
    for row in data['tests']:
        print(*(row[k] for k in ('w','source','head','heads_with_odd_parity',
                                 'answer','spurious','repaired')))


if __name__=='__main__':
    main()
