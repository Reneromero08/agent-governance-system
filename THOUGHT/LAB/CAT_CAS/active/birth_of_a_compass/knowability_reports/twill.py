"""Construct experiments from the histogram of anonymous local histories.

FRAME: readout
OFF-FRAME: local communication on archived binary fields
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_twill.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, synthesize new local measurements from observed indistinguishability
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software reference with simulated distributed reads
"""
from collections import Counter, defaultdict
from math import comb,lcm
from random import Random

MODES = ('live','linear','relay','random','row','column','alternate','breadth')


def routing(hist,commands,port):
    groups = defaultdict(list)
    counts = Counter()
    capacity = Counter()
    t = len(commands)
    for record,n in sorted(hist.items()):
        sent,received = 0,0
        for j,(direction,mask) in enumerate(commands):
            if direction==port:
                sent = 2*sent+int(record>>(t-j) in mask)
                received = 2*received+((record>>(t-1-j))&1)
        groups[sent].append((record,n))
        capacity[received] += n
        counts[received] += comb(n,2)
    assert all(sum(n for r,n in members)==capacity[key] for key,members in groups.items())
    common = lcm(*(comb(n,2) for n in capacity.values() if n>1))
    return [(members,capacity[k],counts[k]*common//(comb(capacity[k],2) or 1))
            for k,members in groups.items()],common


def construct(bins):
    output = set()
    for members,n,_ in bins:
        ways = {0:()}
        for r,mass in members:
            for k,subset in tuple(ways.items()):
                ways.setdefault(k+mass,subset+(r,))
        target = min(ways,key=lambda k:(abs(n-2*k),k))
        output.update(ways[target])
    return output


def objective(bins,mask):
    score = 0
    for members,n,weight in bins:
        w = sum(m for r,m in members if r in mask)
        score += weight*w*(n-w)
    return score


def choose(hist,commands,mode,rng):
    t = len(commands)
    if mode=='random':
        port = rng.randrange(2)
        return port,{r for r in sorted(hist) if rng.randrange(2)}
    if mode in ('row','column','alternate','breadth'):
        port = dict(row=0,column=1,alternate=t%2,breadth=t%2)[mode]
        bit = t-t//2 if mode=='breadth' else 0
        return port,{r for r in hist if r>>bit&1}
    best,unit = -1,1
    for port in range(2):
        bins,d = routing(hist,commands,port)
        if mode=='live':
            masks = [construct(bins)]
        else:
            forms = range(1,2<<(t)) if mode=='linear' else (1<<j for j in range(t+1))
            masks = ({r for r in hist if (r&f).bit_count()%2} for f in forms)
        for mask in masks:
            score = objective(bins,mask)
            if score*unit>best*d:
                answer = port,mask
                best,unit = score,d
    return answer


def deploy(bits,routes,mode):
    state = list(bits)
    commands = []
    rng = Random(57001)
    for _ in range(8):
        port,mask = choose(Counter(state),commands,mode,rng)
        commands.append((port,mask))
        state = [2*r+int(state[i] in mask) for r,i in zip(state,routes[port],strict=True)]
    return dict(commands=[[p,sorted(m)] for p,m in commands],final=state)
