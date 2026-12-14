"""Passive signed observations and legal movements, independent of the fitted programs.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn which observation failures can be repaired by reversible changes of view
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite public permutation actions and noiseless observations
"""
from fractions import Fraction
from functools import cache
from itertools import product
from carry import hashes,check
from CAT_CAS.active.birth_of_a_compass.discovery_law import independent as ind

PATH = '../../discovery_law/independent.py'
check(hashes(PATH)[PATH]=='dde10f950c8f38158d827dfa49e8003eabfd09f617bd74be08ab1c1205d68419',
      'Frame convention changed')
G = ind.group(4)
INDEX = {x:i for i,x in enumerate(G)}
BACK = list(map(ind.inverse,G))
SAMPLE = (2,3,1,4)
ACTIONS = [(2,1,3,4),(1,3,2,4),(1,2,4,3),(-1,2,3,4)]


def engine(side):
    check(side in ('right','left'),'Which access')
    return [[INDEX[ind.act(m,g) if side=='right' else ind.act(g,m)] for m in G] for g in ACTIONS]


def observed(a):
    return [x[:2] for x in ind.replies(a,G,BACK)]


def compose(x,y):
    return tuple(y[j-1] if j>0 else -y[-j-1] for j in x)


def conjugate(a,m):
    b = [0]*4
    for i,k in enumerate(m):
        b[abs(k)-1] = i+1 if k>0 else -i-1
    return compose(compose(b,a),m)


def signatures(sequence):
    groups = {}
    for j,key in enumerate(sequence):
        groups.setdefault(key,[]).append(j)
    return list(groups.values())


@cache
def exhaustive_left(orbit):
    # Every m -> g m is a conjugate probe on the original frame.
    return signatures(tuple(conjugate(x,m)[:2] for x in orbit) for m in G)


def exhaustive(a,side):
    if side=='right':
        # m -> m g applies g^-1 r g to the response r. Enumerate the
        # entire group on the response, independently of the generators.
        rows = [conjugate(a,m) for m in G]
        check(all(len(group)==1 for group in all_response_classes()),'Lost full reply')
        return signatures(rows)
    orbit = tuple(sorted(set(conjugate(a,g) for g in G)))
    return exhaustive_left(orbit)


@cache
def all_response_classes():
    return signatures(tuple(conjugate(r,g)[:2] for g in G) for r in G)


def all_moves_verified():
    observed_group = {(1,2,3,4)}
    while True:
        new = observed_group | {compose(x,y) for x,y in product(observed_group,ACTIONS)}
        if new==observed_group:
            break
        observed_group = new
    check(new==set(G) and len(new)==384,'Wrong access')


def score(groups):
    u = v = w = ambiguous = 0
    opposite = 0
    support = set()
    for cell in groups:
        n = len(cell)
        yes = sum(G[i][0]*G[i][1]>0 for i in cell)
        top = max(yes,n-yes)
        u += n*int(3*top>=2*n)
        v += n*int(4*top>=3*n)
        w += n*int(top==n)
        opposite += yes*(n-yes)
        support.add(str(Fraction(top,n)))
        ambiguous += n*int(top!=n)
    check(w+ambiguous==384,'Lost frames')
    return dict(profile=[u,v,w],mixed_pairs=opposite,forced=w,classes=len(groups),
                gap=u-v-3*w,support=sorted(support))
