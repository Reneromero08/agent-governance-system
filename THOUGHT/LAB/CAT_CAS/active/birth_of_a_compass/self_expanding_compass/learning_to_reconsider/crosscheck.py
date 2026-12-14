"""Check final choices directly from literal collisions of opposite answers.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B crosscheck.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, verify compressed action selection on raw frames
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite B4 conjugations and one hidden menu
"""
from collections import defaultdict
from itertools import combinations
from sys import argv
from archive import check,load,emit,ident,source
from transfer_banks import signed

PIN = 'd47e79a6448ce70947e26993dfc7c0fabdfdf1807d13a91bec9bd872d54df636'


def certify(certificate,values):
    masks = [int(x,16) for x in certificate['masks']]
    check(set(masks)==set(values),'Missing payoff')
    rows = [masks[i] for i in certificate['incompatible']]
    check(len(rows)==len(certificate['rankings'])==certificate['messages'],'Codebook gap')
    for x,y in combinations(rows,2):
        check(x|y not in (x,y),'Not forced to send distinct codes')
    for x,code in zip(values,certificate['codes'],strict=True):
        order = certificate['rankings'][code]
        check(sorted(order)==list(range(384)),'Wrong menu')
        bits = [x>>a&1 for a in order]
        check(bits==sorted(bits,reverse=True),'Suboptimal response')


def run(mode):
    trial = load('choice.holo',PIN)
    out = trial['answer']
    lib = signed()
    g = lib.group(4)
    inv = [lib.inverse(f) for f in g]
    yes = [i for i,f in enumerate(g) if f[0]*f[1]>0]
    no = [i for i,f in enumerate(g) if f[0]*f[1]<0]
    # A 192 x 192 bit matrix records the opposite-vote pairs the
    # observer cannot yet distinguish. No group reductions used.
    collisions,profiles,posteriors = [],[],[]
    for query in g:
        readings = lib.replies(query,g,inv)
        blocks = defaultdict(int)
        for j,i in enumerate(no):
            blocks[readings[i]] |= 1<<j
        collisions.append(sum(blocks[readings[i]]<<(192*j) for j,i in enumerate(yes)))
        counts = defaultdict(lambda:[0,0])
        for i,f in enumerate(g):
            counts[readings[i]][int(f[0]*f[1]>0)] += 1
        posteriors.append(tuple(384*counts[r][1]//sum(counts[r]) for r in readings))
        profiles.append(tuple(sum(max(x,384-x)>=v for x in posteriors[-1]) for v in (256,288,384)))
    # Intersect collision matrices for every ordered pair. A nonempty
    # intersection is a literal witness against guaranteed resolution.
    wins = [sum(1<<j for j,b in enumerate(collisions) if not a&b) for a in collisions]
    certify(out['first'],wins)
    all_values = {sum(1<<i for i,v in enumerate(collisions) if not z&v)
                  for z in {a&b for a in collisions for b in collisions}}
    # Every fixed history is equivalent to some length-two history in
    # this atlas. Check the unlabelled set and the second certificate.
    full = out['universe']
    lookup = [int(x,16) for x in full['masks']]
    check(set(lookup)==all_values,'Missing longer-plan statuses')
    codes = {j:c for c,chain in enumerate(full['chains']) for j in chain}
    certify(dict(full,codes=[codes[i] for i in range(len(lookup))]),lookup)
    # Direct max over all two-item menus for each message, independent
    # of the sorted frequency formula used to construct the receipt.
    counts = {}
    for label,keys in [('none',[None]*384),('certain',[x==0 for x in collisions]),
                       ('profile',profiles),('posterior',posteriors),('derived',out['first']['codes'])]:
        groups = defaultdict(list)
        for key,x in zip(keys,wins,strict=True):
            groups[key].append(x)
        total = 0
        for group in groups.values():
            freq = [sum(x>>a&1 for x in group) for a in range(384)]
            total += sum(max(x,y) for x,y in combinations(freq,2))
        counts[label] = [len(groups),total]
        check(counts[label]==out['scores'][label],'Score changed')
    q = out['example']
    x,y = [g.index(tuple(v)) for v in q['first']]
    a,b = [g.index(tuple(v)) for v in q['next']]
    grid = [[(wins[i]>>j)&1 for j in (a,b)] for i in (x,y)]
    check(grid==[[1,0],[0,1]] and posteriors[x]==posteriors[y],'No reversed preference')
    print('literal forecast classes',len(all_values),'counts',counts,'grid',grid,flush=True)
    emit('direct.holo',mode,dict(parent=PIN,outputs=ident(wins),counts=counts,grid=grid,
                                   masks=len(all_values),source=source('crosscheck.py')))


if __name__=='__main__':
    run(argv[1])
