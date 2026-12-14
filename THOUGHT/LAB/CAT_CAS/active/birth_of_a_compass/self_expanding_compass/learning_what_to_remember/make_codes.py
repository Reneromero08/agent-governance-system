"""Find incompatible histories and explicit decoders on the full signed group.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_codes.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, certify the joint cost of choosing a probe and recovering a vote
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite B4 histories with shared tables and fixed-length one-way memory
"""
from itertools import combinations
from collections import defaultdict
from sys import argv
from evidence import check,ident,source,seal
from transfer_banks import signed


def members(x):
    while x:
        v = x&-x
        yield v.bit_length()-1
        x -= v


def compute():
    lib = signed()
    frames = lib.group(4)
    n = len(frames)
    inv = list(map(lib.inverse,frames))
    vote = [int(f[0]*f[1]>0) for f in frames]
    # bad[f][g] is the mask of second probes that give f,g an identical
    # reply despite their opposite votes. No archived payoff table is used.
    bad = [[0]*n for f in frames]
    cells = {}
    records = []
    for i,p in enumerate(frames):
        blocks = defaultdict(list)
        for j,r in enumerate(lib.replies(p,frames,inv)):
            blocks[r].append(j)
        group = []
        for row in blocks.values():
            for a,b in combinations(row,2):
                if vote[a]!=vote[b]:
                    bad[a][b] |= 1<<i
                    bad[b][a] |= 1<<i
            group.append(cells.setdefault(tuple(row),len(cells)))
        records.append(group)
    rows = list(cells)
    cross = []
    for cell in rows:
        out = [0]*n
        for f in cell:
            for j,mask in enumerate(bad[f]):
                out[j] |= mask
        cross.append(out)
    def contact(i,j):
        value = 0
        for f in rows[j]:
            value |= cross[i][f]
        return value
    failure = [contact(j,j) for j in range(len(rows))]
    full = (1<<n)-1
    wins = {}
    scopes = defaultdict(set)
    unique = []
    for p,panel in enumerate(records):
        win = full
        for j in panel:
            win &= ~failure[j]
        for j in panel:
            check(wins.setdefault(j,win)==win,'History requires separate first action')
        scopes['all'].update(panel)
        if all(2*sum(vote[i] for i in rows[j])==len(rows[j]) for j in panel):
            scopes['balanced'].update(panel)
            unique.append(p)
    # If two histories share a code, a second probe with opposite-vote
    # collisions anywhere on their union cannot be used for that code.
    # An adversary can choose a two-item menu when both global win sets
    # intersect the bad probes. For a repeated item add a central probe.
    near = [0]*len(rows)
    for i,cell in enumerate(rows):
        for j in range(i):
            d = failure[i]|failure[j]
            if wins[i]&d and wins[j]&d:
                continue
            d |= contact(i,j)
            if not (wins[i]&d and wins[j]&d):
                near[i] |= 1<<j
                near[j] |= 1<<i
    results = {}
    for name,scope in scopes.items():
        # Large packing of pairwise incompatible partial observations.
        pool = sum(1<<i for i in scope)
        packing = []
        while pool:
            best = min(members(pool),key=lambda j:(near[j]&pool).bit_count())
            packing.append(best)
            pool &= ~(near[best]|(1<<best))
        # Require equal win masks and no opposite-vote collisions at
        # any winning probe in a shared class. This stricter condition
        # permits refusal without spending on infeasible menus.
        groups = defaultdict(list)
        for i in sorted(scope):
            for bucket in groups[wins[i]]:
                if all(not contact(i,j)&wins[i] for j in bucket):
                    bucket.append(i)
                    break
            else:
                groups[wins[i]].append([i])
        buckets = [bucket for group in groups.values() for bucket in group]
        print(name,len(scope),len(packing),len(buckets),flush=True)
        results[name] = dict(lower=packing,upper=buckets)
    return dict(frames=frames,cells=rows,balanced=unique,first=sum(map(len,records)),
                scopes=results,source=source('make_codes.py'))


if __name__=='__main__':
    seal('joint_codes.holo',argv[1],compute())
