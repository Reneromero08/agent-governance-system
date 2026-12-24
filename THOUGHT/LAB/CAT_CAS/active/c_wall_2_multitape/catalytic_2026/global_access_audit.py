"""Independent checks of the frozen witnesses and prior S5 premise.

FRAME: bridge
CARRIER: catalytic_tape
MOONSHOT_BRANCH: global_access
CORE_TARGET: balanced_s5_pingpong, full output
BRANCH_STATUS: PRUNED
OFF_MOONSHOT: proof checks only
Research-Gate: diagnostic replay of finite proof premises
REPRO: python3 -B global_access_audit.py
CONSTRUCTION INPUTS: graph size and edges, immutable S5 law and width
VERIFICATION INPUTS: recorded counts, original script hash and full oracle outputs
"""
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'moonshot_core'))
from core_wall2_harness import oracle_balanced_s5_pingpong


def check(ok):
    if not ok:
        raise ValueError('certificate mismatch')


def eliminate(rows):
    rank = 0
    for i in range(len(rows)):
        pivot = next((j for j in range(rank,len(rows)) if rows[j] >> i & 1), None)
        if pivot is None:
            continue
        rows[rank], rows[pivot] = rows[pivot], rows[rank]
        for j in range(rank+1,len(rows)):
            if rows[j] >> i & 1:
                rows[j] ^= rows[rank]
        rank += 1
    return rank


def graph_replay(row):
    n = row['n']
    vertices = range(n)
    edges = [ (i,j) for i,j in combinations(vertices,2)
              if row['edges'] and (i^j).bit_count() == 1 ]
    check(len(edges) == row['edges'])
    # Generate independent subsets by adding only nonadjacent vertices.
    sets = [frozenset()]
    for v in vertices:
        forbidden = {i for i,j in edges if j == v}
        sets += [s | {v} for s in sets if not forbidden & s]
    check(all(frozenset([v]) in sets for v in vertices))
    even = [s for s in sets if len(s)%2 == 0]
    check(len(even) == row['verdicts'] and not row['isolated_without_parity_at_zero'])
    check(row['runs'] == 4*2**n and row['erased']*2 == row['runs'])
    cuts = [tuple(range(8))] if n == 16 else combinations(vertices,n//2)
    ranks = []
    for cut in cuts:
        other = sorted(set(vertices)-set(cut))
        rows = [0]*(2**(n//2))
        for s in even:
            i = sum(2**cut.index(v) for v in s if v in cut)
            j = sum(2**other.index(v) for v in s if v in other)
            rows[i] |= 2**j
        ranks.append(eliminate(rows))
    mat = row['matrix']
    check((min(ranks),max(ranks),len(ranks)) == (mat['minimum'],mat['maximum'],mat['cuts']))
    print('graph',n,len(edges),len(even),len(ranks),min(ranks),max(ranks))


def core_replay(w):
    outputs = []
    for x in range(1<<w):
        q, bits = oracle_balanced_s5_pingpong(tuple(map(int,format(x,'0%db'%w))),w)
        outputs.append((q<<w) | int(''.join(map(str,bits)),2))
    check(len(set(outputs)) == 1<<w)
    for j in range(w):
        signatures = set()
        for x,a in enumerate(outputs):
            if not x>>j & 1:
                b = outputs[x | 1<<j]
                signatures.add((b & ~a, a & ~b))
        check(len(signatures) == 1<<(w-1))
    print('S5',w,'oriented edges',w*2**(w-1))


if __name__ == '__main__':
    receipt = json.loads((HERE/'global_access.json').read_text())
    check(receipt['source'] == sha256((HERE/'global_access.py').read_bytes()).hexdigest())
    check([(r['n'],r['edges']) for r in receipt['cases']] == [(4,4),(8,12),(16,32),(8,0)])
    for row in receipt['cases']:
        graph_replay(row)
    for width in (4,6,8,10,12):
        core_replay(width)
