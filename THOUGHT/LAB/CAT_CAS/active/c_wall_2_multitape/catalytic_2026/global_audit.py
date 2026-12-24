"""Independent check of a parity-consistency obstruction and its repair.

FRAME: calibration
MOONSHOT_BRANCH: global_consistency_moments
CORE_TARGET: balanced_s5_pingpong, final bit zero
BRANCH_STATUS: PRUNED
CARRIER: catalytic_tape
OFF_MOONSHOT: finite proof certificates, no solver
Research-Gate: diagnostic audit, no promotion
REPRO: python3 -B global_audit.py --check
"""
from hashlib import sha256
from itertools import permutations
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
CORE = HERE.parent/'moonshot_core'
OUT = HERE/'global_audit.json'
P = list(permutations(range(5)))
L = [(1,2,3,4,0),(1,0,2,3,4)]
R = [(1,2,0,3,4),(0,2,3,4,1)]


def need(ok,label):
    if not ok:
        raise ValueError(label)


def flip(p,back):
    if back:
        return int((p[4] > p[3] and p[1] != 1) or p[2] == 4)
    return int(p[0] > p[1] and p[2] != 2 or p[3] == 0)


def permute(p,g):
    return tuple(p[i] for i in g)


def literal(word,t):
    p = P[0]
    row = list(map(int,word))
    for step in range(t):
        b = step%2
        for i in (reversed(range(len(row))) if b else range(len(row))):
            p = permute(p,(R if b else L)[row[i]])
            row[i] ^= flip(p,b)
    return P.index(p), ''.join(map(str,row))


def rank(vs):
    pivots = {}
    for x in vs:
        while x:
            i = x.bit_length()
            if i not in pivots:
                pivots[i] = x
                break
            x ^= pivots[i]
    return len(pivots)


def verify():
    path = HERE/'global_consistency.json'
    raw = json.loads(path.read_bytes())
    for src in [HERE/'global_consistency.py',CORE/'core_wall2_harness.py']:
        need(sha256(src.read_bytes()).hexdigest()==raw['sha256'][src.name],'sources')
    # Evolve sets of permutations with odd multiplicity from identity.
    # Translate each resulting set by each starting permutation.
    supp = {P[0]}
    tests = {r['w']:r for r in raw['tests']}
    heads = []
    for w in range(33):
        if w == 4:
            fourth = supp.copy()
        if w == 32:
            need(supp == fourth, 'full group algebra cycle')
        vectors = [0]*8
        for i,q in enumerate(P):
            mask = 0
            for g in supp:
                p = permute(q,g)
                mask ^= (P.index(p)<<1) | flip(p,True)
            for k in range(8):
                vectors[k] |= ((mask>>k)&1)<<i
        ref = int(raw['orbit_hex'][w if w<32 else 4],16)
        need(vectors[0] == ref and ref != 0, 'forward orbit')
        need(rank(vectors)==8, 'all eight residuals independent')
        if w in tests:
            r = tests[w]
            need(literal(r['source'],w-1)==(r['head'],r['cut']), 'true prefix')
            need(ref >> r['head'] & 1, 'reachable head')
            need(int(literal(r['source'],w)[1][0])==r['answer']==r['repaired']
                 and r['answer'] != r['spurious'], 'final bit')
            # Deleting any one bit pairs every word with its XOR neighbor.
            # Pairwise S5 evaluation using the raw 5-tuples, no core import.
            a = P[r['head']]
            words = 1 << w
            vals = bytearray(words)
            for i in range(words):
                p = a
                for j in range(w-1,-1,-1):
                    p = permute(p,R[(i>>j)&1])
                vals[i] = (i&1) ^ flip(p,True)
            need(sum(vals)%2==1,'full coefficient')
            # A Boolean weight differs by the full cube exactly if every
            # single-coordinate deletion sums to zero and the weight is nonzero.
            # Enumerate the actual two sides, including a nonlinear relabeling.
            true = int(r['cut'][::-1],2)
            need(vals[true] == r["answer"] and (sum(vals)-vals[true])%2 == r["spurious"],"two sides")
            for encoding in (lambda i:i,lambda i: (i^(i>>1)) ^ (((i^(i>>1))&3)==3)*4 if w>=3 else i^(i>>1)):
                # Check bijectivity independently and verify all (w-1)-marginals.
                cols = [encoding(i) for i in range(words)]
                need(len(set(cols)) == words,'bijective coordinates')
                for j in range(w):
                    defect = bytearray(words)
                    for i,k in enumerate(cols):
                        if i != true:
                            defect[k & ~(1<<j)] ^= 1
                    defect[cols[true] & ~(1<<j)] ^= 1
                    need(not any(defect),'proper subset mismatch')
            heads.append(dict(w=w,scalar_odd_heads=ref.bit_count(),
                              output_residual_rank=rank(vectors),
                              deletions_per_encoding=w*(words//2)))
        nxt = set()
        for g in supp:
            for h in R:
                nxt.symmetric_difference_update((permute(g,h),))
        supp = nxt
    return dict(source=sha256(path.read_bytes()).hexdigest(),checks=heads)


if __name__=='__main__':
    need(sys.argv[1:] in (['--check'],['--record']),'use --check or --record')
    result = verify()
    payload = json.dumps(result,sort_keys=True,indent=2)+'\n'
    if sys.argv[1:] == ['--record']:
        with OUT.open('x',encoding='ascii') as f:
            f.write(payload)
    else:
        need(OUT.read_text(encoding='ascii')==payload,'audit drift')
    print([(r['w'],r['scalar_odd_heads'],r['output_residual_rank']) for r in result['checks']])
