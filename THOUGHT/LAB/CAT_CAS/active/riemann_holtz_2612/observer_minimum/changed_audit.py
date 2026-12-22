"""Independent permutation replay, middle images and oriented output changes.

FRAME: calibration
CARRIER: catalytic_tape
MOONSHOT_BRANCH: changed_endpoint
CORE_TARGET: balanced_s5_pingpong
BRANCH_STATUS: PRUNED
REPRO: python3 -B -W error changed_audit.py
"""
from collections import Counter
from hashlib import sha256
from itertools import permutations
import json
from pathlib import Path

if not __debug__:
    raise RuntimeError("require assertions")
R = json.loads(Path(__file__).with_name("changed_receipt.json").read_text())
P = {q: i for i, q in enumerate(permutations(range(5)))}
G = (((1, 2, 3, 4, 0), (1, 0, 2, 3, 4)),
     ((1, 2, 0, 3, 4), (0, 4, 1, 2, 3)))


def snapshots(x, w):
    a = [x >> i & 1 for i in range(w)]
    q = tuple(range(5))
    for r in range(w):
        for i in range(w) if r%2 == 0 else range(w-1, -1, -1):
            # Right one uses the inverse of the listed reverse cycle.
            g = G[r%2][a[i]]
            if r%2 and a[i]:
                q = tuple(q[g.index(j)] for j in range(5))
            else:
                q = tuple(q[j] for j in g)
            if r%2:
                a[i] ^= q[2] == 4 or (q[4] > q[3] and q[1] != 1)
            else:
                a[i] ^= q[3] == 0 or (q[0] > q[1] and q[2] != 2)
        if r%2:
            yield (P[q] << w) | sum(b << j for j, b in enumerate(a))


def edge_test(f, w):
    # An injective signed change for each fixed last coordinate also
    # rules out an earlier merge. Fix all other unread bits to zero.
    for j in range(w):
        pairs = set()
        for x in range(1 << w):
            if x & (1 << j):
                continue
            lo, hi = f[x], f[x | (1 << j)]
            assert lo != hi
            pairs.add((hi & ~lo, lo & ~hi))
        assert len(pairs) == 1 << (w-1)


def audit(row):
    w = row['w']
    n = 1 << w
    a = w//6
    b = w//2-a
    left, right = {}, {}
    out = []
    changes = Counter()
    for x in range(n):
        seq = list(snapshots(x, w))
        left[seq[a-1]] = x
        right[seq[b-1]] = x
        out.append(seq[-1])
        changes['tape_changed'] += bool((x ^ seq[-1]) & (n-1))
        changes['head_only'] += seq[-1] != x and (x ^ seq[-1]) % n == 0
    assert len(left) == len(right) == n
    assert sha256(b''.join(y.to_bytes(4, 'little') for y in out)).hexdigest() == row['endpoint_hash']
    s = Counter(row['stats'])
    assert s['restored'] == 2*n and s['route_wrong'] == 2*n
    both = left.keys() & right.keys()
    same = sum(left[z] == right[z] for z in both)
    assert s['escape'] == 2*same and s['probe'] == 2*(len(both)-same)
    assert s['unique'] == 2*(n-len(both))
    assert s['reads'] == 2*n*w+s['probe']+s['escape']*w
    err = sum(z%2 for z in left) + sum(1-z%2 for z in right)
    assert s['repair_damaged'] == err-same == s['changed_bank']
    assert all(s[k] == v for k, v in changes.items())
    for cut in row['cuts']:
        edge_test([v ^ (x if cut['delta'] else 0) for x, v in enumerate(out)], w)
        assert cut['max_class'] == [1]*w+[n]
        assert cut['clean_lower'] == list(range(w))+[0]
    assert row['dag']['edges'] == 2*(n-1)
    return w*n//2


if __name__ == '__main__':
    edges = sum(audit(r) for r in R['runs'])
    print('PASS independent endpoints, images, repair faults and', edges,
          'oriented edges per output representation')
