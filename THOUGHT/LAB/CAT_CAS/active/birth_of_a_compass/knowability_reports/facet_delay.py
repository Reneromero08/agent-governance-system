"""Check the maximum number of initial simultaneous questions at the optimal price.

FRAME: readout
OFF-FRAME: one-bit access to a persistent anonymous Lab map
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B -W error facet_delay.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, autonomous measurement synthesis from failed separation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software readout with a persistent route and exact replies
"""
from itertools import product
import json
from audit_graft import ROOT, open_record

PIN = '0a479d044e2ab7f953ee18058e5ecc6abb53f44714491d7b7ce8b822de14b69b'


def main():
    assert __debug__
    panels = open_record((ROOT/'facet.holo').read_bytes(), PIN, 'compass.facet.v1')['panels']
    proofs = json.loads((ROOT/'facet_certificates.json').read_bytes())
    # Minimize external path length for an unrestricted binary decision tree.
    h = [0, 0]
    for m in range(2, 441):
        h.append(m+min(h[a]+h[m-a] for a in range(1, m)))

    def splits(n, cost):
        return [a for a in range(1, n) if n+h[a]+h[n-a] <= cost]

    for key, panel in sorted(panels.items()):
        rows, cert = panel['rows'], proofs[key]
        n = len(rows)
        cap = n//11
        assert all(sum(r[i] == j for r in rows) == cap
                   for i, j in product(range(11), repeat=2))
        # A smaller root cannot tie the verified optimum.
        assert [a for a in splits(n, cert['price']) if a in range(cap, 4*cap+1, cap)] == [4*cap]
        p, q = 4*cap, 7*cap
        left, right = (h[p], h[q]) if n != 110 else (cert['stride'][4], cert['stride'][7])
        assert left+right+n == cert['price']
        A, B = splits(p, left), splits(q, right)
        common = [(a, b) for a, b in product(A, B) if a+b <= p]
        print(key, 'minimum second positives', min(A), min(B), 'cap', p)
        if not common:
            assert '' in cert['forced']
            continue
        assert n == 275 and common == [(36, 64)]
        assert not cert['forced'] and not cert['unknown'] and len(cert['shared']) == 99
        a, b = common[0]
        cells = (a, p-a, b, q-b)
        counts = [min(splits(s, h[s])) for s in cells]
        assert counts == [16, 32, 32, 47] and sum(counts) > p
        # Check that the advertised two fixed probes really attain the
        # optimum, using raw forward permutations and no search routine.
        j, mask = panel['programs']['live'][:2]
        k, mask2, *roots = cert['shared']['']
        def bit(r, out, src):
            return any(v == out and src >> u & 1 for u, v in enumerate(r))

        def route(r, t):
            length = 2
            while t >= 0:
                out, src, yes, no = cert['nodes'][t]
                t = yes if bit(r, out, src) else no
                length += 1
            return -1-t, length

        groups, calls = [0]*4, 0
        for i, r in enumerate(rows):
            index = 2*int(not bit(r, j, mask))+int(not bit(r, k, mask2))
            groups[index] += 1
            leaf, depth = route(r, roots[index])
            assert leaf == i
            calls += depth
        assert tuple(groups) == cells and calls == cert['price']
        print('two fixed', (j, mask), (k, mask2), groups, calls,
              'minimum third positives', counts, sum(counts))


if __name__ == '__main__':
    main()
