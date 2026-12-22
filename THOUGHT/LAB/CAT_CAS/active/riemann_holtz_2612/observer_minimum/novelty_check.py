"""Recheck controls, logical overlap and geometry without Choi diagonalization.

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B novelty_check.py
"""
import json
from math import log2, prod
from pathlib import Path
from itertools import product
import numpy as np

assert __debug__
data = json.loads(Path(__file__).with_name('novelty.json').read_text())


def sample(rng, n):
    a = rng.standard_normal((n, n))+1j*rng.standard_normal((n, n))
    q, r = np.linalg.qr(a)
    return q*(np.diag(r)/abs(np.diag(r)))


def entropy(p):
    return round(sum(-x*log2(x) for x in p if x), 9)


def controls():
    motion = data['motion']
    assert motion['scalar'] == dict(distinct_rays=1, span=1, state_entropy=0)
    assert motion['irrational'] == dict(distinct_rays=64, span=3, state_entropy=0)
    roots = np.exp(2j*np.pi*np.sqrt([0, 2, 3]))
    assert min(abs(roots[1]**np.arange(1, 64)-1)) > 1.e-8
    assert abs(np.linalg.det(np.vander(roots))) > 1.e-8
    assert data['seeds'] == [78531, 78532]
    for seed in data['seeds']:
        rng = np.random.default_rng(seed)
        sample(rng, 3)
        for d in (2, 3):
            sample(rng, 2*d)
            a = sample(rng, 4*d)[:2*d, :d]
            # An output of the complementary map distinguishes inputs.
            effect = a.conj().T @ a
            vals = np.linalg.eigvalsh(effect)
            assert vals[-1]-vals[0] > 1.e-8
            rows = motion['channels'][str(d)]
            assert len(rows) == 6
            for key, r in zip(['isometry', 'erase', 'dephase', 'generic', '0.5', '0.25'],
                              [1, 2*d, d, 2, 2, 2]):
                sample(rng, r)
                ok = key in ('isometry', '0.5', '0.25')
                expected = dict(input=d, output=2*d, reversible=ok, choi_rank=r)
                if ok:
                    weights = [1] if r == 1 else [float(key), 1-float(key)]
                    expected.update(weights=weights, fresh_bits=entropy(weights))
                assert rows[key] == expected


def flag(p):
    # Symbolic action on every matrix unit. Keeping the flag selects
    # the inverse flip. Fixing only the visible flag leaves a random flip.
    out = np.zeros((4, 4))
    for i, j, bit in product(range(2), repeat=3):
        x, y = i ^ bit, j ^ bit
        assert (x ^ bit, y ^ bit) == (i, j)
        out[2*x+y, 2*i+j] += p[bit]
    return dict(controlled_fidelity=[1]*4, visible_flag_erase=np.trace(out)/4,
                rotation_preserves_map=p[0] == p[1], old_dimension=4, fresh_dimension=4)


def weights(p, n, remove):
    w = []
    for bits in product((0, 1), repeat=n):
        if any(bits[i-1] for i in remove):
            continue
        w.append(prod(p[b] for i, b in enumerate(bits, 1) if i not in remove))
    assert sum(w) == 1
    return w


def changes(p):
    # In the unscrambled two-record frame compute the least squares
    # residual by averaging diagonal blocks of the newest record.
    z = np.diag([1, -1, 1, -1])
    tau = np.diag(np.kron(p, p))
    gates = [np.eye(4), np.eye(4)[[0, 2, 1, 3]]]
    gates[0][1:3, 1:3] = np.array([[1, 1], [1, -1]])/np.sqrt(2)
    results = []
    for op in gates:
        assert np.allclose(op @ tau @ op.T, tau)
        alt = op @ z @ op.T
        mean = (alt[:2, :2]+alt[2:, 2:])/2
        residual = alt-np.kron(np.eye(2), mean)
        sq = 2*(residual**2).sum()
        a, b, c, d = op[:, 1]
        results.append(dict(branch_schmidt_rank=1+int(abs(a*d-b*c) > 1.e-8),
                            squared_distance=round(sq, 8)))
    return results


def check_growth(p):
    interventions = []
    for group in [[1], [2], [3], [4], [1, 2, 3, 4]]:
        w = weights(p, 4, group)
        interventions.append(dict(removed=group, fidelity=1, rank=len(w), fresh_bits=entropy(w)))
    return dict(algebra_dimensions=[4**n for n in range(1, 6)],
                new_commutant_dimensions=[4]*4,
                entropy=[entropy(weights(p, n, [])) for n in range(1, 5)],
                interventions=interventions, alternative_maps=changes(p))


def main():
    controls()
    ps = [[.5, .5], [.25, .75]]
    assert data['knockout'] == [flag(p) for p in ps]
    assert data['growing'] == [check_growth(p) for p in ps]
    print('Independent control, matrix-unit, word-weight and temporal-factor checks passed.')


if __name__ == '__main__':
    main()
