"""Cross-check the ledger by diagonalization and exact clock arithmetic.

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B emergence_check.py
"""
from emergence import BASE, cases, complete
from itertools import product
from math import factorial
import json
import numpy as np

assert __debug__


def near(x, y):
    np.testing.assert_allclose(x, y, atol=1.e-8, rtol=0)


def clock(row, u, events):
    d, q = events.shape
    starts = [0, 11] if q == 2 else [0, 61, 143]
    orbit = np.zeros((d, d), dtype=u.dtype)
    orbit[:, 0] = events[:, 0]
    for k in range(1, d):
        orbit[:, k] = u @ orbit[:, k-1]
    near(u @ orbit[:, -1], events[:, 0])
    near(abs(orbit.conj().T @ events), np.eye(d)[:, starts])
    near(orbit.conj().T @ orbit, np.eye(d))
    # Count exact slot collisions without testing floating-point thresholds.
    required = dict.fromkeys(starts, 0)
    for t in range(1, d+1):
        if any(required.get((s+t) % d, j) != j for j, s in enumerate(starts)):
            break
        required.update({(s+t) % d: j for j, s in enumerate(starts)})
        if t == 3:
            fitted = required.copy()
    assert t-1 == row['lifetime'] and row['failure_overlap'] == 1
    assert [list(fitted.values()).count(j) for j in range(q)] == row['forced_ranks']
    assert row['free'] == d-len(fitted) and all(s+4 not in fitted for s in starts)
    near(row['phase']['fourth'], np.tile(np.eye(q)[0], (q, 1)))
    for t, result in zip([None, 0, 2], row['phase']['return_tests'], strict=True):
        signs = [1 if t is None or fitted[s+t] != 1 else -1 for s in starts[:2]]
        near(result, [(sum(signs)/2)**2, .5])

    info = row['joint']
    assert starts == info['times']
    m = d//q**2
    k = info['capacity']
    assert q**k*(q+3) <= d < q**(k+1)*(q+3)
    # Take the same candidate coordinate table, invert it to a tensor
    # of integer orbit addresses and reason solely by address exchanges.
    table, slot, _ = complete(starts, q, d)
    assert slot == info['pulse_slot'] == 4
    cube = np.full((q, q, m), -1)
    cube[tuple(table.T)] = np.arange(d)
    assert np.all(cube >= 0)
    free = [(b,z) for b,z in product(range(q), range(m))
            if not any(i in fitted for i in cube[:,b,z])]
    n = len(free)
    assert n == info['free_columns'] and factorial(n) == int(info['completion_count'])
    old = tuple(table[slot+1, 1:])
    flip = [1, 0] + list(range(2, q))
    pulse = cube[flip].ravel()[np.argsort(cube.ravel())]
    assert pulse[2] == 4
    totals = np.zeros(q, int)
    for new in free:
        alt = cube.copy()
        alt[:, old[0], old[1]], alt[:, new[0], new[1]] = (
            cube[:, new[0], new[1]], cube[:, old[0], old[1]])
        # Every A matrix unit maps the same ordered pairs of addresses.
        for a in range(q):
            assert sorted(zip(alt[0].flat, alt[a].flat)) == sorted(zip(cube[0].flat, cube[a].flat))
        assert np.array_equal(alt[flip], pulse[alt])
        a,b,z = np.unravel_index(np.argsort(alt.ravel()), alt.shape)
        for i, label in fitted.items():
            assert a[i] == b[i] == label
        assert b[2] == b[4] == b[3] == 0 and a[4] == 1
        dest = b[5]
        totals[dest] += 1
        assert info['effects'][dest] == int(dest != b[3])
        # Equal amplitudes on distinct slots stay disjoint after either
        # permutation, so both the pure and dephased diagonal are counts/q.
        branch = np.array(starts)+2
        assert list(a[branch]) == list(b[branch]) == list(range(q))
        assert not any(z[branch])
        witness = info['knockout'][dest]
        assert witness['next_symbol'] == dest
        for op, probs in zip([branch, pulse[branch]], witness['pulse_off_on'], strict=True):
            assert len(set(op)) == q
            near(np.bincount(b[(op+1) % d], minlength=q)/q, probs)
    assert list(totals) == info['counts']
    assert sum(int(x)*factorial(n-1) for x in totals) == factorial(n)


def main():
    rows = json.loads((BASE/'emergence.json').read_text())
    assert len(rows) == 18
    for i, (row, (tag, seed, u, rho)) in enumerate(zip(rows, cases(), strict=True)):
        assert seed == 282251+i%2 and row['seed'] == seed
        if i % 2:
            assert dict(rows[i-1], seed=seed) == row
        d, q = row['D'], row['events']
        assert d == len(u) == q**5 and row['source'] == tag
        assert (row['field'] == 'real') == np.isrealobj(u)
        w, v = np.linalg.eigh(rho)
        near(w[::-1], np.r_[np.arange(q, 0, -1)*2/(q*(q+1)), np.zeros(d-q)])
        events = v[:, ::-1][:, :q]
        first = u @ events
        x, y = ((np.eye(d)-events@events.conj().T) @ first[:, :2]).T
        spectrum = np.linalg.eigvalsh(np.outer(y,y.conj())-np.outer(x,x.conj()))
        near(row['binary_opt'], (1+sum(spectrum[spectrum > 0]))/2)
        vectors = np.hstack([events, first, u@first, u@(u@first)])
        labels = np.r_[np.zeros(q), np.tile(np.arange(q), 3)]
        across = labels[:,None] != labels[None,:]
        gram = abs(vectors.conj().T@vectors)*across
        near(row['overlap'], gram.max())
        assert row['perfect_three'] == (tag == 'clock')
        if tag == 'clock':
            clock(row, u, events)
        else:
            assert row['lifetime'] == 0 and row['failure_overlap'] > .01
            near(row['failure_overlap'], gram[:2*q,:2*q].max())
    print('Verified 18 presentations, six clock returns and all free destination columns.')


if __name__ == '__main__':
    main()
