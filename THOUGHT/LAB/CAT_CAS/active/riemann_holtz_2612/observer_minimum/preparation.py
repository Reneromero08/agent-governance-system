"""Charge finite preparation and coordination against the harmonic response.

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B preparation.py --verify
"""
import argparse
import json
from math import ceil, comb, log, log2, pi, sqrt
from pathlib import Path

import numpy as np
from scipy.sparse.linalg import expm_multiply

from hierarchy import PAULI, basis, check, exchange, full, marginal, vector_matrix

TIMES = np.array([0., 1.4, pi/2, 1.7, pi, 2*pi])
SHOTS = ceil(2*log(40)/.05**2)
CNOT = np.eye(4)[[0, 1, 3, 2]]
SWAP = np.eye(4)[[0, 2, 1, 3]]
S = np.array([0, 1, -1, 0])/sqrt(2)
T = np.abs(S)
A, B = np.eye(4)[[0, 3]]
LEFT = np.stack((S, T, A, B), axis=1)
RIGHT = np.stack((S, T, B, A), axis=1)
U = np.kron(S, S)
V = (np.kron(A, B)+np.kron(B, A)-np.kron(T, T))/sqrt(3)


def gate(vec, sites, unitary):
    n = vec.size.bit_length()-1
    axes = list(sites)+[i for i in range(n) if i not in sites]
    a = vec.reshape((2,)*n).transpose(axes).reshape(1 << len(sites), -1)
    return (unitary @ a).reshape((2,)*n).transpose(np.argsort(axes)).ravel()


class Circuit:
    def __init__(self, n):
        self.state = np.zeros(1 << n, complex)
        self.state[0] = 1
        self.inputs = [{i} for i in range(n)]
        self.depth = 0
        self.count = [0, 0]

    def layer(self, operations):
        touched = set()
        for sites, matrix in operations:
            assert len(sites) in [1, 2] and touched.isdisjoint(sites)
            touched.update(sites)
            check(matrix.conj().T @ matrix, np.eye(len(matrix)))
            self.state = gate(self.state, sites, matrix)
            cone = set.union(*(self.inputs[i] for i in sites))
            for i in sites:
                self.inputs[i] = cone
            self.count[len(sites)-1] += 1
        self.depth += 1

    def summary(self):
        n = len(self.inputs)
        spread = max(sum(i in s for s in self.inputs) for i in range(n))
        assert spread <= min(n, 2**self.depth, self.count[1]+1)
        return dict(one=self.count[0], two=self.count[1], depth=self.depth, spread=spread)


def encode(g, sign):
    c = Circuit(4*g)
    c.layer([((0,), np.array([[1, -sign], [sign, 1]])/sqrt(2))])
    active = 1
    while active < g:
        c.layer([((4*j, 4*(active+j)), CNOT) for j in range(min(active, g-active))])
        active *= 2
    target = np.array([0, -1, 1, 1])/sqrt(3)
    v = np.eye(4)[2]-target
    reflect = np.eye(4)-2*np.outer(v, v)/(v @ v)
    c.layer([((j, j+1), reflect) for j in range(0, 4*g, 4)])
    c.layer([((j, j+2), CNOT) for j in range(4*g) if j%4 < 2])
    c.layer([((j, j+1), LEFT if j%4 == 0 else RIGHT) for j in range(0, 4*g, 2)])
    assert c.summary() == dict(one=1, two=6*g-1, depth=4+ceil(log2(g)), spread=4*g)
    return c


def transfer(g):
    n = 4*g
    rng = np.random.default_rng(190700+g)
    c = Circuit(n)
    def pairs():
        return rng.permutation(n).reshape(-1, 2)
    c.layer([(tuple(pair), LEFT) for pair in pairs()])
    for _ in range(2):
        gates = []
        for pair in pairs():
            theta = rng.uniform(0, pi)
            gates.append((tuple(pair), np.cos(theta)*np.eye(4)-1j*np.sin(theta)*SWAP))
        c.layer(gates)
    return c


def inputs(g):
    n = 4*g
    plus, minus, fresh = encode(g, 1), encode(g, -1), transfer(g)
    u = v = np.ones(1)
    for _ in range(g):
        u, v = np.kron(u, U), np.kron(v, V)
    check(plus.state, (u+v)/sqrt(2))
    check(minus.state, (u-v)/sqrt(2))
    check(U @ V, 0)
    for site in range(4):
        mat = marginal(np.stack([U+V, U-V, U+1j*V, U-1j*V]), 4, [site])
        check(mat[0], mat[1])
        check(mat[2], mat[3])
    # Reindex the active first and third spin of each quartet as low bits.
    rows = np.stack([plus.state, minus.state, u, v, fresh.state])
    f = rows.reshape((5,)+(2,)*n).transpose([0]+list(range(n, 0, -2))+
                                              list(range(n-1, 0, -2))).reshape(5, -1)
    w, _ = basis(n, n//2)
    check(full(n, f[:, w]), f)
    probe = np.prod(1-2*((w[:, None] >> np.arange(2*g)) & 1), axis=1)
    delta = (abs(f[0, w])**2-abs(f[1, w])**2) @ probe
    check(abs(delta), 2*3**(-g/2))
    return f[:, w], plus.summary(), fresh.summary()


def direct(h, states, zi, zj):
    check(h @ states.T, 0)
    x = np.hstack([states.T*(1+b*1j*zi[:, None])/sqrt(2) for b in (1, -1)])
    result = []
    last = 0
    for t in TIMES:
        if t:
            x = expm_multiply((-1j*(t-last))*h, x)
        prob = abs(x)**2
        check(prob.sum(axis=0), 1)
        a, b = np.split(zj @ prob, 2)
        result.append((a-b)/2)
        last = t
    return np.array(result)


def reduced(k, m, f, n):
    rho = marginal(f, n, [m+1, m]+list(reversed(range(k))))
    e, v = np.linalg.eigh(vector_matrix(k))
    d = 1 << k
    result = []
    for t in TIMES:
        b = ((v*np.exp(-1j*t*e)) @ v.conj().T).reshape(3, d, 3, d)
        op = sum(np.kron(np.kron(PAULI[2], axis), b[2, :, j, :])
                 for j, axis in enumerate(PAULI))
        result.append(-np.einsum('ij,sji->s', op, rho).imag)
    return np.array(result)


def charge(n, m, schedule, t):
    links = comb(n, 2)
    strengths = [1/(j+1) if j < m else 0 for j in range(n)]
    action = .75*t*(links+(n-1)*sum(strengths))
    check(action, .75*t*sum(1+strengths[i]+strengths[j]
                            for i in range(n) for j in range(i)))
    # Lie product error in response <= action^2 / steps.
    steps = ceil(action**2/.025)
    rotations = links*steps
    gates = schedule['one']+schedule['two']+1+rotations
    bits = ceil(log2(2*gates/.025))
    assert 2*gates*2**(-bits) <= .025
    assert not steps or action**2/steps <= .025+1e-12
    return dict(links=links, action=round(action, 8), sweeps=steps,
                digital_gates_per_shot=gates, precision_bits=bits,
                layers_per_shot=schedule['depth']+1+(n-1)*steps,
                total_digital_gates=gates*SHOTS, total_resets=n*SHOTS)


def panel(g):
    n, m = 4*g, 2*g-2
    states, main, fresh = inputs(g)
    f = full(n, states)
    _, z = basis(n, n//2)
    check(exchange(n, 0) @ states.T, 0)
    truth = direct(exchange(n, m), states, z[:, m], z[:, m+1])
    check(truth[:, :2].mean(axis=1), truth[:, 2:4].mean(axis=1))
    caps = np.array([main['spread']]*4+[fresh['spread']])
    tests = []
    for k in range(m+1):
        pred = reduced(k, m, f, n)
        if k == m:
            check(pred, truth)
        else:
            check(pred[:, 0], pred[:, 1])
        if k == m-1:
            control = direct(exchange(n, k), states[:2], z[:, m], z[:, m+1])
            check(control, pred[:, :2])
        weights = 1/np.arange(k+1, m+1)
        variance = 3*(abs(states)**2 @ ((z[:, k:m] @ weights)/2)**2)
        assert np.all(variance <= .75*caps*(weights @ weights)+1e-9)
        errors = abs(truth-pred)
        assert np.all(errors <= TIMES[:, None]*np.sqrt(2*variance)+1e-9)
        tests.append(dict(kept=k, max_error=round(float(errors.max()), 10),
                          field_variance=np.round(variance, 10).tolist()))
    gap = abs(truth[:, 0]-truth[:, 1])
    print('blocks', g, 'gaps', gap, flush=True)
    truth[abs(truth) < 5e-11] = 0
    return dict(blocks=g, prep=main, transfer=fresh, equal_through=2*g-1,
                plus_minus_u_v_fresh=np.round(truth, 10).tolist(), truncations=tests,
                costs=[charge(n, m, main, t) for t in TIMES],
                transfer_costs=[charge(n, m, fresh, t) for t in TIMES])


def main():
    assert __debug__
    parser = argparse.ArgumentParser()
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    data = dict(times=TIMES.tolist(), shots=SHOTS, rows=[panel(g) for g in range(1, 5)])
    path = Path(__file__).with_suffix('.json')
    result = json.dumps(data, indent=2)+'\n'
    if args.verify:
        assert result == path.read_text()
        print('Preparation ledger reproduced')
    else:
        path.write_text(result)


if __name__ == '__main__':
    main()
