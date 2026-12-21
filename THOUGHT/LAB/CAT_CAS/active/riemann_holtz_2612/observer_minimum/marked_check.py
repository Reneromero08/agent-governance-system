"""Physical route replay in a port simulator and independent checks.

FRAME: calibration
CARRIER: software_orbit
REPRO: OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 -B marked_check.py
"""
from itertools import product
from math import ceil, log, log1p
import json
import numpy as np
from echo_check import rooted_pair, adjacency
from marked import BASE, TIMES, close, decode, graphs, pass_count, tree


class Station:
    """Observer can travel, recognize home and use one portable marker."""
    def __init__(self, edges, source):
        self.edges = edges
        self.origin = self.here = source
        self.marker = None
        self.ticks = self.hops = 0

    def travel(self, route):
        for port in route:
            self.ticks += 1
            if port >= 0:
                self.here = self.edges[port, self.here]
                self.hops += 1

    def home(self):
        return self.here == self.origin

    def toggle(self):
        if self.marker is None:
            self.marker = self.here
        else:
            assert self.here == self.marker
            self.marker = None

    def sense(self):
        return self.marker == self.here


def listen(s, place, queries, disabled=False):
    assert s.home()
    s.travel(place)
    local = s.home()
    if not local:
        s.toggle()
    s.travel(place[::-1])
    assert s.home()
    bits = []
    for path in queries:
        s.travel(path)
        bits.append(int(s.home() if local else s.sense() and not disabled))
        s.travel(path[::-1])
        assert s.home()
    s.travel(place)
    if not local:
        s.toggle()
    s.travel(place[::-1])
    assert s.home() and s.marker is None
    return (int(local), *bits)


def tiny():
    words = [(a, b) for a, b in product(range(3), repeat=2) if a != b]
    for switch in [False, True]:
        e = rooted_pair(switch)
        s = Station(e, 0)
        # Blind scan. The independent counter uses the adjacency matrix.
        weight = [sum(listen(s, w, words)[1:]) for w in words]
        assert s.ticks == s.hops == 192
        assert sorted(weight) == ([2]*6 if switch else [1]*3+[3]*3)
        assert sum(weight) == 12 and sum(i*i for i in weight) == (24 if switch else 30)
        assert all(listen(s, w, words, True) == (0,)*7 for w in words)
        hits = [listen(s, w, (v, u)) for w, v, u in product(words, repeat=3)]
        assert sum(a*b for _, a, b in hits) == sum(i*i for i in weight)
        # Also let the probe walk freely. Block the marked site at tick 2.
        a = adjacency(e)
        lazy = 3*np.eye(12, dtype=int)+a
        f = lazy @ lazy
        changes = []
        for w in words:
            s.travel(w)
            s.toggle()
            s.travel(w[::-1])
            filt = np.eye(12, dtype=int)
            filt[s.marker, s.marker] = 0
            changes.append(int((f @ f-f @ filt @ f)[0, 0]))
            s.travel(w)
            s.toggle()
            s.travel(w[::-1])
        assert changes == [i*i for i in weight]
        print('six scans', weight, 'free echo losses /1296', changes)


def individual(b):
    # Explicit tree for a short independent site-by-site computation.
    layers = [[0]]
    parent = []
    for depth in range(8):
        multiplicity = b if depth in [0, 1, 3, 7] else 1
        start = len(parent)+1
        for i in layers[-1]:
            parent.extend([i]*multiplicity)
        layers.append(list(range(start, len(parent)+1)))
    y = np.zeros(len(parent)+1)
    y[0] = 1.
    for t in range(8):
        x = y*.5
        for depth, layer in enumerate(layers[1:], 1):
            if depth > t+1:
                break
            for j in layer:
                i = parent[j-1]
                x[i] += y[j]*depth/(4*(depth+1))
                x[j] += (y[i]*(depth+1)/(4*depth)
                         * len(layers[depth-1])/len(layer))
        y = x
    # Compare with independent closed form from reflected lazy walks.
    from math import comb
    q = np.array([(r+1)*(comb(16, 8+r)-comb(16, 10+r))/4**8 for r in range(9)])
    for r, layer in enumerate(layers):
        close(y[layer], q[r]/len(layer))
    for j in [2, 3]:
        close(np.sum(y**j), sum(q[r]**j/len(l)**(j-1) for r, l in enumerate(layers)))
    # Check all measured times from the same closed form, independently
    # of the radial iteration and without constructing the long tree.
    from scipy.special import gammaln
    for t, row in zip(TIMES+[1024, 2048, 4096], tree(b)):
        r = np.arange(t+1, dtype=float)
        central = np.exp(gammaln(2*t+1)-gammaln(t+r+1)-gammaln(t-r+1)-t*np.log(4))
        mass = central*(r+1)**2*(4*t+2)/((t+r+1)*(t+r+2))
        size = b**np.ceil(np.log2(r+1))
        close(mass.sum(), 1.)
        for j in [2, 3]:
            close(row['q'+str(j)], np.sum(mass**j/size**(j-1)))
        close(row['direct'], (comb(4*t, 2*t)-comb(4*t, 2*t+2))/4**(2*t))


def replay(case, edges, source, rng):
    # A second route machine sees only a permutation of the first.
    n = edges.shape[1]
    perm = rng.permutation(n)
    moved = np.empty_like(edges)
    moved[:, perm] = perm[edges]
    s, other = Station(edges, source), Station(moved, perm[source])
    disabled = Station(edges, source)
    for t in TIMES:
        for trial in range(64):
            ports = rng.integers(0, len(edges), (3, t))
            ports[rng.integers(0, 2, (3, t)) == 0] = -1
            if trial == 0:
                ports[1:] = ports[0]
            if trial == 1:
                ports[0] = -1
            before = s.ticks
            h, a, b = listen(s, ports[0], ports[1:])
            assert s.ticks-before == 8*t
            assert (h, a, b) == listen(other, ports[0], ports[1:])
            assert listen(disabled, ports[0], ports[1:], True) == (h, h*a, h*b)
            if trial == 0:
                assert a == b == 1
            if trial == 1:
                assert h
    # Independently propagate by sums over port permutations. At each
    # scale pass the resulting amplitudes through a matched endpoint
    # filter, then contract with the return row by reversibility.
    x = np.zeros(n)
    x[source] = 1
    for t in range(1, 513):
        x = .5*(x+x[edges].mean(axis=0))
        if t in TIMES:
            row = case['rows'][TIMES.index(t)]
            close(x[source], row['home'])
            close(np.sum(x**3), row['q3'])
            close(np.sum(x**2), row['q2'])
            assert int(np.count_nonzero(x)) == row['reach']
    return s.ticks, s.hops


def main():
    assert __debug__
    tiny()
    for b in [1, 2, 4, 8]:
        individual(b)
    ledger = json.loads((BASE/'marked.json').read_text())['cases']
    assert len(ledger) == 19
    rng = np.random.default_rng(282114)
    costs = []
    for i, (name, edges, source, _) in enumerate(graphs()):
        assert name == ledger[i]['name']
        costs.append(replay(ledger[i], edges, source, rng))
    assert len(costs) == 15
    print('one route machine, ticks and hops', np.sum(costs, axis=0))
    for z in ledger:
        x = np.array(z['counts'])
        assert x.shape == (64, 5, 8) and np.all(x.sum(axis=2) == 10**6)
        one = x[:, :, [2, 3, 6, 7]].sum(2)
        two = x[:, :, [3, 7]].sum(2)
        assert np.all(two <= one)
        assert np.sum(np.all(two[:, 1:] > 0, axis=1)) == z['resolved']
        assert pass_count(decode(two), 3) == z['sampled_three']
        r = z['rows'][4]
        for item in z['rows']:
            k = item['trials95']
            assert k*log1p(-item['remote3']) <= log(.05) < (k-1)*log1p(-item['remote3'])
        print(z['name'], 'first-query passes', pass_count(decode(one, 2), z.get('target', 3)),
              'placements95', ceil(log(.05)/log1p(-r['remote2'])), r['trials95'])
    print('Marker, route, probability, control and budget checks passed')


if __name__ == '__main__':
    main()
