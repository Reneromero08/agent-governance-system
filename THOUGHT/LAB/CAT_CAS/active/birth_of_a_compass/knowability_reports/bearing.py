"""Plan from conditional disagreement on a public program library.

FRAME: readout
OFF-FRAME: offline byte program synthesis and verified transfer
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_bearing.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, test informational necessity between discoveries in anonymous image processing
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software reference only, no hardware claim
"""

from itertools import combinations, permutations, product
import numpy as np

from byte_induction import run
from recourse import holds


def shapes(m):
    for g in combinations(combinations(range(5), 2), m):
        reached = {0}
        for _ in range(4):
            for i, j in g:
                if i in reached or j in reached:
                    reached.update((i, j))
        if len(reached) == 5 and g == min(
            tuple(sorted(tuple(sorted((p[i], p[j]))) for i, j in g))
            for p in permutations(range(5))
        ):
            yield g


def simulate(programs):
    x = np.indices((256, 256), dtype=np.int16).reshape(2, -1)
    table = np.stack([run(p, x) for p in programs])
    assert len({row.tobytes() for row in table}) == len(programs)
    vectors = {}
    codes = np.empty((len(table), len(table)), dtype=int)
    for i, a in enumerate(table):
        for j, b in enumerate(table):
            v = np.abs(a-b).astype('u1').tobytes()
            codes[i, j] = vectors.setdefault(v, len(vectors))
    return table, codes


def receive(reference, reply, codes):
    """No access to histories, world IDs, graph, or station names."""
    return sum(1 << i for i, v in enumerate(codes[reference]) if v == reply)


class Panel:
    def __init__(self, g, codes):
        self.g, self.codes = g, codes
        d = len(codes)
        w = self.worlds = np.array(list(product(range(d), repeat=5)))
        self.read = np.stack([codes[w[:, i], w[:, j]] for i, j in g])
        self.full = (1 << len(g))-1
        self.ids, self.first, self.mass, self.disagreement = [], [], [], []
        known = []
        for s in range(self.full+1):
            key = sum((self.read[e]*(d*d)**e for e in range(len(g)) if s >> e & 1),
                      start=np.zeros(len(w), dtype=int))
            _, first, ids, mass = np.unique(key, return_index=True, return_inverse=True,
                                             return_counts=True)
            ids = ids.ravel()
            self.first.append(first)
            self.ids.append(ids)
            self.mass.append(mass[ids])
            residual = np.zeros(len(first), dtype=int)
            cert = []
            for col in w.T:
                counts = np.bincount(ids*d+col, minlength=len(first)*d).reshape(-1, d)
                residual += mass**2-(counts**2).sum(axis=1)
                cert.append(np.where(counts.max(axis=1) == mass, counts.argmax(axis=1), -1))
            known.append(np.stack(cert, axis=1)[ids])
            self.disagreement.append(residual[ids])
        self.cert = np.array(known)
        self.credit = (self.cert >= 0).sum(axis=2)

    def plan(self, rule):
        # Compile one decision per reply block. The world axis batches all
        # possible histories. Only aggregate statistics determine a choice.
        m, n = len(self.g), len(self.worlds)
        policies = {k: np.full((self.full+1, n), -1, dtype=int)
                    for k in ('live', 'collision', 'entropy', 'immediate', 'optimal')}
        future = np.zeros_like(self.credit)
        branches = 0
        for s in reversed(range(self.full)):
            group, rep = self.ids[s], self.first[s]
            def total(values):
                return np.bincount(group, weights=values)
            es = np.array([e for e in range(m) if not s >> e & 1])
            children = s | (1 << es)
            branches += len(es)*len(rep)
            scores = []
            for c in children:
                b = np.bincount(group[self.first[c]], minlength=len(rep))
                # Existing evidence is constant within each history.
                good = np.array([holds(rule, (1, int(size), 1, int(k), int(k)))
                                 for size, k in zip(self.mass[s][rep], b)])
                assert np.array_equal(good, b > 1)
                scores.append([good, total(self.disagreement[c]), total(self.mass[c]),
                               total(np.log(self.mass[c])).round(8), -total(self.credit[c]),
                               -total(self.credit[c]+future[c])])
            ok, diff, coll, ent, imm, opt = np.array(scores).transpose(1, 0, 2)
            for name, key in zip(policies, (diff, coll, ent, imm, opt)):
                # Optimal may pay for a constant. Padding has identical value.
                rank = key if name == 'optimal' else np.where(ok, key, np.inf)
                pick = np.lexsort((coll, rank), axis=0)[0]
                action = es[pick]
                if name != 'optimal':
                    action[~ok.any(axis=0)] = -1
                policies[name][s] = action[group]
            c = s | (1 << policies['optimal'][s])
            idx = np.arange(n)
            future[s] = self.credit[c, idx]+future[c, idx]
        sums = self.credit.sum(axis=1)
        def fixed_value(order):
            s = 0
            value = 0
            for e in order:
                s |= 1 << e
                value += int(sums[s])
            return value
        fixed = max(permutations(range(m)), key=fixed_value)
        policies['fixed'] = fixed
        return policies, int(future[0].sum()), branches

    def trajectory(self, policy, export=False):
        m, n = len(self.g), len(self.worlds)
        seq = np.full((n, m), 255, dtype='u1')
        packets = []
        s = np.zeros(n, dtype=int)
        idx = np.arange(n)
        for t in range(m):
            ask = np.full(n, policy[t]) if isinstance(policy, tuple) else policy[s, idx]
            buying = np.flatnonzero(ask >= 0)
            seq[buying, t] = ask[buying]
            if export:
                for w in buying:
                    e, prior = ask[w], s[w]
                    i, j = self.g[e]
                    for a, b in ((i, j), (j, i)):
                        ref = self.cert[prior, w, a]
                        if ref >= 0 and all(b not in edge for k, edge in enumerate(self.g)
                                            if prior >> k & 1):
                            reply = self.read[e, w]
                            answer = receive(ref, reply, self.codes)
                            packets.append((w, t, a, b, ref, reply, answer))
            s[buying] |= 1 << ask[buying]
        assert np.array_equal(self.cert[s, idx], self.cert[self.full])
        return seq, np.asarray(packets, dtype='<u2').reshape(-1, 7)
