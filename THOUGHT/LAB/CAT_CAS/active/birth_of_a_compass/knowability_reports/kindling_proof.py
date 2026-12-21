"""Independent finite subspace closure, deadline interventions and obstructions.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_kindling.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, recursive control from conditional actions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible switchboards, no hardware claim
"""

import numpy as np


def remainder(rows, v):
    while v:
        b = v & -v
        if b not in rows:
            break
        v ^= rows[b]
    return v


def basis(vectors):
    rows = {}
    for v in vectors:
        z = remainder(rows, v)
        if z:
            rows[z & -z] = z
    return rows


def equal(a, b):
    rows = basis(a)
    return len(rows) == len(basis(b)) and all(not remainder(rows, v) for v in b)


def annihilator(space, goal):
    rows = basis(space)
    left = remainder(rows, goal)
    if not left:
        return None
    # Set a free variable and back-substitute the homogeneous equations.
    witness = left & -left
    for bit in sorted(rows, reverse=True):
        if (rows[bit] & witness).bit_count() % 2:
            witness |= bit
    assert all((witness & z).bit_count() % 2 == 0 for z in space)
    assert (witness & goal).bit_count() % 2
    return witness


class Proof:
    def __init__(self, table, dirs, image, guards):
        self.n = len(table)
        self.size = len(image)
        self.full = (1 << self.size)-1
        self.pulses = list(guards)
        self.high = []
        assert sorted(image) == list(range(self.size))
        for i, v in enumerate(dirs):
            assert all(image[x ^ (1 << i)] == image[x] ^ v for x in range(self.size))
            expected = [y ^ (v if guards[i] >> x & 1 else 0) for x, y in enumerate(image)]
            assert [table[i][y] for y in image] == expected
            self.high.append(sum(1 << x for x in range(self.size) if x >> i & 1))
        self.states, self.physical = np.arange(self.size), np.array(table)
        self.image = np.array(image)

    def verify(self, p, word, v):
        out = self.states
        for q in word:
            out = self.physical[q, out]
        assert (out == self.states ^ v).all()

    def difference(self, g, i):
        hi = self.high[i]
        k = 1 << i
        swapped = ((g & hi) >> k) | ((g & ~hi) << k)
        return g ^ swapped

    def ker(self, vectors, i):
        # Pivot in the derivative while retaining the original function
        # above it. Dependencies directly give the compatible functions.
        paired = basis((h << self.size) | self.difference(h, i) for h in vectors)
        return [v >> self.size for bit, v in paired.items() if bit > self.full]

    def advance(self, before, mode='recursive', operator_override=None):
        out = []
        for i, old in enumerate(before):
            rows = basis(old)
            for j, vs in enumerate(before):
                if i == j or len(rows) == self.size//2:
                    continue
                if mode != 'recursive':
                    vs = (self.pulses[j],) + ((self.full,) if mode == 'feedback' and
                        not remainder(basis(vs), self.full) else ())
                if operator_override is not None and operator_override[0] == j:
                    vs = operator_override[1]
                actions = self.ker(vs, i)
                if not actions:
                    continue
                changes = basis(self.difference(g, j) for g in old)
                for h in actions:
                    for d in changes.values():
                        z = remainder(rows, h & d)
                        if z:
                            rows[z & -z] = z
                    if len(rows) == self.size//2:
                        break
            out.append(tuple(rows.values()))
        return out

    def verify_closure(self, model):
        # Audit intermediate programs too, including useful conditional
        # effects which never produce a complete controller.
        for p, learned in enumerate(model.spaces):
            for g, w in zip(learned.masks, learned.words, strict=True):
                if w is not None:
                    out = self.image
                    for q in w:
                        out = self.physical[q, out]
                    fired = np.array([g >> x & 1 for x in range(self.size)])
                    assert (out == self.image[self.states ^ (fired << p)]).all()
        space = [(p,) for p in self.pulses]
        birth = {}
        for t, layer in enumerate(model.snapshots):
            assert all(equal(a,b) for a,b in zip(space, layer, strict=True))
            for i, v in enumerate(space):
                if not remainder(basis(v), self.full):
                    birth.setdefault(i, t)
            if t+1 < len(model.snapshots) or len(birth) < self.n:
                space = self.advance(space, model.mode)
        assert birth == model.birth
        if len(birth) < self.n:
            assert all(equal(a,b) for a,b in zip(space, layer, strict=True))
        return [annihilator(vs, self.full) for vs in layer]

    def deadlines(self, model, delivered):
        if not delivered:
            return None
        p = min(delivered, key=lambda i: (-model.birth[i], i))
        depth, history = model.birth[p], model.snapshots
        best = strongest = [(depth, p)]
        paths = {p: best}
        operators = {p: strongest}
        critical, tested = [], 0
        for t in range(depth-1, 0, -1):
            new, op_new = {}, {}
            for j in range(self.n):
                prior = history[t-1][j]
                if len(prior) == len(history[t][j]):
                    continue
                tested += 1
                edited = list(history[t])
                edited[j] = prior
                after = self.advance(edited)
                affected = [k for k, v in enumerate(after) if len(v) < len(history[t+1][k])]
                if not affected:
                    continue
                last = after
                for _ in range(t+2, depth+1):
                    last = self.advance(last)
                if not remainder(basis(last[p]), self.full):
                    continue
                critical.append((t, j, affected))
                options = [paths[k] for k in affected if k in paths]
                if options:
                    new[j] = [(t, j)]+max(options, key=len)
                # Stronger intervention. Retain the target's own new
                # predicates and remove only the new operator at t.
                if any(k in operators and k != j for k in affected):
                    step = self.advance(history[t], operator_override=(j, prior))
                    alts = [operators[k] for k in operators if k != j and
                            len(step[k]) < len(history[t+1][k])]
                    if not alts:
                        continue
                    for _ in range(t+2, depth+1):
                        step = self.advance(step)
                    if remainder(basis(step[p]), self.full):
                        op_new[j] = [(t,j)]+max(alts, key=len)
            # Only adjacent waves may link. Retain completed tails for
            # reporting even if the next intervention shows a gap.
            best = max([best]+list(new.values()), key=len)
            strongest = max([strongest]+list(op_new.values()), key=len)
            paths, operators = new, op_new
        return dict(target=p, depth=depth, tested=tested, critical=critical,
                    chain=best, operator=strongest)
