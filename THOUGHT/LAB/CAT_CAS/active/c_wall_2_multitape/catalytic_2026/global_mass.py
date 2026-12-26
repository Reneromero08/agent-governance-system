"""Proposal weights, deterministic bucket recovery and exact controls.

FRAME: bridge
CARRIER: catalytic_tape
MOONSHOT_BRANCH: global_mass
CORE_TARGET: balanced_s5_pingpong tall_skinny_treeeval coupled_2tape_nonoblivious
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite audit of a conditional algorithm and a generator failure
Research-Gate: diagnostic exact hit weights, no speed or workspace claim
CONSTRUCTION INPUTS: public inputs, local gates, cut wires and position tags
VERIFICATION INPUTS: direct runs, immutable core answers, all small masks
REPRO: python3 -B -W error global_mass.py --check
"""
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations, product
from pathlib import Path
from random import Random
import json
import sys

HERE = Path(__file__).resolve().parent
CORE = HERE.parent / "moonshot_core"
sys.path.insert(0, str(CORE))
import core_wall2_harness as core

G = core.S5
P = 2147483647


def need(ok):
    if not ok:
        raise AssertionError("mass audit")


def change(x):
    return x**3 % 5


def gate(a, b):
    x, y = change(a), change(b)
    return change(x+y), change(x+2*y)


def grid(data, deleted=None):
    w = len(data)//2
    row = list(data)
    deleted = {} if deleted is None else deleted
    for i in range(w):
        for j in range(w):
            a = deleted.get((0, i, j), row[i])
            b = deleted.get((1, j, i), row[w+j])
            row[i], row[w+j] = gate(a, b)
    return tuple(row)


def linear(data):
    w = len(data)//2
    v = list(map(change, data))
    for i in range(w):
        for j in range(w):
            x, y = v[i], v[w+j]
            v[i], v[w+j] = (x+y) % 5, (x+2*y) % 5
    return tuple(map(change, v))


def cases(w):
    if w == 2:
        return product(range(5), repeat=4)
    return [(0,)*6, (0, 1, 2, 3, 4, 0), (4,)*6]


def erase(w, cap):
    wires = list(product(range(2), range(w), range(1, w)))
    trials = patterns = tight = 0
    for data in cases(w):
        goal = linear(data)
        need(grid(data) == goal)
        for n in range(cap+1):
            for mask in combinations(wires, n):
                groups = [len({i for a, i, _ in mask if a == axis}) for axis in range(2)]
                limit = 5**(n-max(groups))
                dist = Counter(grid(data, dict(zip(mask, repl)))
                               for repl in product(range(5), repeat=n))
                need(0 < dist[goal] <= max(dist.values()) <= limit)
                trials += dist.total()
                patterns += 1
                tight += max(dist.values()) == limit
    return dict(assignments=trials, masks_with_inputs=patterns, tight=tight)


def packed(row):
    return tuple((x >> j) & 1 for x in row for j in range(3))


def up(n):
    shift = max(0, n.bit_length()-3)
    return ((n+(1 << shift)-1) >> shift) << shift


def candidates(pop, bases):
    # Finite subset of descriptors. A bucket is decoded without its target.
    found = set()
    for a in bases:
        groups = defaultdict(Counter)
        for row, weight in pop.items():
            key = sum(b*pow(a, j, P) for j, b in enumerate(packed(row))) % P
            groups[key][row] += weight
        for group in groups.values():
            digits = []
            for j in range(3*len(next(iter(pop)))):
                ones = sum(weight*packed(row)[j] for row, weight in group.items())
                digits.append(int(up(ones) > up(group.total()-ones)))
            decoded = tuple(sum(b << i for i, b in enumerate(digits[j:j+3]))
                            for j in range(0, len(digits), 3))
            if max(decoded) < 5:
                found.add(decoded)
    return found


def chain(w):
    # Independently relax the prefix for each of two boundaries.
    total = collisions = tested = missing = 0
    for data in cases(w):
        law = Counter([tuple(data)])
        layers = []
        for depth in (1, 2):
            out = Counter()
            for row, mass in law.items():
                for guess in range(5):
                    out[grid(row, {(0, depth-1, 1): guess})] += mass
            law = out
            cand = candidates(law, (1, 2))
            collisions += len(law) - len(candidates(law, (1,)))
            need(set(law) <= cand)
            layers.append(cand)
        # Global path check. The implementation materializes the lists for audit.
        first = [x for x in layers[0] if grid(data) == x]
        second = [y for y in layers[1] if any(grid(x) == y for x in first)]
        need(len(first) == len(second) == 1)
        tested += sum(len(layer) for layer in layers)
        goal = linear(linear(linear(data)))
        need(grid(second[0]) == goal)
        need(not any(grid(x) == y for y in layers[1]-set(second) for x in first))
        total += 1
        missing += 1
    return dict(chains=total, candidates=tested, lost_to_single_base=collisions,
                missing_rejected=missing)


def mask_test():
    # Both shares move. The old pad is the new second share.
    trials = changed = bad = 0
    for data in product(range(2), repeat=4):
        target = core.oracle_balanced_s5_pingpong(data, 4)
        for seed in product(range(2), repeat=4):
            pad = list(seed)
            share = [x ^ y for x, y in zip(data, seed)]
            q = G.id_elem
            route = [(t % 2, j if t % 2 == 0 else 3-j)
                     for t in range(4) for j in range(4)]
            for rev, j in route:
                step = G.step_rl if rev else G.step_lr
                q, val = step(q, pad[j] ^ share[j])
                pad[j], share[j] = pad[j] ^ val, pad[j]
            answer = tuple(x ^ y for x, y in zip(pad, share))
            need((q, answer) == target)
            changed += tuple(pad) != seed
            bad += tuple(pad) != seed or q != G.id_elem
            for rev, j in reversed(route):
                val = pad[j] ^ share[j]
                old = val ^ (G.nlR if rev else G.nlL)[q]
                factor = ((G.gR0, G.gR1) if rev else (G.gL0, G.gL1))[old]
                q = next(p for p in range(120) if G.mul[p][factor] == q)
                pad[j], share[j] = share[j], old ^ share[j]
            need(tuple(pad) == seed and q == G.id_elem)
            need(tuple(x ^ y for x, y in zip(share, pad)) == data)
            trials += 1
    need(changed and bad)
    return dict(trials=trials, dirty_failures_if_stopped=changed, incomplete_returns=bad)


def coupled_step(state, t):
    q, tapes, heads, dirs, count = state
    w = len(tapes[0])
    x, y = [bits[i] for bits, i in zip(tapes, heads)]
    q, a = G.step_lr(q, x ^ y)
    q, b = G.step_rl(q, y ^ a)
    rows, loc, velocity = [], [], []
    for j, bit in enumerate((a, b)):
        h, d = heads[j], dirs[j]
        if t % (w//2) == j and (q >> (2*j)) & 7 == 3+2*j:
            d, count = -d, count+1
        nxt = h+d if bit == ((q >> j) & 1) else h
        if not 0 <= nxt < w:
            d, count = -d, count+1
            nxt = h+d
        velocity.append(d)
        loc.append(nxt)
        rows.append(tapes[j][:h]+(bit,)+tapes[j][h+1:])
    return q, tuple(rows), tuple(loc), tuple(velocity), count


def preimages(end, t):
    # Invert the writes algebraically. Only the prior head locations,
    # directions and admissible counter need enumeration.
    q, tapes, heads, dirs, count = end
    w = len(tapes[0])
    hits = 0
    for loc in product(*(range(max(0, h-1), min(w, h+2)) for h in heads)):
        a, b = [bits[i] for bits, i in zip(tapes, loc)]
        second = b ^ G.nlR[q]
        y = second ^ a
        r = next(i for i in range(120) if G.step_rl(i, second)[0] == q)
        first = a ^ G.nlL[r]
        x = first ^ y
        p = next(i for i in range(120) if G.step_lr(i, first)[0] == r)
        prev = tuple(bits[:i]+(v,)+bits[i+1:]
                     for bits, i, v in zip(tapes, loc, (x, y)))
        for vel in product((-1, 1), repeat=2):
            trial = coupled_step((p, prev, loc, vel, 0), t)
            hits += trial[:4] == end[:4] and 0 <= count-trial[4] <= 4*t
    return hits


def panel():
    balanced, trees, coupled = [], [], []
    rng = Random(20261207)
    for w in (8, 16, 32, 64, 128):
        for _ in range(2):
            bits = tuple(rng.randint(0, 1) for _ in range(w))
            q, tape = G.id_elem, list(bits)
            for t in range(w):
                step = G.step_rl if t % 2 else G.step_lr
                for j in (reversed(range(w)) if t % 2 else range(w)):
                    q, tape[j] = step(q, tape[j])
            need((q, tuple(tape)) == core.oracle_balanced_s5_pingpong(bits, w))
            balanced.append([w, 1, 120 << w])
    for step in (G.step_lr, G.step_rl):
        need(len({step(i, b) for i in range(120) for b in (0, 1)}) == 240)
    rng = Random(20261208)
    node = core._tree_node_fn
    for H in (8, 16, 32, 64, 128):
        for _ in range(2):
            leaves = tuple(rng.randint(0, 7) for _ in range(8))
            row = leaves
            for t in range(1, H+1):
                row = tuple(node(t, i, row[2*i % 8], row[(2*i+1) % 8], 3)
                            for i in range(8))
                if t == H//2:
                    ways = 1
                    for i in range(4):
                        ways *= sum((node(t, i, a, b, 3), node(t, i+4, a, b, 3)) ==
                                    (row[i], row[i+4]) for a, b in product(range(8), repeat=2))
                    need(ways > 0)
                    trees.append([H, ways, 1 << 24])
            need(row[0] == core.oracle_tall_skinny_treeeval(leaves, H, 3))
    rng = Random(20261209)
    for w in (8, 16, 32, 64):
        for _ in range(2):
            tapes = tuple(tuple(rng.randint(0, 1) for _ in range(w)) for _ in range(2))
            state = (G.id_elem, tapes, (0, w-1), (1, -1), 0)
            for t in range(w*w):
                state = coupled_step(state, t)
                if t+1 == w*w//2:
                    hits = preimages(state, t)
                    need(1 <= hits <= 36)
                    coupled.append([w, hits, (120*4*w*w*(4*t+1)) << (2*w)])
            need((state[0], *state[1], state[-1]) ==
                 core.oracle_coupled_2tape_nonoblivious(*tapes, w*w))
    return dict(balanced=balanced, trees=trees, coupled=coupled)


def main():
    need({gate(a, b) for a, b in product(range(5), repeat=2)} ==
         set(product(range(5), repeat=2)))
    hybrid = candidates(Counter({(1, 0, 0): 1, (0, 1, 0): 1, (0, 0, 1): 1}), (1,))
    need(hybrid == {(0, 0, 0)})
    # Two horizontal cuts with the same guess instead of independent ones.
    correlated = sum(grid((0,)*4, {(0, 0, 1): u, (0, 1, 1): u}) == (0,)*4 for u in range(5))
    need(correlated == 1)
    data = dict(core_sha256=sha256((CORE/"core_wall2_harness.py").read_bytes()).hexdigest(),
                grids=[erase(2, 4), erase(3, 3)], chains=[chain(2), chain(3)],
                spurious_row=next(iter(hybrid)), correlated_hits_of_five=correlated,
                mask=mask_test(), panel=panel())
    text = json.dumps(data, indent=2, sort_keys=True)+"\n"
    if sys.argv[1:] == ["--check"]:
        need((HERE/"global_mass.json").read_text() == text)
        print("PASS weights, checkpoint recovery, restoration, immutable cores")
    else:
        print(text, end="")


if __name__ == "__main__":
    main()
