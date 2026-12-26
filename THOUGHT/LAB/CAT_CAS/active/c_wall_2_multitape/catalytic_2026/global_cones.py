"""Check a one-head reduction and directed replay of coupled tape histories.

FRAME: bridge
CARRIER: catalytic_tape
MOONSHOT_BRANCH: global_cones
CORE_TARGET: balanced S5, coupled S5, wrapped TreeEval and conditional simulation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite differential checks, not a space-meter candidate
Research-Gate: diagnostic projection, cone support and homogeneous interpolation
CONSTRUCTION INPUTS: read-only tape symbols, horizon, selection and capacity
VERIFICATION INPUTS: physical core, dense trajectories and exhaustive small words
REPRO: python3 -B -W error global_cones.py --check
"""
import json
import sys
from dataclasses import dataclass
from hashlib import sha256
from itertools import product
from pathlib import Path
from random import Random

HERE = Path(__file__).resolve().parent
CORE = HERE.parent / "moonshot_core"
sys.path.insert(0, str(CORE))
import core_wall2_harness as core

G = core.S5


def marked(row, selected, forward=False, bad_turn=False):
    """Simulate the source, including a stationary turn or silent return."""
    w = len(row)
    tape = list(row)
    q = G.id_elem
    p = sweep = moves = 0
    right = True
    readout = None
    while True:
        use_left_rule = right ^ (bad_turn and sweep == 1)
        q, tape[p] = (G.step_lr if use_left_rule else G.step_rl)(q, tape[p])
        moves += 1
        if p == selected:
            readout = tape[p]
        if p != (w - 1 if right else 0):
            p += 1 if right else -1
            continue
        if sweep == w - 1:
            return q, readout, moves
        sweep += 1
        if forward:
            while p:
                p -= 1
                moves += 1
        else:
            right = not right


def random_row(w, rng):
    return tuple(rng.randint(0, 1) for _ in range(w))


def balanced():
    rng = Random(20261207)
    fresh = Random(260217)
    tests = {
        "exhaustive": [x for w in range(1, 8) for x in product(range(2), repeat=w)],
        "registered": [random_row(w, rng) for w in (8, 16, 32, 64, 128) for _ in range(2)],
        "reserved": [random_row(w, fresh) for w in (11, 19, 37)],
    }
    result = {}
    for name, rows in tests.items():
        calls = ticks = corrupt = 0
        digest = sha256()
        for x in rows:
            w = len(x)
            q, tape = core.oracle_balanced_s5_pingpong(x, w)
            alt = tuple(marked(x, i) for i in range(w))
            assert alt == tuple((q, bit, w*w) for bit in tape)
            wrong = tuple(marked(x, i, bad_turn=True) for i in range(w))
            corrupt += wrong != alt
            y = list(x)
            state = G.id_elem
            for t in range(w*w):
                state, y[t % w] = G.step_lr(state, y[t % w])
            wrap = tuple(marked(x, i, forward=True) for i in range(w))
            assert wrap == tuple((state, bit, w*w + (w-1)**2) for bit in y)
            digest.update(bytes([w, *x, q, *tape, state, *y]))
            calls += w
            ticks += w**3
        result[name] = dict(rows=len(rows), projections_per_schedule=calls,
                            alternating_source_ticks=ticks, wrong_turn_detected=corrupt,
                            outputs_sha256=digest.hexdigest())
    assert sum(r["wrong_turn_detected"] for r in result.values()) > 0
    return result


def wrapped_tree():
    rng = Random(20261208)
    got = []
    for height in (8, 16, 32, 64, 128):
        for _ in range(2):
            leaves = tuple(rng.randint(0, 7) for _ in range(8))
            row = leaves
            for level in range(1, height + 1):
                # 3 * 40 is zero mod 120. Only eight node positions recur.
                row = tuple(core._tree_node_fn(level % 40, i, row[2*i % 8],
                                               row[(2*i+1) % 8], 3) for i in range(8))
            assert row[0] == core.oracle_tall_skinny_treeeval(leaves, height, 3)
            got.append(row[0])
    return got


@dataclass(frozen=True)
class Record:
    end: tuple
    ranges: tuple


class Escape(Exception):
    """A speculative replay attempted an undeclared read."""


def event(data, start, t0, length, rule, allowed=None):
    c = start
    lo, hi = list(c[:2]), list(c[:2])
    for t in range(t0, t0 + length):
        keys = ((0, c[0]), (1, c[1]))
        for h, i in keys:
            if allowed and not (allowed[h][0] <= i <= allowed[h][1]):
                raise Escape()
            lo[h] = min(lo[h], i)
            hi[h] = max(hi[h], i)
        c, a, b = rule(t, c, data[keys[0]], data[keys[1]])
        data[keys[0]], data[keys[1]] = a, b
    return Record(c, tuple(zip(lo, hi)))


def cells(record):
    for h, (lo, hi) in enumerate(record.ranges):
        for i in range(lo, hi + 1):
            yield h, i


def cone(history, target):
    # Every inspected cell counts as written even for an unchanged symbol.
    # Earlier overlaps are exactly the closure of last-writer edges.
    need = {target}
    for i in reversed(range(target)):
        if any(max(a, c) <= min(b, d) for j in need
               for (a, b), (c, d) in zip(history[i].ranges, history[j].ranges)):
            need.add(i)
    return sorted(need)


def support(history, indices, width):
    return {(h, x // width) for i in indices for h, x in cells(history[i])}


def replay(initial, start, history, target, t0, chunk, width, cap, rule,
           limit, omit=False):
    ids = [target] if omit else cone(history, target)
    names = support(history, ids, width)
    if len(names) > cap:
        return None
    # Fetch only the needed symbols of the named epoch-start blocks.
    data = {k: initial[k] for j in ids for k in cells(history[j])}
    for j in ids:
        t = t0 + j*chunk
        rec = history[j]
        incoming = start if j == 0 else history[j-1].end
        try:
            seen = event(data, incoming, t, min(chunk, limit-t), rule, rec.ranges)
        except Escape:
            return None
        if seen != rec:
            return None
    return {k: data[k] for k in cells(history[target])}


def coupled_rule(w):
    def step(t, c, a, b):
        i, j, q, u, v, rev = c
        q, a = G.step_lr(q, a ^ b)
        q, b = G.step_rl(q, b ^ a)
        phase = t % max(2, w//2)
        if phase == 0 and q % 8 == 3:
            u = -u
            rev += 1
        if phase == 1 and (q//4) % 8 == 5:
            v = -v
            rev += 1
        if a == q % 2:
            if not 0 <= i + u < w:
                u = -u
                rev += 1
            i += u if w > 1 else 0
        if b == (q//2) % 2:
            if not 0 <= j + v < w:
                v = -v
                rev += 1
            j += v if w > 1 else 0
        return (i, j, q, u, v, rev), a, b
    return step


def check_coupled(x, y):
    w = len(x)
    limit = w*w
    k = 1
    while k**5 < limit:
        k += 1
    chunk = k*k
    length = k*k
    data = {(h, i): v for h, tape in enumerate((x, y)) for i, v in enumerate(tape)}
    c = (0, w-1, G.id_elem, 1, -1, 0)
    rule = coupled_rule(w)
    events = epochs = dropped = max_k = full = 0
    initial_k = 2*((w+chunk-1)//chunk)
    for t0 in range(0, limit, length*chunk):
        initial, start = dict(data), c
        out = dict(initial)
        hist = []
        epochs += 1
        for j, t in enumerate(range(t0, min(limit, t0+length*chunk), chunk)):
            r = event(data, c, t, min(chunk, limit-t), rule)
            c = r.end
            hist.append(r)
            names = support(hist, cone(hist, j), chunk)
            cap = len(names)
            max_k = max(max_k, cap)
            full += cap == initial_k
            args = (initial, start, hist, j, t0, chunk, chunk)
            assert replay(*args, cap-1, rule, limit) is None
            patch = replay(*args, cap, rule, limit)
            assert patch == {p: data[p] for p in cells(r)}
            dropped += replay(*args, cap, rule, limit, omit=True) != patch
            out.update(patch)
            events += 1
        assert out == data
    expected = core.oracle_coupled_2tape_nonoblivious(x, y, limit)
    rows = tuple(tuple(data[h, i] for i in range(w)) for h in range(2))
    assert (c[2], *rows, c[-1]) == expected
    return dict(w=w, block=chunk, epochs=epochs, events=events, max_K=max_k,
                total_blocks=initial_k, full_cones=full, drop_detected=dropped,
                output_sha256=sha256(repr(expected).encode()).hexdigest())


def coupled():
    rng = Random(20261209)
    small = [check_coupled(ab[:w], ab[w:]) for w in range(1, 4)
             for ab in product(range(2), repeat=2*w)]
    registered = [check_coupled(random_row(w, rng), random_row(w, rng))
                  for w in (8, 16, 32, 64) for _ in range(2)]
    fresh = Random(260218)
    reserved = [check_coupled(random_row(w, fresh), random_row(w, fresh))
                for w in (13, 23, 43)]
    all_cases = small + registered + reserved
    return dict(small=len(small), registered=registered, reserved=reserved,
                **{key: sum(r[key] for r in all_cases)
                   for key in ("epochs", "events", "full_cones", "drop_detected")})


def micro(t, c, a, b):
    i, j, q = c
    x, y = a ^ (q & b), a ^ b ^ q
    state = a ^ b
    return (i ^ x, j ^ state, state), x, y


def proposed(start):
    for i, j, q, both_a, both_b in product(range(2), repeat=5):
        yield Record((i, j, q), ((0, 1) if both_a else (start[0],)*2,
                                 (0, 1) if both_b else (start[1],)*2))


def candidates():
    """Exhaust all 2-chunk records, including moves, bounds and terminal state."""
    count = bad_ranges = bad_state = overflow = fits = 0
    start = (0, 1, 0)
    for bits in product(range(2), repeat=4):
        initial = dict(zip(product(range(2), repeat=2), bits))
        data = dict(initial)
        first = event(data, start, 0, 2, micro)
        last = event(data, first.end, 2, 2, micro)
        actual = [first, last]
        required = max(len(support(actual, cone(actual, j), 1)) for j in (0, 1))
        passed = {c: [] for c in (2, 3, 4)}
        for a in proposed(start):
            for b in proposed(a.end):
                guess = [a, b]
                count += 1
                for cap in passed:
                    tests = [replay(initial, start, guess, j, 0, 2, 1, cap, micro, 4)
                             for j in (0, 1)]
                    if None not in tests:
                        assert guess == actual
                        assert {**initial, **tests[0], **tests[1]} == data
                        passed[cap].append(guess)
                    elif cap == 4:
                        bad_ranges += a.end == first.end and b.end == last.end
                        bad_state += a.ranges == first.ranges and b.ranges == last.ranges
        for cap, survivors in passed.items():
            assert survivors == ([actual] if required <= cap else [])
            fits += required <= cap
            overflow += required > cap
    assert min(fits, overflow, bad_ranges, bad_state) > 0
    return dict(histories=count, capacities=[2, 3, 4], unique=fits, fail_closed=overflow,
                same_ends_bad_ranges=bad_ranges, same_ranges_bad_ends=bad_state)


def geometry():
    """Two full passes displaced by a block. Compare repeated overlap."""
    result = []
    for m in (3, 8, 16, 32, 64):
        b = 2*m
        one = lambda i: (b*i, b*(i+1)-1)
        last = m*b-1
        pairs = [(one(i), one(i)) for i in range(m)]
        pairs.append((one(m-1), (last, last)))
        pairs.extend((one(i), one(i+1)) for i in reversed(range(m-1)))
        pairs.append(((0, 0), one(0)))
        # A walks across every block. B walks out and back each time.
        overlapping = [(one(i), (0, b//2)) for i in range(m)]
        def check(seq):
            records = [Record((), r) for r in seq]
            edges = [{(h, lo//b) for h, (lo, hi) in enumerate(r)} for r in seq]
            component = set(edges[0])
            for _ in edges:
                for edge in edges:
                    if edge & component:
                        component.update(edge)
            maximum = 0
            for j in range(len(records)):
                ancestor = set(cone(records, j))
                # Independent direct last-write closure.
                earlier = {}
                flagged = []
                for i, rec in enumerate(records[:j+1]):
                    past = {i}
                    for cell in cells(rec):
                        if cell in earlier:
                            past.update(flagged[earlier[cell]])
                        earlier[cell] = i
                    flagged.append(past)
                assert flagged[-1] == ancestor
                maximum = max(maximum, len(support(records, ancestor, b)))
            return len(component), maximum
        good, bad = check(pairs), check(overlapping)
        assert good == (2*m, 4) and bad == (m+1, m+1)
        result.append(dict(m=m, connected=good[0], backward=good[1], chain=bad[1]))
    return result


# GF(4) in the basis 1,z with z^2=z+1. Vectors are (value,augmentation).
MUL = ((0, 0, 0, 0), (0, 1, 2, 3), (0, 2, 3, 1), (0, 3, 1, 2))
ELEMENTS = range(4)
VECTORS = list(product(ELEMENTS, repeat=2))


def weights(points):
    ans = []
    for x in points:
        den = 1
        for y in points:
            if x != y:
                den = MUL[den][x ^ y]
        ans.append((x, MUL[den].index(1)))
    return ans


OUTER = weights(range(4))
INNER = weights(range(3))


def shift(r, v, s):
    return r[0] ^ MUL[v][s], r[1] ^ s


def basis(r, bit):
    return r[0] if bit else r[1] ^ r[0]


def interpolation():
    """H chooses the tuple separately per predicate, even at shifted H."""
    # The two answers are (a,a xor b) at h=0 and (a&b,b) at h=1.
    # Enumerating h0 here names a SUPPORT. H itself stays in a shifted slot.
    def factor(index, y, hslot, tapes, x, z):
        total = 0
        for h0 in range(2):
            i, j = ((0, 0) if index == 0 else (0, 1)) if not h0 else (
                (0, 1) if index == 0 else (1, 1))
            acc = 0
            for r, wt in INNER:
                x, z = shift(x, tapes[i], r), shift(z, tapes[j], r)
                val = 0
                for u, v in ((0, 0), (0, 1), (1, 0), (1, 1)):
                    truth = ((u if index == 0 else u ^ v) if not h0 else
                             (u & v if index == 0 else v))
                    if y == truth:
                        val ^= MUL[basis(x, u)][basis(z, v)]
                x, z = shift(x, tapes[i], r), shift(z, tapes[j], r)
                acc ^= MUL[wt][val]
            total ^= MUL[basis(hslot, h0)][acc]
        return total, x, z

    seeds = wrong_augmentation = 0
    for h, a, b in product(range(2), repeat=3):
        expected = (a & (b if h else 1 ^ b), 1)
        for base in product(VECTORS, repeat=3):
            hs, x, z = base
            delta = [0, 0]
            bad = 0
            for s, wt in OUTER:
                hs = shift(hs, h, s)
                for y0, y1 in product(range(2), repeat=2):
                    p, x, z = factor(0, y0, hs, (a, b), x, z)
                    q, x, z = factor(1, y1, hs, (a, b), x, z)
                    term = MUL[wt][MUL[p][q]]
                    # The Boolean constant one extends to h_star, not one.
                    delta[1] ^= MUL[hs[1]][term]
                    bad ^= term
                    if y0 & y1:
                        delta[0] ^= MUL[hs[1]][term]
                hs = shift(hs, h, s)
                assert (hs, x, z) == base
            assert tuple(delta) == expected
            wrong_augmentation += bad != expected[1]
            # The target is write-only during this call, so combine shifts.
            for target in VECTORS:
                out = (target[0] ^ delta[0], target[1] ^ delta[1])
                assert out == shift(target, expected[0], 1)
                assert (out[0] ^ delta[0], out[1] ^ delta[1]) == target
                seeds += 1
    assert wrong_augmentation > 0
    return dict(field=4, inputs=8, pool_assignments_per_input=16**4,
                translations_and_reversals=seeds, bad_constant_per_nontarget_case=wrong_augmentation)


def edge_audit():
    """An edge names a particular last write, including parallel edges."""
    def bounce(t, width):
        lap, pos = divmod(t, width)
        return pos if lap % 2 == 0 else width-1-pos

    def graph(p, intervals):
        last = {}
        edges = []
        seen = [0] * len(intervals)
        for j, (a, b) in enumerate(intervals):
            for t in range(a, b):
                seen[j] |= 1 << bounce(t, p*p)
                h = bounce(t, p)
                if h in last and last[h] != j:
                    edges.append((last[h], j))
                last[h] = j
        return edges, seen

    def walk(edges, seen, cut):
        # Topological propagation. First track edges may be ignored here.
        past = [1 << i for i in range(len(seen))]
        coverage = list(seen)
        for i, (src, dst) in enumerate(edges):
            if not (cut >> i) & 1:
                past[dst] |= past[src]
                coverage[dst] |= coverage[src]
        return past[-1] & 1, max(x.bit_count() for x in coverage)

    counts = []
    for p in range(4, 9):
        for gap in range(3):
            if 4*p + gap > p*p:
                continue
            t = 2*p
            intervals = [(0, t)] + [(t+i, t+i+1) for i in range(gap)] + [(t+gap, p*p)]
            edges, seen = graph(p, intervals)
            total = 1 << len(edges)
            minimum = min(mask.bit_count() for mask in range(total)
                          if not walk(edges, seen, mask)[0])
            assert minimum == p
            counts.append([p, gap, total, minimum])

    rng = Random(260219)
    runs = chunks = cuts = 0
    for p in (4, 7, 9):
        w = p*p
        for _ in range(24):
            start = n = c = e = u = 0
            while start < w*w:
                stop = min(w*w, start + rng.randint(1, 5*w))
                epoch = []
                while start < stop:
                    t = min(stop, start + rng.randint(1, 3*p))
                    epoch.append((start, t))
                    start = t
                edges, seen = graph(p, epoch)
                mask = rng.getrandbits(len(edges))
                u = max(u, walk(edges, seen, mask)[1])
                n += len(epoch)
                e += 1
                c += mask.bit_count()
            assert p*w*w <= 2*p*p*(n+w) + u*(p*(e+w)+c)
            runs += 1
            chunks += n
            cuts += c
    return dict(p_gap_subsets_minimum=counts, subsets=sum(row[2] for row in counts),
                full_runs=runs, chunks=chunks, cuts=cuts)


def main():
    if not __debug__:
        raise RuntimeError("Run without -O")
    assert not core.check_candidate_ast(Path(__file__))
    prefix = (HERE / "GLOBAL_CONES.md").read_bytes().split(b"\n## Result\n")[0].rstrip() + b"\n"
    assert sha256(prefix).hexdigest() == "056d71a3a2ada288f4e33fea9a89d747494675a7fb1f7324741121477747f090"
    text = (HERE / "GLOBAL_CONES.md").read_bytes()
    extra = text[text.index(b"<!-- EXTRA CHECK -->"):text.index(b"<!-- END EXTRA CHECK -->")]
    extension = sha256(extra + b"<!-- END EXTRA CHECK -->\n").hexdigest()
    assert extension == "e2a5b6b91c321846fbf25bbab915797759b48aaee4e94002b821505796dd9d35"
    report = dict(frame="bridge", carrier="catalytic_tape", scope="theory checks only",
                  extra_plan_sha256=extension, cuts=edge_audit(),
                  core_sha256=sha256(Path(core.__file__).read_bytes()).hexdigest(),
                  plan_sha256=sha256(prefix).hexdigest(),
                  balanced=balanced(), tree=wrapped_tree(), coupled=coupled(),
                  enumeration=candidates(), geometry=geometry(), field=interpolation())
    out = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if sys.argv[1:] == ["--check"]:
        if HERE.joinpath("global_cones.json").read_text(encoding="utf-8") != out:
            raise SystemExit("receipt differs")
        print("PASS: one-head projections, directed replay, histories and borrowed pool")
    elif not sys.argv[1:]:
        print(out, end="")
    else:
        raise SystemExit("usage: global_cones.py [--check]")


if __name__ == "__main__":
    main()
