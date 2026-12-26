"""Check recovery after destructive local forecasts and a limit on probes.

FRAME: bridge
CARRIER: catalytic_tape
MOONSHOT_BRANCH: global_return
CORE_TARGET: general multitape simulation and all three immutable families
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite controls and local substitutions, no metered solver
Research-Gate: diagnostic exact search, restoration and obstructions
CONSTRUCTION INPUTS: trial transitions, previous certified queries, seed, shift list
VERIFICATION INPUTS: direct runs, exhaustive small maps, immutable physical oracles
REPRO: python3 -B -W error global_return.py --check
"""
from collections import Counter
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from random import Random
import sys

ROOT = Path(__file__).resolve().parent
PLAN = "2e2da3187ca1bf119c6178f7a612b2ca320e93fccc27be669989459bc968d719"
sys.path.insert(0, str(ROOT.parent / "moonshot_core"))
import core_wall2_harness as core

G = core.S5


def map_trip(succ, seed, limit, undo=True):
    n = len(succ)

    def edges(v):
        # Distinguish the two incidences even for loops and two-cycles.
        e = [("out", v)] if v < n else []
        return e + [("in", u) for u, w in enumerate(succ) if w == v]

    def move(v, direction):
        p = None
        while True:
            order = [None] + edges(v)
            p = order[(order.index(p)+direction) % len(order)]
            if p is None:
                return v
            typ, u = p
            v, p = (succ[u], ("in", u)) if typ == "out" else (u, ("out", u))

    v = seed
    for count in range(1, limit+1):
        v = move(v, 1)
        if v >= n:
            break
    result = v if v >= n else None
    if undo:
        for _ in range(count):
            v = move(v, -1)
    return result, v % n


def map_checks():
    c = Counter()
    for succ in product(range(8), repeat=4):
        def run(v):
            for _ in range(4):
                if v >= 4:
                    return v
                v = succ[v]
            return v if v >= 4 else None
        actual = list(map(run, range(4)))
        first = []
        for s, goal in enumerate(actual):
            out, bank = map_trip(succ, s, 4)
            assert bank == s and out == goal
            single, bank = map_trip(succ, s, 1)
            assert bank == s and single in (None, goal)
            if single is not None:
                first.append(single)
            c["starts"] += 1
            c["no_halt"] += goal is None
            c["insufficient_one"] += single is None and goal is not None
            c["missing_reverse"] += map_trip(succ, s, 1, False)[1] != s
        assert sorted(first) == sorted(set(actual)-{None})
        c["maps"] += 1
        c["direct_terminal_maps"] += min(succ) >= 4
        c["terminals_hit_once"] += len(first)
    assert c["insufficient_one"] and c["missing_reverse"]
    # Even a permutation can have a single exponentially slow start.
    def delay(s, bits):
        v = s
        time = 0
        if v == 0:
            while True:
                v = (v+1) % (1 << bits)
                time += 1
                if not v:
                    break
        assert s == v
        return time
    times = [delay(s, 12) for s in range(4096)]
    assert sum(times) == max(times) == 4096
    c.update(slow_start=max(times), mean_rounds=sum(times)//len(times))
    return dict(c)


def span(generators):
    out = {0}
    for g in generators:
        out |= {s ^ g for s in out}
    return out


def cover(d, sets, rng):
    """Find one Toeplitz prefix and common extra shifts. Tiny verifier only."""
    universe = set(range(1 << d))
    a = d - (min(map(len, sets)).bit_length()-1)
    # Exercise the compressed prefix even when the proof's larger prefix
    # could contain the whole bank. Exhaustive certification is decisive.
    r = min(d, a+1)
    for _ in range(256):
        key = rng.getrandbits(d+r-1)
        columns = [(key >> j) & ((1 << d)-1) for j in range(r)]
        base = span(columns)
        gaps = [universe - {x ^ s for x in group for s in base} for group in sets]
        # Here the finite check allows up to d additional columns.
        for _ in range(d):
            if not any(gaps):
                break
            g = rng.randrange(1 << d)
            columns.append(g)
            gaps = [{x for x in hole if x ^ g in hole} for hole in gaps]
        if not any(gaps):
            return columns, a
    raise AssertionError("failed finite cover")


def modulus(n):
    def rem(x, y):
        while x.bit_length() >= y.bit_length():
            x ^= y << (x.bit_length()-y.bit_length())
        return x
    for p in range(1 << n, 2 << n):
        if all(rem(p, q) for q in range(2, 2 << (n//2))):
            return p
    raise AssertionError("no field")


def powers(d, y, poly):
    a = 1
    result = []
    for _ in range(d):
        result.append(a)
        v, b, z = a, y, 0
        while b:
            if b & 1:
                z ^= v
            b >>= 1
            v <<= 1
            if v.bit_length() == poly.bit_length():
                v ^= poly
        a = z
    return result


def compressed_check():
    # Exercise the extra columns separately on deliberate quarter-sized
    # holes. Verify the base bias via root counts for every parity.
    rng = Random(260224)
    results = []
    for d in (6, 9, 12):
        N = 1 << d
        n = 2+d.bit_length()
        poly = modulus(n)
        roots = Counter()
        for y in range(1 << n):
            values = [0]
            for p in powers(d, y, poly):
                values.extend([v ^ p for v in values])
            roots.update(i for i, z in enumerate(values) if i and not z)
        peak = max(roots.values())
        assert peak <= d-1 and 4*peak <= 1 << n
        holes = [set(rng.sample(range(N), N//8)), set(range(N//8))]
        m = 2
        rounds = []
        while any(holes):
            assert sum(map(len, holes)) << m <= N
            n = m+d.bit_length()
            poly = modulus(n)
            for _ in range(1024):
                x, y = rng.getrandbits(n), rng.getrandbits(n)
                g = sum(((x & v).bit_count() & 1) << j
                        for j, v in enumerate(powers(d, y, poly)))
                nxt = [{i for i in group if i ^ g in group} for group in holes]
                remain = sum(map(len, nxt))
                if remain << (2*m-1) <= N:
                    holes = nxt
                    rounds.append([m, x, y, remain])
                    break
            else:
                raise AssertionError("shift generation")
            m = 2*m-1
        results.append(dict(d=d, peak_roots=peak, rounds=rounds))
    return results


def coverage_checks():
    rng = Random(260224)
    c = Counter()
    for d in (1, 2, 3):
        u = range(1 << d)
        for mask in range(1, 1 << len(u)):
            group = {s for s in u if mask >> s & 1}
            columns, _ = cover(d, [group], rng)
            shifts = sorted(span(columns))
            c["sets"] += 1
            for s in u:
                v = next(x for x in shifts if s ^ x in group)
                assert (s ^ v) ^ v == s
                c["restored"] += 1
                c["bad_without_undo"] += v != 0
                c["miss_fixed_01"] += s not in group and (s ^ 1) not in group
    assert c["miss_fixed_01"] and c["bad_without_undo"]
    hold = []
    for d in (6, 9, 12):
        u = list(range(1 << d))
        groups = [{s for s in u if s % 8 == k} for k in range(8)]
        groups += [set(rng.sample(u, len(u)//8)) for _ in range(5)]
        cols, a = cover(d, groups, rng)
        shifts = span(cols)
        # Cross-check all translates without using the shrinking-gap recurrence.
        for group in groups:
            assert {x ^ y for x in shifts for y in group} == set(u)
        hold.append(dict(bits=d, a=a, groups=len(groups), shifts=len(shifts),
                         generators=cols, covered_pairs=len(groups)*len(u)))
    return dict(small=dict(c), holdout=hold)


def loan(bank, query, flip, count, depth=1):
    """Specialized first-marker tour. Terminal (answer, u>>1) has two starts.

    The child must be certified seed-independent. At the terminal the cyclic
    order of marked leaves is terminal, odd start, even start. Unreachable
    reply branches have no markers. We explicitly replay each query edge.
    """
    count["depth"] = max(count["depth"], depth)
    for shift in (0, 1):
        bank[0] ^= shift ^ flip
        y = query()
        count["terminal_visits"] += 1
        if bank[0] & 1:
            bank[0] >>= 1
            # Next marker is the paired even start. Turn around there.
            bank[0] <<= 1
            assert query() == y
            bank[0] ^= flip
            bank[0] ^= flip
            assert query() == y
            bank[0] >>= 1
            count["miss"] += 1
            bank[0] = 2*bank[0]+1  # inverse from paired start
            assert query() == y
            bank[0] ^= flip ^ shift
            continue
        bank[0] >>= 1  # terminal marker
        bank[0] <<= 1  # inverse from terminal reaches the even start
        assert query() == y
        bank[0] ^= flip ^ shift
        count["delivered"] += 1
        return y
    raise AssertionError("no shift")


def update(ctrl, a, b, i, w):
    q, h0, h1, d0, d1, r = ctrl
    v, x = G.step_lr(q, a ^ b)
    q, y = G.step_rl(v, b ^ x)
    heads, ds = [h0, h1], [d0, d1]
    for j, bit in enumerate([x, y]):
        turn = (q & 7) == 3 if j == 0 else ((q >> 2) & 7) == 5
        if turn and i % max(2, w//2) == j:
            ds[j] *= -1
            r += 1
        step = ds[j] if bit == ((q >> j) & 1) else 0
        if not 0 <= heads[j]+step < w:
            ds[j] *= -1
            r += 1
            step = ds[j]
        heads[j] += step
    return (q, *heads, *ds, r), (x, y)


def discover(rows, initial, count):
    """Only descriptors and starting controllers are saved between steps."""
    bank = [initial]
    w = len(rows[0])
    controllers = [(G.id_elem, 0, w-1, 1, -1, 0)]
    chosen = []

    def cell(i, j, address, depth):
        for v in reversed(range(i)):
            if controllers[v][1+j] == address:
                a, b = (predict(v, k, chosen[v], depth) for k in range(2))
                return update(controllers[v], a, b, v, w)[1][j]
        count["input_reads"] += 1
        return rows[j][address]

    def predict(i, j, mode, depth):
        def get():
            return cell(i, j, controllers[i][1+j], depth+1)
        if mode == "loop":
            # The first marker in a closed component is another start.
            return None
        if mode == "zero":
            return 0
        y = loan(bank, get, 2 | ((i+j) & 1), count, depth)
        if mode == "damage":
            bank[0] ^= 1
        return y ^ int(mode == "last_error" and bank[0] == 3 and j == 1)

    for i in range(w*w):
        for mode in ("loop", "damage", "last_error", "zero", "recover"):
            valid = True
            for s in range(4):
                bank[0] = s
                for j in (0, 1):
                    got = predict(i, j, mode, 1)
                    if bank[0] != s or got is None:
                        valid = False
                        break
                    expected = cell(i, j, controllers[i][1+j], 1)
                    if got != expected or bank[0] != s:
                        valid = False
                        break
                if not valid:
                    break
            bank[0] = initial  # one outer backup for malformed test programs
            if valid:
                chosen.append(mode)
                count["chosen_" + mode] += 1
                break
            count["refused_" + mode] += 1
        assert len(chosen) == i+1 and chosen[i] in ("zero", "recover")
        a, b = (predict(i, j, chosen[i], 1) for j in range(2))
        controllers.append(update(controllers[i], a, b, i, w)[0])
        assert bank[0] == initial
    result = [tuple(cell(w*w, j, c, 1) for c in range(w)) for j in range(2)]
    assert bank[0] == initial
    return controllers[-1][0], *result, controllers[-1][-1]


def nested_checks():
    c = Counter()
    for x in product((0, 1), repeat=4):
        rows = (x[:2], x[2:])
        target = core.oracle_coupled_2tape_nonoblivious(*rows, 4)
        for s in range(4):
            assert discover(rows, s, c) == target
            c["exact_runs"] += 1
    assert c["refused_last_error"] == c["refused_damage"] == c["refused_loop"] == 256
    assert c["refused_zero"] and c["chosen_zero"] and c["depth"] >= 2
    return dict(c)


def families():
    counts = Counter()
    bank = [3]

    def fetch(row, i):
        v = loan(bank, lambda: row[i], (i & 1) ^ 2, counts)
        assert bank[0] == 3
        return v

    def check(kind, w, rng):
        def bits():
            return tuple(rng.randint(0, 1) for _ in range(w))
        if kind == 0:
            xs = bits()
            row, q = list(xs), G.id_elem
            for i in range(w):
                for j in range(w):
                    h = w-1-j if i % 2 else j
                    step = G.step_rl if i % 2 else G.step_lr
                    q, row[h] = step(q, fetch(row, h))
            assert (q, tuple(row)) == core.oracle_balanced_s5_pingpong(xs, w)
        elif kind == 1:
            xs = tuple(rng.randint(0, 7) for _ in range(8))
            layer = xs
            for i in range(1, w+1):
                layer = tuple(core._tree_node_fn(i, j, fetch(layer, 2*j % 8),
                              fetch(layer, (2*j+1) % 8), 3) for j in range(8))
            assert layer[0] == core.oracle_tall_skinny_treeeval(xs, w, 3)
        else:
            xs, ys = bits(), bits()
            a, b = list(xs), list(ys)
            ctl = (G.id_elem, 0, w-1, 1, -1, 0)
            for i in range(w*w):
                u, v = ctl[1:3]
                ctl, (a[u], b[v]) = update(ctl, fetch(a, u), fetch(b, v), i, w)
            assert (ctl[0], tuple(a), tuple(b), ctl[-1]) == (
                core.oracle_coupled_2tape_nonoblivious(xs, ys, w*w))

    fresh = Random(260222)
    for k in range(3):
        rng = Random(20261207+k)
        for w in (8, 16, 32, 64, 128)[:5-int(k == 2)]:
            for _ in range(2):
                check(k, w, rng)
                counts["original"] += 1
        for w in (11, 19, 37):
            check(k, w, fresh)
            counts["fresh"] += 1
    return dict(counts)


def edge_checks():
    # Four requests, eight potential replies, four terminal labels. Each
    # reply has one pure exit and either one or zero request predecessors.
    # Count even membership tests needed at unused replies.
    c = Counter()
    for x in range(16):
        for pattern in range(256):
            def answer(u):
                return (x >> u) & 1

            def pure(v):
                u, b = divmod(v-4, 2)
                i = (pattern >> (2*u)) & 3
                return 12+i if b else i

            def next_marker(start):
                at, port, probes = start, None, 0
                while True:
                    if 4 <= at < 12:
                        u, b = divmod(at-4, 2)
                        # The two incidences may share an endpoint.
                        if port == -1:
                            at, port = pure(at), at
                        else:
                            probes += 1
                            if b == answer(u):
                                at, port = u, -1
                            else:
                                at, port = pure(at), at
                    else:
                        order = [None]+[v for v in range(4, 12) if pure(v) == at]
                        if at < 4:
                            order.append(-1)
                        dest = order[(order.index(port)+1) % len(order)]
                        if dest is None:
                            return at, probes
                        if dest == -1:
                            at, port = 4+2*at+answer(at), -1
                            probes += 1
                        else:
                            at, port = dest, dest

            reached = set()
            for s in range(4):
                v = s
                for _ in range(4):
                    v = pure(4+2*v+answer(v))
                    if v >= 12:
                        reached.add(v)
                        break
            hits = [next_marker(s) for s in range(4)]
            assert sorted(y for y, _ in hits if y >= 12) == sorted(reached)
            work = sum(q for _, q in hits)
            assert work <= 12
            c["families"] += 1
            c["max_probes_over_four_starts"] = max(c["max_probes_over_four_starts"], work)
            c["distinct_reached"] += len(reached)
    return dict(c)


def probe_check():
    # One coordinate of the three-row product, versus arbitrary XORs
    # of three truth tables omitting one argument apiece.
    def character(j, table):
        bits = 0
        for z in range(8):
            i = sum(((z >> ((j+h+1) % 3)) & 1) << h for h in range(2))
            bits |= ((table >> i) & 1) << z
        return bits
    masks = [[character(j, t) for t in range(16)] for j in range(3)]
    parity = sum((i.bit_count() % 2) << i for i in range(8))
    peak = linear = 0
    for x, y, z in product(*masks):
        peak = max(peak, abs(8-2*(x ^ y ^ z ^ 128).bit_count()))
        linear = max(linear, abs(8-2*(x ^ y ^ z ^ parity).bit_count()))
    assert peak == 6 and linear == 8 and 4*peak**4 <= 3*8**4
    return dict(tables=16**3, best_numerator=peak, linear_numerator=linear,
                denominator=8)


def pack(x, n, shift, reverse=False):
    return sum(((x >> i) & 1) << (shift * (n-1-i if reverse else i))
               for i in range(n))


def packed_test(n, key, z):
    m = n//4
    shift = n.bit_length()
    val = pack(z, n, shift, True) * pack(key, n+m-1, shift)
    bits = 0
    for j in range(m):
        b = ((key >> j) & z).bit_count() & 1
        assert b == (val >> (shift*(n-1+j))) & 1
        bits |= b << j
    return bits


def sources():
    rng = Random(260223)
    results = []
    for n in (4, 8, 12):
        m = n//4
        counts = Counter()
        for key in range(1 << (n+m-1)):
            cols = [(key >> j) & ((1 << n)-1) for j in range(m)]
            words = span(cols)
            dist = min(w.bit_count() for w in words if w) if len(words) == 1 << m else 0
            if key == 0:
                assert dist == 0
            counts[dist] += 1
            if n <= 8:
                for z in range(1 << n):
                    packed_test(n, key, z)
        good = sum(v for k, v in counts.items() if 8*k >= n)
        assert good and counts[0]
        results.append(dict(n=n, keys=sum(counts.values()), good=good,
                            zero_distance=counts[0], maximum=max(counts),
                            packed=sum(counts.values())*(1 << n) if n <= 8 else 0))
    hold = []
    for n in (17, 31, 64, 127):
        m = n//4
        reads = 0
        for _ in range(64):
            x, y, z = [rng.getrandbits(n) for _ in range(3)]
            key = rng.getrandbits(n+m-1)
            out = packed_test(n, key, x & y & z)
            for j in range(m):
                b = 0
                for i in range(n):
                    if key >> (i+j) & 1:
                        b ^= (x >> i & 1) & ((y >> i & 1) & (z >> i & 1))
                        reads += 3
                assert b == out >> j & 1
        hold.append(dict(n=n, cases=64, data_reads=reads))
    return dict(small=results, holdout=hold)


def main():
    if not __debug__:
        raise SystemExit("assertions required")
    raw = (ROOT / "GLOBAL_RETURN.md").read_bytes()
    assert sha256(raw.split(b"\n## Result\n")[0].rstrip()+b"\n").hexdigest() == PLAN
    record = dict(frozen=PLAN,
                  oracle=sha256(Path(core.__file__).read_bytes()).hexdigest(),
                  code=sha256(Path(__file__).read_bytes()).hexdigest(),
                  compressed=compressed_check(), maps=map_checks(), coverage=coverage_checks(), nested=nested_checks(),
                  local_only=families(), edge_counts=edge_checks(), probes=probe_check(), source=sources())
    receipt = Path(__file__).with_suffix(".json")
    render = json.dumps(record, indent=2, sort_keys=True)+"\n"
    if sys.argv[1:] == ["--check"]:
        assert receipt.read_text(encoding="ascii") == render
        print("Exact replay. Nested", record["nested"]["exact_runs"],
              "runs. Local only", record["local_only"]["original"],
              "+", record["local_only"]["fresh"])
    elif sys.argv[1:] == ["--write"]:
        with receipt.open("x", encoding="ascii") as handle:
            handle.write(render)
    elif not sys.argv[1:]:
        print(render, end="")
    else:
        raise SystemExit("usage: global_return.py [--write | --check]")


if __name__ == "__main__":
    main()
