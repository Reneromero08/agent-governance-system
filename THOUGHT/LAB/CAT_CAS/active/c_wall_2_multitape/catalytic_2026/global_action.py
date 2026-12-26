"""Discover and certify matrix actions, and test their capacity on moving tapes.

FRAME: bridge
CARRIER: catalytic_tape
MOONSHOT_BRANCH: global_action
CORE_TARGET: general multitape simulation and the unchanged three-family suite
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact finite controls, not a measured space candidate
Research-Gate: diagnostic exact joint actions and mixed layouts
CONSTRUCTION INPUTS: Boolean gates, trial rows and a proposed order
VERIFICATION INPUTS: complete small cubes, physical core, independent arithmetic
REPRO: python3 -B -W error global_action.py --check
"""
from dataclasses import dataclass
from fractions import Fraction
from hashlib import sha256
from itertools import permutations, product
import json
from pathlib import Path
from random import Random
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "moonshot_core"))
import core_wall2_harness as core

G = core.S5
PLAN = "8cae3671ac88a3e313364c5b8425c386410afd516bcaa8041317bf39220d4dbf"


def pivots(matrix):
    """Greedy row profile over Q. The finite checker retains its tiny rows."""
    basis, ids = {}, []
    for i, row in enumerate(matrix):
        v = list(row)
        for j, w in basis.items():
            if v[j]:
                v = [w[j]*a-v[j]*b for a, b in zip(v, w)]
        if any(v):
            ids.append(i)
            basis[next(k for k, t in enumerate(v) if t)] = v
    return ids


def adjugate(m):
    n = len(m)
    a = [list(map(Fraction, row)) + [Fraction(i == j) for j in range(n)]
         for i, row in enumerate(m)]
    det = Fraction(1)
    for j in range(n):
        p = next(k for k in range(j, n) if a[k][j])
        if p != j:
            a[p], a[j] = a[j], a[p]
            det = -det
        factor = a[j][j]
        det *= factor
        a[j] = [x/factor for x in a[j]]
        for k in range(n):
            if k != j and a[k][j]:
                a[k] = [x-a[k][j]*y for x, y in zip(a[k], a[j])]
    adj = [[v*det for v in row[n:]] for row in a]
    assert det.denominator == 1 and all(v.denominator == 1 for row in adj for v in row)
    return [[int(v) for v in row] for row in adj], int(det)


def mm(a, b):
    return [[sum(x*y for x, y in zip(r, c)) for c in zip(*b)] for r in a]


@dataclass
class Train:
    layers: list
    den: int = 1

    def raw(self, x):
        row = [[1]]
        for i, layer in enumerate(self.layers):
            row = mm(row, layer[x >> i & 1])
        return row[0][0]

    def value(self, x):
        v = self.raw(x)
        assert v in (0, self.den)
        return int(v != 0)

    def width(self):
        return max(len(z[0]) for z in self.layers)


def simple(m, pos=-1, bit=1):
    return Train([([[0]], [[1]]) if j == pos else ([[bit]], [[bit]]) for j in range(m)])


def propose(m, f, weight):
    """Only trial values supplied by f. Bit zero is the first variable."""
    pref, layers, den = [0], [], 1
    for cut in range(1, m+1):
        if cut == m:
            suffix = [0]
        else:
            a = [i for i in range(1 << cut) if i.bit_count() <= weight]
            b = [i << cut for i in range(1 << (m-cut)) if i.bit_count() <= weight]
            sample = [[f(x | y) for y in b] for x in a]
            new_pref = [a[i] for i in pivots(sample)]
            if not new_pref:
                return simple(m, bit=0)
            suffix = [b[j] for j in pivots(list(zip(*sample)))]
            inv, det = adjugate([[f(x | y) for y in suffix] for x in new_pref])
            den *= det
        pair = []
        for z in (0, 1):
            sub = [[f(x | (z << (cut-1)) | y) for y in suffix] for x in pref]
            pair.append(mm(sub, inv) if cut < m else sub)
        layers.append(pair)
        if cut < m:
            pref = new_pref
    return Train(layers, den)


def mass(m, terms):
    """Sum over every word of a product, contracting one letter at a time."""
    if not terms:
        return 1 << m
    state = {(0,)*len(terms): 1}
    for i in range(m):
        nxt = {}
        for index, v in state.items():
            for z in range(2):
                rows = (t.layers[i][z][j] for j, t in zip(index, terms))
                sparse = [[(k, x) for k, x in enumerate(row) if x] for row in rows]
                for edges in product(*sparse):
                    dst = tuple(k for k, _ in edges)
                    val = v
                    for _, a in edges:
                        val *= a
                    nxt[dst] = nxt.get(dst, 0) + val
        state = nxt
    return state.get((0,)*len(terms), 0)


def residual(m, expr):
    """Exact squared error of sum c * product(terms), including denominators."""
    acc = Fraction()
    for i, (c, ts) in enumerate(expr):
        for j, (d, us) in enumerate(expr[:i+1]):
            if c*d == 0:
                continue
            num = c*d*(1 if i == j else 2)*mass(m, ts+us)
            den = 1
            for t in ts+us:
                den *= t.den
            acc += Fraction(num, den)
    assert acc >= 0
    return acc


def check_proposals():
    full = partial = 0
    widths = []
    constant = simple(3)
    for code in range(256):
        truth = tuple(code >> i & 1 for i in range(8))
        t = propose(3, truth.__getitem__, 3)
        u = propose(3, truth.__getitem__, 1)
        assert tuple(t.value(i) for i in range(8)) == truth
        widths.append(t.width())
        full += 1
        e = residual(3, [(1, (u,)), (-1, (t,))])
        assert e == sum((Fraction(u.raw(i), u.den)-truth[i])**2 for i in range(8))
        partial += e != 0
    m = 6
    sampled = set()

    def needle(x):
        sampled.add(x)
        return int(x == 2**m-1)

    wrong = propose(m, needle, 1)
    assert all(x != 63 for x in sampled) and wrong.value(63) == 0
    # Children at the last AND split are given exactly. The failed detector
    # is a false positive for agreement of the trials, not for the gate.
    left = propose(m, lambda x: int(x & 7 == 7), m)
    right = propose(m, lambda x: int(x >> 3 == 7), m)
    assert residual(m, [(1, (wrong,)), (-1, (left, right))]) == 1
    # Signed cancellation would conceal two opposite discrepancies.
    assert mass(3, (simple(3, 1),)) == mass(3, (simple(3, 0),))
    assert residual(3, [(1, (simple(3, 1),)), (-1, (simple(3, 0),))]) == 4
    assert mass(3, (constant,)) == 8
    return dict(tables=full, max_width=max(widths), weight_one_errors=partial,
                hidden=63, distinct_trials=len(sampled), squared_error=1,
                lost_by_signed_sum=4)


class Network:
    """Tiny exhaustive verifier. Each earlier label is already certified."""

    def __init__(self, m):
        self.m = m
        self.n = 1 << m
        self.mask = (1 << self.n)-1
        self.gates = 0
        self.checks = 0
        self.store = {0: simple(m, bit=0), self.mask: simple(m)}
        self.src = []
        for j in range(m):
            v = sum((x >> j & 1) << x for x in range(self.n))
            self.src.append(v)
            self.store[v] = simple(m, j)

    def gate(self, a, b, mode):
        self.gates += 1
        u, v = self.store[a], self.store[b]
        if mode == "and":
            out, eq = a & b, [(-1, (u, v))]
        elif mode == "not":
            out, eq = self.mask ^ a, [(-1, ()), (1, (u,))]
        elif mode == "or":
            out, eq = a | b, [(-1, (u,)), (-1, (v,)), (1, (u, v))]
        else:
            raise ValueError(mode)
        if out not in self.store:
            self.store[out] = propose(self.m, lambda x: out >> x & 1, self.m)
        cert = self.store[out]
        assert residual(self.m, [(1, (cert,))]+eq) == 0
        self.checks += 1
        return out

    def either(self, a, b):
        return self.gate(a, b, "or")

    def both(self, a, b):
        return self.gate(a, b, "and")

    def pick(self, a, val):
        return a if val else self.gate(a, 0, "not")


def advance(ctrl, t, w, a, b, cell):
    i, j, q, u, v, r = ctrl
    q, x, y = cell(q, a, b)
    phase = t % max(2, w//2)
    if phase == 0 and q % 8 == 3:
        u, r = -u, r+1
    if phase == 1 and q//4 % 8 == 5:
        v, r = -v, r+1
    if x == q % 2:
        if not 0 <= i+u < w:
            u, r = -u, r+1
        i += u
    if y == q//2 % 2:
        if not 0 <= j+v < w:
            v, r = -v, r+1
        j += v
    return (i, j, q, u, v, r), x, y


def cell(q, a, b):
    q, x = G.step_lr(q, a ^ b)
    q, y = G.step_rl(q, b ^ x)
    return q, x, y


def tiny_core():
    net = Network(4)
    tape = net.src[:]
    states = {(0, 1, G.id_elem, 1, -1, 0): net.mask}
    active = []
    for t in range(4):
        fresh, row = {}, [0]*4
        for c, mask in states.items():
            for a, b in product((0, 1), repeat=2):
                p, r = c[0], c[1]+2
                gate = net.both(net.both(mask, net.pick(tape[p], a)), net.pick(tape[r], b))
                if gate == 0:
                    continue  # this zero was checked as an identity on all 16 inputs
                dest, x, y = advance(c, t, 2, a, b, cell)
                fresh[dest] = net.either(fresh.get(dest, 0), gate)
                for k, wire in enumerate(tape):
                    if k in (p, r):
                        value = gate if (x if k == p else y) else 0
                    else:
                        value = net.both(gate, wire)
                    row[k] = net.either(row[k], value)
        active.append(len(fresh))
        states, tape = fresh, row
    probes = [0]*11  # seven permutation bits and four reversal-count bits
    for c, guard in states.items():
        for i in range(11):
            if (c[2] >> i if i < 7 else c[5] >> (i-7)) & 1:
                probes[i] = net.either(probes[i], guard)
    for x in range(16):
        start = tuple(x >> i & 1 for i in range(4))
        q, a, b, r = core.oracle_coupled_2tape_nonoblivious(start[:2], start[2:], 4)
        out = [net.store[v].value(x) for v in probes+tape]
        assert out == [q >> i & 1 for i in range(7)] + [r >> i & 1 for i in range(4)] + list(a+b)
    assert net.gates == net.checks
    return dict(inputs=16, controller_counts=active, gate_identities=net.gates,
                distinct_actions=len(net.store), maximum_width=max(t.width() for t in net.store.values()),
                output_widths=[net.store[v].width() for v in probes+tape])


def local_core():
    # These larger checks exercise local actions, with dense rolling state.
    def pair(q, z):
        a, x, y = cell(q, z & 1, z >> 1)
        return a + 128*x + 256*y

    trans = [propose(2, lambda z: pair(q, z), 2) for q in range(120)]
    for q, tr in enumerate(trans):
        assert all(tr.raw(z) == tr.den*pair(q, z) for z in range(4))

    def packed(q, a, b):
        tr = trans[q]
        v = tr.raw(a+2*b)//tr.den
        return v % 128, v//128 % 2, v//256

    def row(n, rng):
        return tuple(rng.randint(0, 1) for _ in range(n))

    digest = sha256()
    counts = []
    for name, sizes, seed, trials in [
            ("balanced", (8, 16, 32, 64, 128), 20261207, 2),
            ("tree", (8, 16, 32, 64, 128), 20261208, 2),
            ("coupled", (8, 16, 32, 64), 20261209, 2),
            ("balanced", (9, 17, 35), 260220, 1),
            ("tree", (9, 17, 35), 260220, 1),
            ("coupled", (9, 17, 35), 260220, 1)]:
        rng = Random(seed)
        steps = 0
        for n in sizes:
            for _ in range(trials):
                if name == "balanced":
                    a = row(n, rng)
                    u = list(a)
                    q = G.id_elem
                    for t in range(n):
                        op = G.step_rl if t % 2 else G.step_lr
                        for base in range(n):
                            i = n-1-base if t % 2 else base
                            tr = propose(1, lambda z: sum(v << (7*j) for j, v in enumerate(op(q, z))), 1)
                            pair_code = tr.raw(u[i])
                            q, u[i] = pair_code % 128, pair_code >> 7
                            steps += 1
                    out = q, tuple(u)
                    assert out == core.oracle_balanced_s5_pingpong(a, n)
                elif name == "tree":
                    a = tuple(rng.randint(0, 7) for _ in range(8))
                    u = a
                    for t in range(1, n+1):
                        nxt = []
                        for i in range(8):
                            table = [[core._tree_node_fn(t, i, x, y, 3) for y in range(8)]
                                     for x in range(8)]
                            # Full cross at the child split. Use the small integer identity
                            # on all entries independently of the actual requested pair.
                            rows = pivots(table)
                            cols = pivots(list(zip(*table)))
                            adj, d = adjugate([[table[x][y] for y in cols] for x in rows])
                            num = mm(mm([[v[j] for j in cols] for v in table], adj),
                                     [table[j] for j in rows])
                            assert num == [[d*z for z in v] for v in table]
                            nxt.append(num[u[2*i % 8]][u[(2*i+1) % 8]]//d)
                            steps += 1
                        u = nxt
                    out = u[0]
                    assert out == core.oracle_tall_skinny_treeeval(a, n, 3)
                else:
                    a, b = row(n, rng), row(n, rng)
                    u, v = list(a), list(b)
                    c = (0, n-1, G.id_elem, 1, -1, 0)
                    for t in range(n*n):
                        i, j = c[:2]
                        c, u[i], v[j] = advance(c, t, n, u[i], v[j], packed)
                        steps += 1
                    out = c[2], tuple(u), tuple(v), c[5]
                    assert out == core.oracle_coupled_2tape_nonoblivious(a, b, n*n)
                digest.update(repr(out).encode("ascii"))
        counts.append([name, seed, trials*len(sizes), steps])
    return dict(families=counts, digest=digest.hexdigest(),
                joint_cell_ranks=[sum(tr.width() == k for tr in trans) for k in (1, 2)])


def loans():
    """Two nonlinear layers. Rebuild tiny transition matrices after each call."""
    def evolve(x):
        return x >> 1 | (((x & 1) ^ ((x >> 1) & (x >> 2))) << 2)

    def run(x, seed, omit):
        loan = seed
        skipped = False
        queries = transfers = 0

        def translate(depth, k, slot):
            nonlocal loan, queries, transfers
            if not depth:
                loan ^= (x >> k & 1) << slot
                return

            def generate():
                return propose(3, lambda y: evolve(y) >> k & 1, 3)

            def entry(start, end, i, j):
                nonlocal queries, transfers, skipped
                if end-start == 1:
                    take = (slot+start+1) % 4
                    saved = loan >> take & 1
                    translate(depth-1, start, take)
                    bit = (loan >> take & 1) ^ saved
                    if omit and depth == 2 and not skipped:
                        skipped = True
                    else:
                        translate(depth-1, start, take)
                    queries += 1
                    return generate().layers[start][bit][i][j] % 5
                mid = (start+end)//2
                width = len(generate().layers[mid][0])
                transfers += 1
                return sum(entry(start, mid, i, z)*entry(mid, end, z, j)
                           for z in range(width)) % 5

            v = entry(0, 3, 0, 0)*pow(generate().den, -1, 5) % 5
            assert v in (0, 1)
            loan ^= v << slot

        got = 0
        for k in range(3):
            saved = loan >> k & 1
            translate(2, k, k)
            got |= ((loan >> k & 1) ^ saved) << k
            translate(2, k, k)
            if not omit:
                assert loan == seed
        assert skipped == omit
        return got, loan, queries, transfers

    total = lost = queries = splits = 0
    for x, seed in product(range(8), range(16)):
        got, returned, q, s = run(x, seed, False)
        assert got == evolve(evolve(x)) and returned == seed
        total, queries, splits = total+1, queries+q, splits+s
        bad, left, _, _ = run(x, seed, True)
        assert bad == got
        lost += left != seed
    assert lost == 64
    assert lost > 0
    return dict(sources=8, all_four_bit_seeds=total, prior_bit_requests=queries,
                matrix_splits=splits, omitted_undo_failures=lost)


def codeword(n, x):
    z = 0
    for i in range(n):
        if (x >> i) & 1:
            z ^= x << (2*i)
    return x | (z << n)


def packed_word(n, x):
    stride = n.bit_length()
    a = sum(1 << (i*stride) for i in range(n) if (x >> i) & 1)
    b = sum(1 << (2*i*stride) for i in range(n) if (x >> i) & 1)
    c = a*b
    return x | (sum(((c >> (i*stride)) & 1) << i for i in range(3*n-2)) << n)


def spectra(n, perm):
    a = 1 << (n//2)
    b = (1 << n)//a
    words = [codeword(n, x) for x in perm]
    rect = 0
    for i in range(a):
        for j in range(i):
            pairs = [words[i*b+t] ^ words[j*b+t] for t in range(b)]
            assert len(set(pairs)) == b
            rect += b*(b-1)//2
    return rect


def fourth(perm, linear=False):
    words = [x if linear else codeword(4, x) for x in perm]
    selectors = 1 << (4 if linear else 14)
    summed = 0
    hist = {}
    for z in range(selectors):
        vals = [1-2*((v & z).bit_count() & 1) for v in words]
        mat = [vals[t:t+4] for t in range(0, 16, 4)]
        r = len(pivots(mat))
        hist[str(r)] = hist.get(str(r), 0)+1
        summed += sum(sum(x*y for x, y in zip(a, b))**2 for a in mat for b in mat)
    if not linear:
        assert summed == selectors*16*(4+4-1)
    else:
        assert hist == {"1": selectors} and summed == 256*selectors
    return dict(selectors=selectors, ranks=hist, trace_four_sum=summed)


def charts():
    checked = 0
    for n in range(1, 11):
        for x in range(1 << n):
            assert packed_word(n, x) == codeword(n, x)
            checked += 1
    count = rects = 0
    for n in range(1, 4):
        for perm in permutations(range(1 << n)):
            rects += spectra(n, perm)
            count += 1
    rng = Random(260221)
    labels = list(range(16))
    layouts = [labels, labels[::-1]] + [rng.sample(labels, 16) for _ in range(2)]
    exact = [fourth(p) for p in layouts]
    reserved = []
    for n in range(5, 9):
        perm = rng.sample(range(1 << n), 1 << n)
        reserved.append([n, spectra(n, perm)])
    return dict(words=checked, permutations=count, rectangles=rects,
                four_bits=exact, linear_identity=fourth(labels, True), reserved=reserved)


def mixtures():
    rng = Random(260222)
    layouts = [rng.sample(range(128), 16) for _ in range(2)]
    fixed = [rng.choice((-1, 1)) for _ in range(16)]
    codes = [codeword(4, x) for x in range(16)]
    expected = []
    for layout in layouts:
        # Each valid label contributes its row and column populations, less one.
        expected.append(sum(sum(i//16 == j//16 or i % 16 == j % 16 for j in layout)
                            for i in layout))
    total = [0, 0]
    minimum = 1 << 30
    for z in range(1 << 14):
        signs = [s*(1-2*((z & v).bit_count() & 1)) for s, v in zip(fixed, codes)]
        width = trace = energy = 0
        for which, layout in enumerate(layouts):
            # Sparse data matrix and a routed predictor with zero off the image.
            cols = [[] for _ in range(16)]
            pred = [[0]*16 for _ in range(8)]
            for x, label in enumerate(layout):
                i, j = divmod(label, 16)
                cols[j].append((i, signs[x]))
                if (x & 1) ^ (z & 1) == which:
                    pred[i][j] = signs[x]
                    energy += 1
            gram = [[0]*8 for _ in range(8)]
            for col in cols:
                for i, u in col:
                    for j, v in col:
                        gram[i][j] += u*v
            fourth_power = sum(a*a for row in gram for a in row)
            total[which] += fourth_power
            trace += fourth_power
            width += len(pivots(pred))
        assert energy == 16 and width*trace >= 16**2
        minimum = min(minimum, width*trace)
    assert total == [x << 14 for x in expected]
    return dict(selectors=1 << 14, valid=16, ambient=128, average_trace=expected,
                min_rank_sum_times_trace_sum=minimum, lower_limit=256)


def features():
    count = reads = products = 0
    for n in (2, 3):
        for x, z, seed in product(range(1 << n), range(1 << (4*n-2)), range(2)):
            def data(i):
                nonlocal reads
                reads += 1
                return x >> i & 1
            acc, bank = 0, seed
            for j in range(4*n-2):
                reads += 1  # selector
                if not (z >> j & 1):
                    continue
                if j < n:
                    acc ^= data(j)
                    continue
                for i in range(n):
                    k = j-n-2*i
                    if 0 <= k < n:
                        acc ^= bank & data(k)
                        bank ^= data(i)
                        acc ^= bank & data(k)
                        bank ^= data(i)
                        products += 1
                        assert bank == seed
            assert acc == (packed_word(n, x) & z).bit_count() % 2 and bank == seed
            count += 1
    return dict(inputs_and_seeds=count, raw_symbol_queries=reads, restored_products=products)


def main():
    if not __debug__:
        raise RuntimeError("run with assertions enabled")
    path = Path(__file__)
    assert not core.check_candidate_ast(path)
    plan = path.with_name("GLOBAL_ACTION.md").read_bytes().split(b"\n## Result\n")[0].rstrip()+b"\n"
    assert sha256(plan).hexdigest() == PLAN
    raw = path.with_name("GLOBAL_ACTION.md").read_bytes()
    extra = raw[raw.index(b"<!-- Further falsifier -->"):raw.index(b"<!-- End further falsifier -->")]
    addon = sha256(extra + b"<!-- End further falsifier -->\n").hexdigest()
    assert addon == "bde304e2e5e5c0a52ea504bdf0f12ef7aacc06e8dd09c86e5861223def85d10e"
    result = dict(frame="bridge", carrier="catalytic_tape", scope="diagnostic",
                  extra_plan_sha256=addon, mixtures=mixtures(), features=features(),
                  plan_sha256=PLAN, core_sha256=sha256(Path(core.__file__).read_bytes()).hexdigest(),
                  proposals=check_proposals(), coupled_circuit=tiny_core(),
                  local=local_core(), nested=loans(), charts=charts())
    saved = path.with_suffix(".json")
    out = json.dumps(result, sort_keys=True, indent=2)+"\n"
    if sys.argv[1:] == ["--check"]:
        if saved.read_text(encoding="utf-8") != out:
            raise SystemExit("receipt mismatch")
        print("PASS: all circuit identities, transfers, controls, permutations and moments")
    elif not sys.argv[1:]:
        print(out, end="")
    else:
        raise SystemExit("usage: global_action.py [--check]")


if __name__ == "__main__":
    main()
