"""Exact finite checks for nested stochastic evaluations and blind queries.

FRAME: bridge
CARRIER: catalytic_tape
MOONSHOT_BRANCH: global_votes
CORE_TARGET: general deterministic multitape and all three immutable families
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite probability and transfer checks, no space benchmark
Research-Gate: diagnostic deterministic tests of stochastic formulas
CONSTRUCTION INPUTS: transition rules, previous certified coordinates and trial tags
VERIFICATION INPUTS: complete small truth tables and the immutable physical oracles
REPRO: python3 -B -W error global_votes.py --check
"""
from collections import Counter
from fractions import Fraction
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from random import Random
import sys

ROOT = Path(__file__).resolve().parent
PLAN = "5a656b2decc70a25c093f7ccfc62e7e5b140610e6f3eefeb1844563b283836f7"
sys.path.insert(0, str(ROOT.parent / "moonshot_core"))
import core_wall2_harness as core

G = core.S5


def initial_control():
    # Replay the preflight measurement without using the nested code.
    def head(z):
        row = tuple((z >> j) & 1 for j in range(4))
        return core.oracle_coupled_2tape_nonoblivious(row[:2], row[2:], 4)[0] & 1
    votes = [head(v) for v in range(16)]
    for x in range(16):
        score = sum((-1)**(votes[v]+((v ^ x) & mask).bit_count())
                    for v in range(16) for mask in range(16))
        assert score == 16*(-1)**head(x)
    return dict(inputs=16, numerator=16, denominator=256)


def table_check():
    c = Counter()
    for m in (1, 2, 3):
        n = 1 << m
        scale = 4*m
        for u in range(n):
            # Independent exact enumeration of all biased parity masks.
            signed = sum((-1)**((u & a).bit_count()) *
                         (scale-1)**a.bit_count() *
                         (scale+1)**(m-a.bit_count()) for a in range(n))
            assert signed == (2*scale)**m // scale**u.bit_count()
        worst = scale**m
        for f in range(1 << n):
            for x in range(n):
                total = biased = 0
                for v in range(n):
                    label = 1-2*((f >> v) & 1)
                    biased += label * scale**(m-(v ^ x).bit_count())
                    for a in range(n):
                        total += label * (-1)**((a & (v ^ x)).bit_count())
                true = 1-2*((f >> x) & 1)
                assert total == n*true and biased*true > 0
                worst = min(worst, true*biased)
                c["function_input_pairs"] += 1
                c["mask_evaluations"] += n*n
        assert worst == 2*scale**m-(scale+1)**m
        c["min_margin_" + str(m)] = str(Fraction(worst, n*scale**m))
    return dict(c)


def markov_check():
    """Random local segments yield an address, another probe or a verdict.
    Exhaust direct inner coin paths and compare to the rounded outer chain.
    """
    # Four active labels. Probing the source bit at the current label changes
    # the probabilities, next address and polarity. No tape answer is cached.
    rows = {}
    for j, answer in product(range(4), range(2)):
        hits = Counter()
        for a, b, z, v, w in product(range(2), repeat=5):
            if a and z:
                dest = 4+(answer ^ (b & v))
            else:
                dest = (j+1+answer+2*b+(v & w)) % 4
            hits[dest] += 1
        rows[j, answer] = tuple(hits[k] for k in range(6))
    length = 8
    q = 19
    base = 1 << q

    def solve(x, rounded):
        state = [1, 0, 0, 0, 0, 0]
        for _ in range(length):
            den = base if rounded else 32
            after = [0]*4+[den*state[4], den*state[5]]
            for j in range(4):
                row = rows[j, (x >> j) & 1]
                if rounded:
                    # Stress lower endpoint of the probability estimator.
                    row = [max(0, p*(base//32)-2) for p in row]
                    row[4] += base-sum(row)
                for k in range(6):
                    after[k] += state[j]*row[k]
            state = after
        assert sum(state) == den**length
        return Fraction(state[5], den**length)

    errors = []
    for x in range(16):
        exact, lower = solve(x, False), solve(x, True)
        # Separate backward calculation without occupancy propagation.
        scores = [0]*5+[1]
        for _ in range(length):
            scores = [sum(p*y for p, y in zip(rows[j, (x >> j) & 1], scores))
                      for j in range(4)] + [0, 32*scores[5]]
        assert exact == Fraction(scores[0], 32**length)
        errors.append(exact-lower)
    bound = Fraction(2*length*6, base)
    assert 0 <= min(errors) <= max(errors) <= bound
    rare = Fraction(1, 2) + Fraction(1, 4096)
    assert int(rare*256) == 128 and int(rare*65536) > 32768
    return dict(inputs=16, segments=length, precision=q, error_bound=str(bound),
                max_loss=str(max(errors)), coarse_tie=True, fine_positive=True)


def evidence_word():
    """Same group lookup for all variables and key values."""
    states = {G.id_elem: ()}
    for _ in range(13):
        states = {G.step_lr(p, b)[0]: path+(b,) for p, path in states.items()
                  for b in (0, 1)}
    assert len(states) == 120
    inv = [row.index(0) for row in G.mul]

    def mul(*ps):
        a = 0
        for p in ps:
            a = G.mul[a][p]
        return a
    cycles = [p for p in range(1, 120) if mul(p, p, p, p, p) == 0]
    comm = {}
    for a, b in product(cycles, repeat=2):
        comm.setdefault(mul(a, b, inv[a], inv[b]), (a, b))
    assert len(cycles) == 24 and set(cycles) <= set(comm)
    tau = G.gL0
    assert tau == 33
    conj = {g: next(p for p in range(120) if mul(p, tau, inv[p]) == g)
            for g in cycles}

    def row(m, x, key, on, commute=False):
        def rec(lo, size, target):
            if size == 1:
                k, bit = (key >> lo) & 1, (x >> lo) & 1
                p = conj[target if k else inv[target]]
                return (states[p]+states[tau if bit else 0]+states[inv[p]]+
                        states[0 if k else target])
            h = size//2
            a, b = comm[target]
            return (rec(lo, h, a)+rec(lo+h, h, b)+rec(lo, h, inv[a])+
                    rec(lo+h, h, inv[b]))
        a, b = comm[tau]
        control = (a if commute else b) if on else 0
        return rec(0, m, a)+states[control]+rec(0, m, inv[a])+states[inv[control]]

    rng = Random(260227)
    data = []
    for m in (1, 2, 4, 8, 16):
        n = 1 << m
        if m <= 4:
            cases = list(product(range(n), repeat=2))
        else:
            cases = []
            for _ in range(24):
                k = rng.randrange(n)
                cases.extend(((k, k), (k ^ rng.randrange(1, n), k)))
        checks = hits = 0
        for x, key in cases:
            for on, commute in ((False, False), (True, False), (True, True)):
                inp = row(m, x, key, on, commute)
                assert len(inp) == 104*m*m+26
                q, tape = core.oracle_balanced_s5_pingpong(inp, 1)
                expected = tau if on and not commute and x == key else 0
                assert q == expected and (q & 1) == bool(expected)
                hits += q & 1
                checks += 1
        data.append(dict(m=m, width=len(inp), tests=checks, positives=hits))
    return dict(cycles=len(cycles), words=len(states), checks=data)


def trade_check():
    # The early transcript fixes b bits. Choose 2^r candidates sharing a
    # random middle substring, leaving the last r bits for the true row.
    count = probes = 0
    for m in range(1, 9):
        for b in range(m+1):
            for r in range(m-b+1):
                size = 1 << (m-b-r)
                for x in range(1 << m):
                    # For the sign of *any* table, the x position is covered
                    # only by the one block containing x. Abstain elsewhere.
                    match = 0
                    for mid in range(size):
                        start = ((x >> (m-b)) * size + mid) << r
                        match += start <= x < start + (1 << r)
                        probes += 1 << r
                    assert match == 1 and Fraction(match, size) == Fraction(1 << (b+r), 1 << m)
                    count += 1
    return dict(budgets=sum((m+1)*(m+2)//2 for m in range(1, 9)),
                cases=count, covered_trial_positions=probes)


def advance(ctl, a, b, t, w):
    q, h0, h1, d0, d1, rev = ctl
    q, u = G.step_lr(q, a ^ b)
    q, v = G.step_rl(q, b ^ u)
    pos, ds = [h0, h1], [d0, d1]
    for j, new in enumerate((u, v)):
        turn = (q & 7) == 3 if j == 0 else (q >> 2 & 7) == 5
        if turn and t % max(2, w//2) == j:
            ds[j] *= -1
            rev += 1
        step = ds[j] if new == ((q >> j) & 1) else 0
        if not 0 <= pos[j]+step < w:
            ds[j] *= -1
            rev += 1
            step = ds[j]
        pos[j] += step
    return (q, *pos, *ds, rev), u, v


def bundle(ctl, pair, t, w):
    """Bundle tiny answers in one pass for finite checks only."""
    state, u, v = advance(ctl, pair & 1, pair >> 1, t, w)
    q, x, y, dx, dy, r = state
    b = w.bit_length()
    return (pair | u << 2 | v << 3 | q << 4 | x << 11 | y << (11+b)
            | (dx == 1) << (11+2*b) | (dy == 1) << (12+2*b) | r << (13+2*b))


def decode(word, w):
    b = w.bit_length()
    mask = (1 << b)-1
    return (word >> 4 & 127, word >> 11 & mask, word >> (11+b) & mask,
            2*(word >> (11+2*b) & 1)-1, 2*(word >> (12+2*b) & 1)-1, word >> (13+2*b))


def majority(values):
    total = sum(weight for _, weight in values)
    bits = max(v for v, _ in values).bit_length()
    return sum((2*sum(weight for v, weight in values if v >> j & 1) > total) << j
               for j in range(bits))


def tag(bank, i):
    return (bank & 3) ^ (3 if bank & 4 else 0) ^ (i % 4)


def trial(rows, seed, p, c):
    bank = [seed]
    shifts = (0, p, p >> 1, p ^ (p >> 1))
    ctrl = [(G.id_elem, 0, 1, 1, -1, 0)]

    def bit(i, j, slot, depth):
        for k in range(i-1, -1, -1):
            if ctrl[k][1+j] == slot:
                return ask(k, depth) >> (2+j) & 1
        c["input_reads"] += 1
        return rows[j][slot]

    def ask(i, depth):
        c["peak_depth"] = max(depth, c["peak_depth"])
        ballots = []
        for shift in shifts:
            bank[0] ^= shift
            v = tag(bank[0], i)
            answer = bundle(ctrl[i], v, i, 2)
            pair = 0
            for j in (0, 1):
                pair |= bit(i, j, ctrl[i][1+j], depth+1) << j
            # Exact integration of fresh parity coins. Mismatch factor 1/4.
            ballots.append((answer, 4**(2-(v ^ pair).bit_count())))
            bank[0] ^= shift
            c["ballots"] += 1
        return majority(ballots)

    for t in range(4):
        guess = ask(t, 1)
        pair = sum(bit(t, j, ctrl[t][1+j], 1) << j for j in (0, 1))
        assert bank[0] == seed
        if guess != bundle(ctrl[t], pair, t, 2):
            return None
        ctrl.append(decode(guess, 2))
    out = [tuple(bit(4, j, slot, 1) for slot in range(2)) for j in range(2)]
    assert bank[0] == seed
    return ctrl[-1][0], *out, ctrl[-1][-1]


def nested():
    c = Counter()
    for x in product((0, 1), repeat=4):
        rows = (x[:2], x[2:])
        expected = core.oracle_coupled_2tape_nonoblivious(*rows, 4)
        possible = False
        for seed in range(8):
            for p in (0, 1, 4):
                got = trial(rows, seed, p, c)
                if got is not None:
                    assert got == expected
                    possible |= p == 0
                    c["accepted_key_" + str(p)] += 1
                    break
                c["rejected_key_" + str(p)] += 1
            else:
                raise AssertionError("full set of shifts failed")
            c["exact"] += 1
            # Omit the return of the last nonzero shift of the full set.
            bad = seed
            for delta in (0, 4, 2, 6):
                bad ^= delta
                if delta != 6:
                    bad ^= delta
            assert bad != seed
            c["missed_undo"] += 1
        c["inputs_without_perfect_tag"] += not possible
    # The last loop searched in an order that always tries the single tag first.
    assert c["inputs_without_perfect_tag"] and c["peak_depth"] > 1
    return dict(c)


def local_vote(x, m, func, count):
    bank = count["votes"] % (1 << m)
    before = bank
    ballots = []
    for delta in range(1 << m):
        bank ^= delta
        value = func(bank)
        weight = (4*m)**(m-(bank ^ x).bit_count())
        ballots.append((value, weight))
        bank ^= delta
    assert bank == before
    count["votes"] += 1
    count["virtual_evaluations"] += len(ballots)
    return majority(ballots)


def families():
    c = Counter()

    def check(k, w, rng):
        def row():
            return tuple(rng.randint(0, 1) for _ in range(w))
        if k == 0:
            xs = row()
            q, data = 0, list(xs)
            for t in range(w):
                rule = G.step_rl if t & 1 else G.step_lr
                for i in range(w):
                    h = w-1-i if t & 1 else i

                    def evaluate(v):
                        perm, bit = rule(q, v)
                        return 2*perm+bit
                    q, data[h] = divmod(local_vote(data[h], 1, evaluate, c), 2)
            assert (q, tuple(data)) == core.oracle_balanced_s5_pingpong(xs, w)
        elif k == 1:
            xs = tuple(rng.randint(0, 7) for _ in range(8))
            data = xs
            for t in range(1, w+1):
                def node(i):
                    pair = data[2*i % 8]+8*data[(2*i+1) % 8]
                    return local_vote(pair, 6, lambda v:
                                      core._tree_node_fn(t, i, v & 7, v >> 3, 3), c)
                data = tuple(node(i) for i in range(8))
            assert data[0] == core.oracle_tall_skinny_treeeval(xs, w, 3)
        else:
            xs, ys = row(), row()
            a, b = list(xs), list(ys)
            ctl = (0, 0, w-1, 1, -1, 0)
            for t in range(w*w):
                i, j = ctl[1:3]
                word = local_vote(a[i]+2*b[j], 2, lambda v: bundle(ctl, v, t, w), c)
                a[i], b[j] = word >> 2 & 1, word >> 3 & 1
                ctl = decode(word, w)
            assert (ctl[0], tuple(a), tuple(b), ctl[-1]) == (
                core.oracle_coupled_2tape_nonoblivious(xs, ys, w*w))

    fresh = Random(260226)
    for k in range(3):
        rng = Random(20261207+k)
        for w in (8, 16, 32, 64, 128)[:5-int(k == 2)]:
            for _ in range(2):
                check(k, w, rng)
                c["registered"] += 1
        for w in (13, 23, 39):
            check(k, w, fresh)
            c["fresh"] += 1
    return dict(c)


def main():
    if not __debug__:
        raise SystemExit("assertions required")
    raw = (ROOT/"GLOBAL_VOTES.md").read_bytes()
    assert sha256(raw.split(b"\n## Result\n")[0].rstrip()+b"\n").hexdigest() == PLAN
    result = dict(plan=PLAN, oracle=sha256(Path(core.__file__).read_bytes()).hexdigest(),
                  source=sha256(Path(__file__).read_bytes()).hexdigest(),
                  preflight=initial_control(), truth=table_check(), stochastic=markov_check(),
                  blind=trade_check(), nested=nested(), physical=evidence_word(),
                  rolling_substitutions=families())
    text = json.dumps(result, sort_keys=True, indent=2)+"\n"
    file = ROOT / "global_votes.json"
    if sys.argv[1:] == ["--check"]:
        assert file.read_text(encoding="ascii") == text
        print("Exact replay", result["nested"]["exact"], "nested,",
              result["rolling_substitutions"]["registered"], "+",
              result["rolling_substitutions"]["fresh"], "local")
    elif sys.argv[1:] == ["--write"]:
        with file.open("x", encoding="ascii") as f:
            f.write(text)
    elif len(sys.argv) == 1:
        print(text, end="")
    else:
        raise SystemExit("usage: global_votes.py [--write | --check]")


if __name__ == "__main__":
    main()
