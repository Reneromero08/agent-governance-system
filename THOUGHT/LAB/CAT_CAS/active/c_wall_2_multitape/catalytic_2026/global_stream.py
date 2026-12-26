"""Finite audits of one-way tape checking, including the signed weights.

FRAME: bridge
CARRIER: catalytic_tape
MOONSHOT_BRANCH: global_stream
CORE_TARGET: deterministic multitape and all immutable families
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact algebraic controls, materialized logs for independent comparisons
Research-Gate: diagnostic single-pass filters and their transfer limits
CONSTRUCTION INPUTS: source rules, initial rows, proposed records and private coins
VERIFICATION INPUTS: exact posterior counts, polynomial identities and core oracles
REPRO: python3 -B -W error global_stream.py --check
"""
from collections import Counter
from fractions import Fraction as F
from hashlib import sha256
from itertools import product
import json
from math import isqrt
from pathlib import Path
from random import Random
import sys

ROOT = Path(__file__).resolve().parent
PLAN = "1724d63d5d0ca849a14b89e39c74e08b5b37a51660624fad5ed576320e02107d"
sys.path.insert(0, str(ROOT.parent / "moonshot_core"))
import core_wall2_harness as core

G = core.S5


def evaluate(coef, z):
    v = 0
    for c in reversed(coef):
        v = v*z+c
    return v


def weights(n, b, label):
    # Expand for the audit only. The space proof evaluates one coefficient at a time.
    degree = min(n, 1 + isqrt((b+5)**2*n-1)//2)
    c, old = [1], []
    for j in range(degree):
        if degree == n:
            a, m, back = -j, 1, 0
        else:
            k = 1 if j == 0 else 2
            a, m, back = -k*(n-1), 2*k, (n-1)**2
        v = [0]*(len(c)+1)
        for i, x in enumerate(c):
            v[i] += a*x
            v[i+1] += m*x
        for i, x in enumerate(old):
            v[i] -= back*x
        old, c = c, v
    scale = degree.bit_length() + max((abs(v) << (label*j)).bit_length()
                                       for j, v in enumerate(c))
    good = evaluate(c, n)
    assert good > 0 and good < 1 << scale
    return c, scale, good


def labels(log, block):
    # Used as a reference and for integrating out the range guesses.
    return [(j, tuple((min(pos), max(pos)) for pos in
                      ([record[h][0] for record in log[t:t+block]]
                       for h in range(len(log[0])))))
            for j, t in enumerate(range(0, len(log), block))]


def streamed(init, records, block, requested, alpha, prime, route=True, indexed=True):
    """One forward scan. Records give per-head (position, claimed read, write).
    requested contains trial (block, intervals) labels, including repeats.
    Return 'accepted by this sample', before the coefficient and sign coin.
    """
    width = max(map(len, init))
    tapes = len(init)
    samples = set(requested)

    def power(j, h, x):
        return pow(alpha, ((j if indexed else 0)*tapes+h)*width+x, prime)

    value = 0
    for j, spans in samples:
        for h, (lo, hi) in enumerate(spans):
            if not 0 <= lo <= hi < len(init[h]):
                return False
            for x in range(lo, hi+1):
                value += init[h][x]*power(j, h, x)
                value %= prime
    last_pos = [None]*tapes
    j = -1
    if any(k < 0 for k, _ in samples):
        return False
    for t, step in enumerate(records):
        if t % block == 0:
            if route and any(k == j and sp != tuple(bounds) for k, sp in samples):
                return False
            j += 1
            bounds = [(width, -1)]*tapes
            local = {}
        for h, (x, r, w) in enumerate(step):
            if not 0 <= x < len(init[h]) or (
                    last_pos[h] is not None and abs(x-last_pos[h]) > 1):
                return False
            last_pos[h] = x
            lo, hi = bounds[h]
            bounds[h] = min(lo, x), max(hi, x)
            first = (h, x) not in local
            if not first and local[h, x] != r:
                return False
            local[h, x] = w
            for k, spans in samples:
                if k < j or not spans[h][0] <= x <= spans[h][1]:
                    continue
                delta = w-r if k > j else -r if first else 0
                value = (value + delta*power(k, h, x)) % prime
    if route and any(k > j or k < 0 or (k == j and sp != tuple(bounds))
                     for k, sp in samples):
        return False
    return value == 0


def reference(init, log, block):
    """Materialized direct and additive tapes are independent verification data."""
    raw, delta = [list(row) for row in init], [list(row) for row in init]
    mismatch, bad, internal = 0, set(), False
    for t, step in enumerate(log):
        if t % block == 0:
            seen = set()
        for h, (x, r, w) in enumerate(step):
            wrong = raw[h][x] != r
            mismatch += int(wrong)
            if (h, x) in seen:
                internal |= wrong
            elif delta[h][x] != r:
                bad.add(t//block)
            raw[h][x] = w
            delta[h][x] += w-r
            seen.add((h, x))
    assert (mismatch == 0) == (not internal and not bad)
    return mismatch, internal, bad, tuple(map(tuple, raw))


def gadget(n, offset, x, k, flip):
    # x is in return order. Future queries see its prefix only.
    out = [((offset+i, 0, bit),) for i, bit in enumerate(reversed(x))]
    r = offset+n
    out.append(((r, 0, 0),))
    out.extend(((r-i, x[i-1] ^ int(flip and i == k), 0),) for i in range(1, k+1))
    out.extend(((r-i, 0, 0),) for i in reversed(range(1, k)))
    out.extend([((r, 0, 0),)]*(2*(n-k)+1))
    assert len(out) == 3*n+1
    return out


def segments():
    count = Counter()
    for q in (1, 2):
        for n in range(1, 6 if q == 1 else 4):
            options = list(product(product((0, 1), repeat=n), range(1, n+1), (0, 1)))
            init = ((0,)*(q*(n+1)),)
            for path in product(options, repeat=q):
                log = sum((gadget(n, i*(n+1), *row) for i, row in enumerate(path)), [])
                errors = sum(item[-1] for item in path)
                assert reference(init, log, n)[0] == errors
                probes = labels(log, n)
                # At alpha=2 a +/-1 discrepancy at a lone highest power dominates.
                # Use a large prime and small positions to avoid modular wrap.
                assert len(probes)*len(init[0]) < 61
                assert streamed(init, iter(log), n, probes, 2, 2**61-1) == (not errors)
                count[f"q{q}_errors{errors}"] += 1
                count["visits"] += len(log)
                # Uniformly guess the return lengths. Compare only the selected bit.
                # For each incoming loan rerank the guesses and invert the change.
                total = n**q
                for seed in range(4):
                    hits = 0
                    for u in range(total):
                        bank = (seed+u) % 4
                        guess = (u+(bank-u) % 4) % total
                        accept = True
                        for i in range(q):
                            k = guess % n + 1
                            guess //= n
                            # The kth claim is the last return read iff the
                            # next move is right there, after k left moves.
                            off = i*(3*n+1)
                            saved = log[off+n-k][0][2]
                            low = min(rec[0][0] for rec in log[off+n:off+3*n+1])
                            accept &= (low == i*(n+1)+n-k and log[off+n+k][0][1] == saved)
                        hits += int(accept)
                        bank = (bank-u) % 4
                        assert bank == seed
                        count["restored_trials"] += 1
                    assert hits == int(not errors)
    return dict(count)


def posterior():
    # A small, noisy, history-dependent one-way verifier. For a given prior owner
    # state guess an index, transmit that bit (possibly flipped), continue iff
    # guess and query agree and reported bit matches the message.
    info = []
    for n in (2, 3):
        totals = [F(0)]*3
        direct = [F(0)]*2
        mass = F(0)
        likely = [F(0), F(0)]
        for prior in (0, 1):
            def step(state):
                for x in product((0, 1), repeat=n):
                    for u, j in product(range(n), repeat=2):
                        g = (u+state) % n
                        # Depend on the past in the accuracy too.
                        for error in (0, 1):
                            noise = F(1+state, 16)
                            p = (noise if error else 1-noise) / (2**n*n*n)
                            yield x, g, x[g] ^ error, j, p

            def walk(state, i, p, ratios, post):
                nonlocal mass
                if i == 2:
                    mass += p
                    for l in range(2):
                        likely[l] += p*(post[l] > F(2, 3))
                        totals[l+1] += p*ratios[l]
                    return
                for x, g, msg, j, weight in step(state):
                    if g == j and msg == x[j]:
                        confidence = 1-F(1+state, 16)
                        walk(msg, i+1, p*weight, ratios+[(1-confidence)/confidence],
                             post+[confidence])

            walk(prior, 0, F(1, 2), [], [])
            for alt in range(3):
                d = {prior: F(1, 2)}
                for i in (1, 2):
                    nxt = Counter()
                    for state, prob in d.items():
                        for x, g, msg, j, weight in step(state):
                            if g == j and msg == (x[j] ^ int(i == alt)):
                                nxt[msg] += prob*weight
                    d = nxt
                totals[0] += sum(d.values()) if alt == 0 else 0
                if alt:
                    direct[alt-1] += sum(d.values())
        assert mass == totals[0] and totals[1:] == direct and max(direct)*4 <= mass
        assert all(2*v >= mass for v in likely)
        info.append(dict(n=n, valid=str(mass), flipped=list(map(str, direct)),
                         likelihood_ratios=[str(x/mass) for x in direct]))
    return info


def algebra():
    result = []
    for n in (1, 2, 3, 4, 8, 13, 16, 32, 63, 128, 257):
        for b in (0, 2, 5):
            c, scale, good = weights(n, b, 3*n.bit_length())
            worst = max(abs(evaluate(c, k)) for k in range(n))
            assert (worst << (b+4)) <= good
            assert good > ((1 << b)-1)*worst
            assert min(c) <= 0 and max(c) > 0
            result.append(dict(blocks=n, b=b, degree=len(c)-1, scale=scale,
                               good_bits=good.bit_length(), bad_bits=worst.bit_length(),
                               guard_bits=(good//worst).bit_length()-1 if worst else "exact"))
    return result


def dyadic_control():
    # Large-b proof variant. Evaluate by the defining recurrence, without floats.
    checks = []
    for n, b in ((16, 1), (31, 2), (64, 7), (257, 13), (1024, 2)):
        h = b+1
        scales = []
        t = h
        while t < n:
            scales.append((t, 1+isqrt((16*h*h*n-1)//t)))
            t *= 2

        def value(z):
            v = 1
            for i in range(1, h):
                v *= z-n+i
            for t, d in scales:
                base = 2*z-(n-t)
                a, c = 1, base
                for _ in range(1, d):
                    a, c = c, 2*base*c-(n-t)**2*a
                v *= c
            return v
        good = value(n)
        worst = max(abs(value(z)) for z in range(n))
        assert good > 0 and (worst << (b+4)) <= good
        checks.append(dict(blocks=n, b=b, degree=h-1+sum(d for _, d in scales),
                           good_bits=good.bit_length(), bad_bits=worst.bit_length()))
    return checks


def sample_control():
    count = Counter()
    for n in (1, 2, 3, 4):
        # Self-loops with zero increment. The wrong-read set is arbitrary.
        init = ((0,),)
        for bits in product((0, 1), repeat=n):
            log = [((0, x, x),) for x in bits]
            trial = labels(log, 1)
            label = (n-1).bit_length()+2
            coef, scale, good = weights(n, 2, label)
            score = 0
            chance = F(0)
            for j, c in enumerate(coef):
                passes = 0
                for sample in product(trial, repeat=j):
                    answer = streamed(init, iter(log), 1, sample, 2, 257)
                    assert answer == all(not bits[k] for k, _ in sample)
                    passes += answer
                    count["ordered_draws"] += 1
                assert passes == (n-sum(bits))**j
                score += c*passes
                # Integrate the uniform degree, coefficient coin and padded labels.
                degbits = (len(coef)-1).bit_length()
                coin = F(abs(c) << (label*j), 1 << (scale-degbits))
                assert 0 <= coin <= 1
                chance += (1 if c >= 0 else -1)*coin*F(passes, 1 << (degbits+j*label))
            assert chance == F(score, 1 << scale)
            assert score == good*int(not any(bits))
            count["words"] += 1
    # Same position, opposite discrepancies at epochs 0 and 2.
    bad = [((0, 1, 1),), ((0, 0, 1),), ((0, 0, 1),)]
    trials = labels(bad, 1)
    assert not streamed(init, iter(bad), 1, trials, 2, 257)
    assert streamed(init, iter(bad), 1, trials, 2, 257, indexed=False)
    roots = [x for x in range(257) if streamed(init, iter(bad), 1, trials, x, 257)]
    assert roots == [1, 256]
    # A fictional interval skips a bad read. It cannot pass the route check.
    fake = [(0, ((1, 1),))]
    assert not streamed(((0, 0),), iter(bad), 1, fake, 2, 257)
    assert streamed(((0, 0),), iter(bad), 1, fake, 2, 257, route=False)
    # For each verdict, two valid logs among eight have that verdict.
    # The six bad logs vote the opposite way. No selection by raw majority.
    for sign in (1, -1):
        public = (0 if sign == -1 else 1)
        votes = []
        for mask, m in product(range(2), range(4)):
            # A blind mask can be arbitrary, the public bit must be copied faithfully.
            # The machine writes it and reads it back on the following tick.
            word = [((0, 0, public), (0, 0, mask)),
                    ((0, public ^ int(m != 0), 0), (0, mask, 0))]
            _, internal, wrong, _ = reference(((0,), (0,)), word, 1)
            assert not internal
            c, _, good = weights(2, 2, 5)
            v = 2*word[1][0][1]-1
            votes.append((v, v*evaluate(c, 2-len(wrong))))
        assert sum(v[0] for v in votes)*sign < 0
        assert sum(v[1] for v in votes)*sign == 2*good
    return dict(count, collision_mod257=roots, incorrect_without_index=True,
                incorrect_without_range=True, minority_verdicts=2)


def coupled(initial, steps, coins=None):
    # If coins are specified, propose reads online using the previous head and extrema.
    # The full rows below are only a comparison oracle or a terminal audit.
    width = len(initial[0])
    data = list(map(list, initial))
    q, rev, log, loss = 0, 0, [], 0
    heads, direction = [0, width-1], [1, -1]
    lo, hi, last, prev = heads.copy(), heads.copy(), [-1]*2, [None]*2
    for t in range(steps):
        read = []
        for i, h in enumerate(heads):
            if h == last[i]:
                v = prev[i]
            elif t == 0 or h < lo[i] or h > hi[i]:
                v = initial[i][h]
            else:
                v = data[i][h] if coins is None else (coins >> (2*t+i)) & 1
                loss += 1
            read.append(v)
            lo[i], hi[i] = min(lo[i], h), max(hi[i], h)
        q, a = G.step_lr(q, read[0] ^ read[1])
        q, b = G.step_rl(q, read[1] ^ a)
        prev = (a, b)
        log.append(tuple(zip(heads, read, prev)))
        last = heads.copy()
        for i, h in enumerate(last):
            u = prev[i]
            data[i][h] = u
            if t % max(2, width//2) == i and (
                    (q & 7) == 3 if i == 0 else ((q >> 2) & 7) == 5):
                direction[i] *= -1
                rev += 1
            if u == ((q >> i) & 1):
                if not 0 <= h+direction[i] < width:
                    direction[i] *= -1
                    rev += 1
                heads[i] += direction[i]
    return log, (q, *map(tuple, data), rev), loss


def tiny():
    c = Counter()
    for row in product((0, 1), repeat=4):
        init = row[:2], row[2:]
        target = core.oracle_coupled_2tape_nonoblivious(*init, 4)
        truth, ans, loss = coupled(init, 4)
        assert ans == target
        expected = 2*(ans[0] & 1)-1
        c["yes_inputs"] += ans[0] & 1
        c["inputs"] += 1
        coef, _, good = weights(2, loss, 6)
        raw = signed = hits = 0
        for coins in range(256):
            log, out, _ = coupled(init, 4, coins)
            error, internal, bad, end = reference(init, log, 2)
            assert end == out[1:3]
            assert (log == truth) == (error == 0)
            if not error:
                assert out == target
                hits += 1
            vote = 2*(out[0] & 1)-1
            raw += vote
            signed += 0 if internal else vote*evaluate(coef, 2-len(bad))
            c["paths"] += 1
        assert hits == 256 >> loss
        c["valid_paths"] += hits
        c["raw_wrong_or_tie"] += int(raw*expected <= 0)
        assert signed == hits*good*expected
        c["correct_signed"] += 1
    return dict(c)


def fixture(which, w, rng):
    def row():
        return tuple(rng.randint(0, 1) for _ in range(w))
    log = []
    if which == 0:
        init = (row(),)
        data = list(init[0])
        q = 0
        for k in range(w):
            motion = range(w) if k % 2 == 0 else reversed(range(w))
            for i in motion:
                v = data[i]
                q, data[i] = (G.step_lr if k % 2 == 0 else G.step_rl)(q, v)
                log.append(((i, v, data[i]),))
        assert (q, tuple(data)) == core.oracle_balanced_s5_pingpong(init[0], w)
        end = (tuple(data),)
        loss = (w-1)**2
    elif which == 1:
        data = tuple(rng.randrange(8) for _ in range(8))
        init = tuple((v,) for v in data)
        for t in range(1, w+1):
            nxt = tuple(core._tree_node_fn(t, i, data[2*i % 8], data[(2*i+1) % 8], 3)
                        for i in range(8))
            log.append(tuple((0, x, y) for x, y in zip(data, nxt)))
            data = nxt
        assert data[0] == core.oracle_tall_skinny_treeeval(tuple(x[0] for x in init), w, 3)
        end = tuple((v,) for v in data)
        loss = 0
    else:
        init = row(), row()
        log, answer, loss = coupled(init, w*w)
        assert answer == core.oracle_coupled_2tape_nonoblivious(*init, w*w)
        end = answer[1:3]
    seen, heads, guesses = set(), [-1]*len(init), 0
    for step in log:
        for h, (x, _, _) in enumerate(step):
            guesses += int((h, x) in seen and x != heads[h])
            heads[h] = x
            seen.add((h, x))
    assert loss == guesses
    return init, log, end, loss


def core_checks():
    c = Counter()
    measures = []
    prime = 2**61-1

    def run(which, w, rng, kind):
        init, log, end, loss = fixture(which, w, rng)
        block = 1
        while block**3 < len(log):
            block += 1
        labels_true = labels(log, block)
        n = len(labels_true)
        assert reference(init, log, block) == (0, False, set(), end)
        # Pick ordered labels deterministically for the physical spot check.
        trial = labels_true[::max(1, isqrt(n))]
        assert streamed(init, iter(log), block, trial, 3, prime)
        # Corrupt a first read at the middle block. Direct recomputation checks
        # every claim. The streaming test requests that particular block only.
        t = (n//2)*block
        broken = log.copy()
        x, r, wri = log[t][0]
        broken[t] = ((x, r ^ 1, wri), *log[t][1:])
        errors, internal, bad, _ = reference(init, broken, block)
        assert errors == 1 and not internal and n//2 in bad
        assert not streamed(init, iter(broken), block, [labels_true[n//2]], 3, prime)
        label_bits = (n-1).bit_length()+sum(2*(len(row)-1).bit_length() for row in init)
        coef, scale, good = weights(n, 2, label_bits)
        assert (abs(evaluate(coef, n-len(bad))) << 6) <= good
        c[kind] += 1
        c["bad_rejected_with_targeted_draw"] += 1
        c["ticks"] += len(log)
        c["head_records"] += len(init)*len(log)
        measures.append(dict(family=("balanced", "tree", "coupled")[which], size=w,
                             length=len(log), B=block, blocks=n, degree_b2=len(coef)-1,
                             precision_b2=scale-good.bit_length()+1, true_loss=loss))

    fresh = Random(260228)
    for k in range(3):
        rng = Random(20261207+k)
        for w in (8, 16, 32, 64, 128)[:5-int(k == 2)]:
            for _ in range(2):
                run(k, w, rng, "registered")
        for w in (15, 25, 41):
            run(k, w, fresh, "fresh")
    return dict(c, data=measures)


def main():
    if not __debug__:
        raise SystemExit("assertions required")
    raw = (ROOT/"GLOBAL_STREAM.md").read_bytes()
    assert sha256(raw.split(b"\n## Result\n")[0].rstrip()+b"\n").hexdigest() == PLAN
    receipt = dict(plan=PLAN, oracle=sha256(Path(core.__file__).read_bytes()).hexdigest(),
                   source=sha256(Path(__file__).read_bytes()).hexdigest(), tiny=tiny(),
                   segments=segments(), posterior=posterior(), polynomial=algebra(),
                   draws=sample_control(), dyadic=dyadic_control(), core=core_checks())
    text = json.dumps(receipt, sort_keys=True, indent=2)+"\n"
    f = ROOT/"global_stream.json"
    if sys.argv[1:] == ["--check"]:
        assert f.read_text("ascii") == text
    elif sys.argv[1:] == ["--write"]:
        with f.open("x", encoding="ascii") as out:
            out.write(text)
    else:
        raise SystemExit("choose --check or --write")
    print("Exact replay", receipt["tiny"], receipt["draws"]["ordered_draws"], "draws,",
          receipt["core"]["registered"], "+", receipt["core"]["fresh"], "core cases")


if __name__ == "__main__":
    main()
