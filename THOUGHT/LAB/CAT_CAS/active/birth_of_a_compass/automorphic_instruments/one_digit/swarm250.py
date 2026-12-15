"""Score frozen trust tests against hidden faults and cancellation controls.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh swarm250.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose complementary observations before receiving replies
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite observer design over simulated interventions
OFF-FRAME: detect violations in anonymous one-bit observations
"""

from collections import Counter, defaultdict
from itertools import product
from random import Random

from bound235 import pins, load
from learn246 import projected
from peel227 import digest, encoded, lock, mode, need, save
from proof250 import check
from reader249 import Reader, ring
from reader250 import Compass
from swarm249 import DIRECTIONS, OLD, fires, reference

FILES = ("PLAN250.md", "reader250.py", "proof250.py", "reader249.py", "swarm249.py", "swarm249.json",
         "learn247.py", "learned247.json", "grade247.py", "grade247.json",
         "learn246.py", "grade246.py", "swarm248.py", "screen242.py", "inspect240.py")
A = (1, 2, 4)
N = (1 << 11)-1
H = range(1, N+1)
BIT = [0] + [1 << j for j in range(N)]
FULL = (1 << N)-1
EVEN = sum(BIT[h] for h in H if h.bit_count() % 2 == 0)
EDGES = [(x, x ^ (1 << j)) for x in H for j in range(11) if not x >> j & 1]


def provenance():
    old = load("swarm249.json")
    need(pins(*old["inputs"]) == old["inputs"], "Study 249 drift")
    rows, late, meta = reference()
    need(meta == old["meta"] and len(rows) == 62 and sum(late.values()) == 610,
         "Changed 76-level reference")
    need(len(EDGES) == len(set(EDGES)) == 11253 and all(0 < x < y <= N for x, y in EDGES),
         "Wrong edge catalogue")
    order = meta["addresses"] + meta["spares"]
    physical = {}
    for a, h in product(A, H):
        code = a | h << 3
        raw = sum(1 << x for j, x in enumerate(order) if code >> j & 1)
        need(projected(raw, order) == code, "Bad address transport")
        physical[a, h] = raw
    need(len(set(physical.values())) == 3*N, "Mask alias")
    return rows, meta, physical


def trial(c, law=None, flip=None, audit=False):
    # The teacher uses raw calibrated bits, never the reader's hypothesis sets.
    # Each flip maps a (row, button) pair to a packed set of spare patterns.
    paid, answers = {}, {}
    if flip is None:
        flip = {}
    rows = c.rows
    b, q, trigger = law if law else (0, 0, 0)

    def read(i, a, masks):
        key = (i, a)
        need(key not in paid or not masks & paid[key], "Duplicate charge")
        need(i in rows and a in A and 0 < masks <= FULL, "Bad request")
        f = rows[i]
        raw = masks if f[a] else 0
        if a == b and f[q] != f[a]:
            raw ^= masks & trigger
        raw ^= masks & flip.get(key, 0)
        paid[key] = paid.get(key, 0) | masks
        answers[key] = answers.get(key, 0) | raw
        return raw

    result = c.run(read)
    need(result["calls"] == sum(w.bit_count() for w in paid.values()), "Bill mismatch")
    if result["status"] == "reject":
        a, h, i, x, j, y = result["witness"]
        need(i != j and rows[i] == rows[j] and x != y, "No stability conflict")
        for k, value in ((i, x), (j, y)):
            need(paid[k, a] & BIT[h] and value == bool(answers[k, a] & BIT[h]),
                 "Unpaid conflict")
    else:
        need(result["status"] == "pass", "Ambiguous result")
    if audit:
        record = {key: (m, answers[key]) for key, m in paid.items()}
        result["audit"] = check(rows, record)
        validate(rows, record, result["audit"])
    return result, paid


def clean_log(c):
    out, paid = trial(c)
    need(out.get("law") is None and out["status"] == "pass"
         and out["calls"] == c.clean_cost, "Clean alarm")
    return paid


def stable(c):
    # The decisions use activation sets as complete bit words, or select
    # one firing site to identify q. Include every singleton and old gate.
    rng = Random(250)
    masks = [sum(BIT[h] for h in H if fires(g, h)) for g in OLD]
    masks += [BIT[h] for h in H]
    masks += [EVEN, FULL ^ EVEN, FULL] + [rng.getrandbits(N) for _ in range(64)]
    need(len(masks) == len(set(masks)) and all(masks), "Stable aliases")
    counts = Counter()
    worst = None
    for a, q in DIRECTIONS:
        for word in masks:
            law = a, q, word
            result, _ = trial(c, law, audit=(word.bit_count() != 1))
            if "audit" in result:
                need(result["audit"]["compatible"], "Audit false alarm")
            need(result["status"] == "pass", "False alarm")
            if c.scope != "trust":
                need(result["law"] == law, "Stable recovery failure")
            if not worst or result["calls"] > worst["calls"]:
                worst = dict(a=a, q=q, first=(word & -word).bit_length(), calls=result["calls"])
            counts[result["calls"]] += 1
    return dict(nonempty=sum(counts.values()), rejected=0, histogram=dict(counts),
                worst=worst, diagnosed=c.scope != "trust")


def rare_test(c, physical):
    need(c.rare == (1, (256, 264)), "Reader did not find old vulnerability")
    counts = Counter()
    example = None
    for i, h in product((256, 264), H):
        for name, background in (("clean", None), ("masked", (1, 0, BIT[h]))):
            result, _ = trial(c, background, {(i, 1): BIT[h]})
            need(result["status"] == "reject", "Missed original split")
            counts[name] += 1
            if not example and background:
                example = dict(hidden_row=i, mask=physical[1, h], **result)
    return dict(rejected=counts, example=example, calls=2*N)


def guards(c, physical):
    # Compile the exact first unequal pair for a single changed row.
    # A common background can change both endpoints, never their equality.
    compare = {}
    price = 0
    for a, g, mask in c.guards:
        price += mask.bit_count()
        for i in g[1:]:
            price += mask.bit_count()
            compare.setdefault((g[0], a), (i, mask, price))
            compare[i, a] = (g[0], mask, price)
    need(price == c.guard_cost, "Guard bill")
    bad, covered, total_cost, isolated = 0, 0, 0, 0
    for (i, a), (j, masks, charge) in compare.items():
        need(c.rows[i] == c.rows[j] and i != j, "Witness mismatch")
        need(masks == c.tests[i, a] == c.tests[j, a], "Missing raw overlap")
        isolated += masks.bit_count()
        # Check all edges for both possible background values. The common
        # bit cancels. A single flipped row differs at each covered endpoint.
        for x, y in EDGES:
            overlap = masks & (BIT[x] | BIT[y])
            if not overlap:
                bad += 1
                continue
            h = (overlap & -overlap).bit_length()
            need(physical[a, h] > 0 and h in (x, y), "Out-of-edge witness")
            covered += 1
            total_cost += charge
    # Replay the real callback for one edge at every location under clean
    # and masking backgrounds. Require exact agreement with compiled bills.
    for k, ((i, a), (j, mask, cost)) in enumerate(sorted(compare.items())):
        x, y = EDGES[(k*47) % len(EDGES)]
        for b in (None, (a, 7 if not c.rows[i][a] else 0, BIT[x] | BIT[y])):
            out, _ = trial(c, b, {(i, a): BIT[x] | BIT[y]})
            need(out["calls"] == cost and out["status"] == "reject", "Compiled bill mismatch")
            u, h, l, _, r, _ = out["witness"]
            need(u == a and {l, r} == {i, j} and h in (x, y), "Wrong guard")
    need(bad == 0 and covered == len(compare)*len(EDGES), "Uncovered drift")
    return dict(guarded_locations=len(compare), edge_witnesses=covered,
                isolated_witnesses=isolated, scalar_panels=2*len(compare),
                sum_to_reject=total_cost, worst_to_reject=price)


def old_clean(rows):
    # Exact 249 table-reader requests on a fresh clean run.
    c = Reader(rows, ring(), opaque=True)
    paid = defaultdict(int)
    def batch(z, start, end):
        word, a = 0, c.blocks[z][0]
        for j in range(start, end):
            i, h = c.sender(z, j), c.patterns[j]
            paid[i, a] |= BIT[h]
            word |= rows[i][a] << (j-start)
        return word
    result = c.audit(batch, lambda *args: None)
    need(result["law"] is None and result["calls"] == 6*N, "Prior path")
    return dict(paid)


def aliases(rows, paid):
    # Given a proposed flip at one isolated location or both ends of an
    # edge, can some stable background cancel it on EVERY paid clean bit?
    # A purchased flip forces the substitution's changed-row set to meet
    # the rows purchased there in exactly that one row. An unpurchased
    # flip needs no background. The same substitution must work at both.
    same = Counter()
    total = Counter()
    for a in A:
        choices = [q for q in range(8) if q != a]
        affected = {q: [i for i, f in rows.items() if f[a] != f[q]] for q in choices}
        other = {}
        for q in choices:
            for i in affected[q]:
                mask = 0
                for j in affected[q]:
                    if i != j:
                        mask |= paid.get((j, a), 0)
                other[i, q] = mask
        for i in rows:
            asked = paid.get((i, a), 0)
            # For any proposed q, the sites where the observer would see
            # only this row differ are candidates for perfect cancellation.
            possible = [FULL ^ asked]
            for q in choices:
                if i in affected[q]:
                    possible.append((FULL ^ asked) | (asked & ~other[i, q]))
            union = 0
            for mask in possible:
                union |= mask
            same["isolated"] += union.bit_count()
            same["isolated_no_background"] += N - asked.bit_count()
            total["isolated"] += N
            for x, y in EDGES:
                w = BIT[x] | BIT[y]
                if not w & ~union and any(w & m == w for m in possible):
                    same["edge"] += 1
                if not w & asked:
                    same["edge_no_background"] += 1
                total["edge"] += 1
    return dict(total=total, compatible={name: same[name] for name in
                ("isolated", "edge", "isolated_no_background", "edge_no_background")})


def possible(rows, proof):
    """Try all 21 stable substitutions, allowing free activation per observed h."""
    for a, q in DIRECTIONS:
        allowed = defaultdict(lambda: {0, 1})
        for i, b, h, y in proof:
            allowed[h] &= {on for on in (0, 1) if rows[i][q if on and a == b else b] == y}
        if all(allowed.values()):
            return True
    return False


def validate(rows, paid, decision):
    if decision["compatible"]:
        law = decision["example"]
        b, q, masks = law if law else (0, 0, 0)
        for (i, a), (asked, answer) in paid.items():
            v = asked if rows[i][a] else 0
            if a == b and rows[i][a] != rows[i][q]:
                v ^= masks & asked
            need(v == answer, "False compatible completion")
    else:
        proof = decision["witness"]
        need(2 <= len(proof) <= 3 and not possible(rows, proof), "Invalid certificate")
        for i, a, h, v in proof:
            m, y = paid[i, a]
            need(m & BIT[h] and bool(y & BIT[h]) == v, "Unobserved rejection")


def stress(c, physical):
    # Two activated patterns now give different replacements. Both columns
    # are internally consistent. Deliberately outside the one-row promise.
    lengths = Counter()
    examples = {}
    for a in A:
        for q, v in product(range(8), repeat=2):
            if len({a, q, v}) < 3:
                continue
            flips = {(i, a): BIT[5] for i, f in c.rows.items() if f[a] != f[v]}
            out, _ = trial(c, (a, q, BIT[3]), flips, audit=True)
            need(out["status"] == "pass" and not out["audit"]["compatible"],
                 "Wrong multi-row control")
            proof = out["audit"]["witness"]
            for j in range(len(proof)):
                need(possible(c.rows, proof[:j]+proof[j+1:]), "Redundant bit")
            lengths[len(proof)] += 1
            examples.setdefault(len(proof), dict(a=a, at3=q, at5=v, proof=proof,
                                 masks=[physical[a, h] for i, b, h, y in proof]))
    # Entire smallest class moving together is itself a stable law.
    a, g = c.rare
    law = (a, c.options[c.rare][0], BIT[3])
    coherent, _ = trial(c, flip={(i, a): BIT[3] for i in g}, audit=True)
    need(coherent["law"] == law and coherent["audit"]["compatible"], "Invalid alias")
    # A drift at a single site outside the paired coverage can be invisible
    # even in the presence of the new audit. Seek an explicit clean alias.
    blank = clean_log(c)
    i, b = next((i, b) for i in c.rows for b in A if blank.get((i, b), 0) != FULL)
    unseen = FULL ^ blank.get((i, b), 0)
    h = (unseen & -unseen).bit_length()
    out, transcript = trial(c, flip={(i, b): BIT[h]}, audit=True)
    need(out["law"] is None and transcript == blank and out["audit"]["compatible"],
         "Expected clean alias")
    return dict(swaps=sum(lengths.values()), frozen_passed=sum(lengths.values()),
                extra_replies=0, refutations=lengths, examples=examples,
                coherent_alias=dict(ids=g, stable=law),
                invisible=dict(row=i, button=b, h=h, raw=physical[b, h]))


def price(c):
    # The full cube has a perfect matching across the low spare bit.
    # Remove edge (0,1) for an explicit 1023-edge disjoint packing.
    matching = [(x, x+1) for x in range(2, N, 2)]
    need(len({v for pair in matching for v in pair}) == 2046
         and set(matching) <= set(EDGES), "Not a packing")
    need(EVEN == c.small and EVEN.bit_count() == len(matching), "Color mismatch")
    # Derive the hard classes afresh from single changes in ordered ranks.
    order = sorted(range(8), key=lambda k: sum(f[k] for f in c.rows.values()))
    hard = {}
    for a, s in product(A, (-1, 1)):
        q = order[order.index(a)+s]
        ids = tuple(sorted(i for i, f in c.rows.items() if f[a] != f[q]))
        hard[a, ids] = q
    need(set(hard) == set(c.options) and len(hard) == 6, "Wrong necessary directions")
    need(len({(i, a) for a, g in hard for i in g}) == sum(len(g) for a, g in hard),
         "Overlapping critical classes")
    # Necessity of paired coverage is explained in the report. A solo
    # question in a hard class can always be cancelled by a stable gate.
    base = len(c.rows)*len(A)*len(matching)
    extra = []
    for a, group in hard:
        d = len(group)
        need(d == 2 or d >= 4, "Unpriced class")
        extra.append(dict(a=a, d=d, extra=N-len(matching) if d == 2 else 2))
    joint = base+sum(x["extra"] for x in extra)
    need(c.clean_cost == joint, "Gap in joint cost")
    return dict(matching=len(matching), trust=base, extra=extra, joint=joint,
                isolated=len(c.rows)*len(A)*N, rare_clean=7*N, rare_diagnosis=7*N+1)


def run():
    for name in ("PLAN250.md", "reader250.py"):
        lock(name)
    rows, meta, physical = provenance()
    cases = {}
    for scope in ("rare", "trust", "edge", "isolated"):
        c = Compass(rows, scope)
        record = dict(schedule=c.schedule(), stable=stable(c), coverage=guards(c, physical))
        if scope != "trust":
            record["quiet_aliases"] = aliases(rows, clean_log(c))
        if scope == "edge":
            record["stress"] = stress(c, physical)
        if scope == "rare":
            record["direct"] = rare_test(c, physical)
        cases[scope] = record
    floors = price(Compass(rows))
    for name, key in (("rare", "rare_diagnosis"), ("edge", "joint"),
                      ("isolated", "isolated"), ("trust", "trust")):
        need(cases[name]["stable"]["worst"]["calls"] == floors[key], "Unmet budget")
    return dict(inputs=pins(*FILES, "swarm250.py"), meta=meta, old=aliases(rows, old_clean(rows)),
                cases=cases, floors=floors)


if __name__ == "__main__":
    write = mode()
    result = run()
    save("swarm250.json", encoded(result), write)
    for k, r in result["cases"].items():
        print(k, r["stable"]["worst"], r["coverage"]["edge_witnesses"])
    print(result["cases"]["edge"]["stress"])
