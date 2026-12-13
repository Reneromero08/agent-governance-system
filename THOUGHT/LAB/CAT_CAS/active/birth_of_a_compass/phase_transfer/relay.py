"""Send a phase-change record through a fitted dictionary and test subsequent decisions.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_phase.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 test relative phase updates and transfer of uncertain evidence
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite anonymous readings on the three-action cube
"""
from collections import Counter
from functools import cache
from hashlib import sha256
from random import Random

from basis import (ARITY, BOXES, COVER, EDGES, EVERY, HOME, POS, WITH, challenges, check, decision,
                   encode, exact, family, mixed, read, seal, solve, source_hashes)
from book import atlas, digits, pack
from incidence import MATCH, compose, coordinates, inverse, push_edges, register
from rays import device, emit

SEED = 792311


@cache
def permutation(p):
    return tuple(BOXES.index(tuple(sorted(p[x] for x in w))) for w in BOXES)


def reframe(state, p):
    return tuple(state[i] for i in permutation(inverse(p)))


def mask(state):
    return sum(1 << w for w, n in enumerate(state) if n >= 0)


def vocabulary(db):
    # Only addresses and posterior keys. The sender never sees the
    # decision columns, task corner, utility or next observation.
    return [(db.width(t), {s: (start, codes) for s, (start, codes, _) in pages.items()})
            for t, pages in enumerate(db.pages)]


def send(words, a, local, drift):
    counts, _ = emit(a, local, drift)
    state = reframe(counts, coordinates(a, 0))
    width, labels = words[len(local)]
    s = mask(state)
    start, codes = labels[s]
    key = pack(s, state)
    i = int(codes.searchsorted(key))
    check(i < len(codes) and int(codes[i]) == key and digits(s, key, len(local)) == state,
          "Invalid phase message")
    return (start+i).to_bytes(width, "little")


def receive(db, t, packet, a, b, dictionary, target):
    src = inverse(coordinates(a, 0))
    dst = coordinates(b, target)
    return reframe(db.open(t, packet), compose(compose(src, dictionary), dst))


def verdict(s):
    check(s > 0, "No candidate left")
    return "defer" if mixed(s) else ("upgrade" if s & POS else "retain")


INC = ARITY.T.tolist()


def update(state, e):
    return tuple(-1 if n < 0 or not k else n+k-1 for n, k in zip(state, INC[e]))


def act(db, state, t, e):
    return bool(db.choices(t, state) >> e & 1)


def run_reader(db, state, t, pairs, reveal):
    # The private endpoint is obtained only at the purchase. Later
    # pairs still restrict the support. Timing never enters the proof.
    bought, support = None, mask(state)
    for j, e in enumerate(pairs, t):
        support &= COVER[e]
        if bought is None:
            if act(db, state, j, e):
                bought = j
                x = reveal(j-t)
                check(x in EDGES[e], "Not an endpoint")
                support &= WITH[x]
            else:
                state = update(state, e)
                check(mask(state) == support, "Lost support")
    check(bought is not None and len(pairs)+t == 20, "Missing purchase")
    return bought, support, verdict(support)


def samples(s, h, offer, seed):
    # One deterministic continuation per compatible (box, endpoint).
    # The reference sees the original history, without any message.
    rng = Random(seed)
    for w, box in enumerate(BOXES):
        if not family(h) >> w & 1:
            continue
        for x in EDGES[offer]:
            if x not in box:
                continue
            future = [(offer, x)]
            for _ in range(19-len(h)):
                y = rng.choice(box)
                z = y ^ rng.choice((1, 2, 4))
                future.append((EDGES.index(tuple(sorted((y, z)))), y))
            prefix, bought, s0 = h, None, family(h)
            for j, (e, v) in enumerate(future, len(h)):
                s0 &= COVER[e]
                if bought is None and decision(s, prefix, e):
                    bought = j
                    s0 &= WITH[v]
                prefix += (e,)
            check(s0 >> w & 1 and bought is not None, "Incompatible reference path")
            yield future, bought, s0, verdict(s0)


def elementary(a, b, phi):
    # Check both partial and revealed endpoint likelihoods on each
    # generator. Equality extends to every ordered continuation.
    n = 0
    for i, j in enumerate(permutation(phi)):
        for e, f in zip(a, push_edges(a, phi)):
            check(f in b, "Unknown translated edge")
            source = [x for x in e if x in BOXES[i]]
            target = [x for x in f if x in BOXES[j]]
            check(sorted(phi[x] for x in source) == target, "Likelihood not preserved")
            n += 1
    return n


def experiments():
    data = [(h, 2) for h in challenges()]
    loop = read("loop.json")["witness"]
    data += [(tuple(loop[k]["prefix"]), loop["edge"]) for k in ("a", "b")]
    check(all(not set(h+(e,)).intersection(MATCH) for h, e in data), "Calibration overlap")
    # The auxiliary forecast examples were selected separately. Some
    # share edge symbols with registration. Report their counts apart.
    extra = read("forecasts.json")["witness"]
    return data+[(tuple(x["prefix"]), extra["edge"]) for x in extra["histories"]]


def run(write=False):
    db, s = atlas(), solve()
    check(db.digests == read("book.json")["table_digests"], "Different atlas")
    labels = vocabulary(db)
    a, b, _, (va, ea), rigs, _, stars = register()
    out = []
    for n, (prefix, e) in enumerate(experiments()):
        t = len(prefix)
        h = tuple(ea[x] for x in prefix)
        packet = send(labels, a, h, (0,)*t)
        check(emit(a, h)[0] == reframe(exact(prefix), va), "Donor ticks")
        baseline = tuple(decision(s, prefix, k) for k in range(12))
        paths = list(samples(s, prefix, e, SEED+n))
        counts = Counter()
        wrong_fits = wrong_next = wrong_menu = 0
        digest = sha256()
        for frame, (vb, eb, phi, alternatives) in enumerate(rigs):
            # Apply an arbitrary changing common origin independently
            # of the actual observations. It cannot encode the next action.
            drift = tuple((frame*3+i*5)%8 for i in range(t))
            check(send(labels, a, h, drift) == packet, "Changed by a common phase")
            chart = coordinates(b, vb[0])
            p = compose(vb, chart)
            mapped = push_edges(b, chart)
            order = tuple(EDGES.index(mapped[eb[k]]) for k in range(12))
            state = receive(db, t, packet, a, b, phi, vb[0])
            check(state == reframe(exact(prefix), p), "Wrong message")
            expected = db.choices(t, state)
            check(tuple(bool(expected >> k & 1) for k in order) == baseline, "Wrong action menu")
            for bad in alternatives:
                other = receive(db, t, packet, a, b, bad, vb[0])
                menu = db.choices(t, other)
                wrong_fits += 1
                wrong_next += bool((menu^expected) >> order[e] & 1)
                wrong_menu += menu != expected
            for trail, purchase, support, label in paths:
                local = tuple(order[x] for x, v in trail)
                calls = []

                def reveal(i):
                    calls.append(i+t)
                    # B identifies the revealed endpoint by its three
                    # incident local symbols, the anonymous profile code.
                    v = vb[trail[i][1]]
                    return chart[stars.index(tuple(sorted(stars[v])))]

                j, remaining, result = run_reader(db, state, t, local, reveal)
                correct = sum(1 << v for w, v in enumerate(permutation(p)) if support >> w & 1)
                check((j, calls, remaining, result) == (purchase, [purchase], correct, label),
                      "Different continuation")
                counts[result] += 1
                digest.update(encode([frame, local, j, remaining, result]))
        check(sum(counts.values()) == len(paths)*48, "Missing trajectory")
        out.append(dict(prefix=prefix, offer=e, packet=packet.hex(), bytes=len(packet),
                        action="buy" if baseline[e] else "wait", menu_checks=12*len(rigs),
                        paths_per_frame=len(paths), outcomes=dict(counts), trace=digest.hexdigest(),
                        wrong_maps=wrong_fits, changed_current=wrong_next, changed_menu=wrong_menu))
    generators = sum(elementary(a, b, phi) for _, _, phi, _ in rigs)
    check(generators == 48*70*12, "Incomplete registration audit")
    for j in range(0, 8, 2):
        check(out[j]["action"] != out[j+1]["action"], "Missing separation")
    rec = dict(hashes=source_hashes(HOME, ["forecasts.json", "relay.py"]),
               seed=SEED, sign_loan=device(a)[2], elementary=generators, experiments=out)
    seal("relay.json", rec, write)
    print("Transfer", [(r["bytes"], r["paths_per_frame"], r["changed_current"]) for r in out])
    return rec
