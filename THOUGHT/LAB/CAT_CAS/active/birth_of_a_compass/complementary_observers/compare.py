"""Score predictions, interventions on pairing, and new experiment choices.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 discovery from complementary observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite signed probes outside Wall 2
"""
from collections import Counter
from fractions import Fraction as F
from hashlib import sha256
from itertools import product
from random import Random

from world import A, B, FRAMES, MAPS, act, require, response, route
from atlas import hist_text, tails, vector_text
from census import vertex_bits
from geometry import hull
from learn import predict
from scoring import menu


def family(a):
    """Unmarked signed cycle type, coarser than question-preserving conjugacy."""
    remaining = set(range(4))
    cycles = []
    while remaining:
        i = min(remaining)
        n = 0
        sign = 1
        while i in remaining:
            remaining.remove(i)
            n += 1
            sign *= 1 if a[i] > 0 else -1
            i = abs(a[i])-1
        cycles.append(n*sign)
    return tuple(sorted(cycles))


def binary_words():
    return tuple("".join(x) for k in range(1, 9) for x in product("AB", repeat=k))


def describe(profiles):
    masks = [vertex_bits(hist) for hist in profiles.values()]
    return dict(scope=len(profiles), vertices=sorted(set(masks)-{0}),
                hull=hull(list(profiles.values())),
                shortest_certain=next((k for k,v in profiles.items() if tails(v)[2] == 1), None),
                sha256=sha256(repr(profiles).encode()).hexdigest())


def menus(items):
    r = Random(31707)
    return [tuple(tuple((items[i], w) for i, w in plan) for plan in menu(r, len(items)))
            for _ in range(512)]


def integer_tails(hist):
    scaled = [t*len(MAPS) for t in tails(hist)]
    require(all(v.denominator == 1 for v in scaled), "Nonintegral coverage")
    return tuple(map(int, scaled))


def choices(predicted, controls, problems):
    """Ties receive the mean. Compare integer numerators by cross product."""
    out = [F(0)]*3
    best = [F(0)]*3
    random = [F(0)]*3
    pred = {s: integer_tails(hist) for s, hist in predicted.items()}
    for first, second in problems:
        a, b = [sum(w for _, w in p) for p in (first, second)]
        def values(source, j):
            return (b*sum(w*source[s][j] for s, w in first),
                    a*sum(w*source[s][j] for s, w in second))
        for j in range(3):
            x, y = values(controls, j)
            p, q = values(pred, j)
            den = a*b*len(MAPS)
            out[j] += F(2*x if p > q else 2*y if q > p else x+y, 2*den)
            random[j] += F(x+y, 2*den)
            best[j] += F(max(x,y), den)
    def average(v):
        return sum(v)/(3*len(problems))
    return dict(coverage=str(average(out)), oracle=str(average(best)), uniform=str(average(random)),
                by_threshold=vector_text(x/len(problems) for x in out),
                regret=str(average(best)-average(out)))


def shuffled(labels, seed):
    rng = Random(seed)
    ids = list(range(len(labels)))
    for y in (0, 1):
        slots = [i for i in ids if labels[i] == y]
        for i, j in zip(slots, rng.sample(slots, len(slots)), strict=True):
            ids[i] = j
    return ids


def recoupled(actions, labels, index):
    """Change the matching while preserving the entire marginal training data."""
    other = tuple(actions["B"][i] for i in index)
    require(Counter(zip(other, labels, strict=True)) ==
            Counter(zip(actions["B"], labels, strict=True)), "B marginal changed")
    return dict(A=actions["A"], B=other)


def pairings(actions, labels, full, atlas, discovery):
    """All signed left recodings fixing the Boolean label on every frame."""
    positions = {m: i for i, m in enumerate(FRAMES)}
    results = []
    for h in MAPS:
        if set(map(abs, h[:2])) != {1, 2} or h[0]*h[1] < 0:
            continue
        index = [positions[act(h, m)] for m in FRAMES]
        require(all(labels[i] == labels[j] for i, j in enumerate(index)), "Changed query")
        altered = recoupled(actions, labels, index)
        alt_b = response(B, h)
        predicted = predict(altered, labels, [discovery])
        alt_route = route(discovery, A, alt_b)
        require(predicted[discovery] == atlas[alt_route].hist, "Invalid recoupling")
        outcomes = tuple(route(w, A, alt_b) for w in full)
        results.append(dict(recode=h, B=alt_b, discovery=alt_route,
                            hist=hist_text(predicted[discovery]),
                            matches=sum(atlas[r].hist == full[s]
                                        for r, s in zip(outcomes, full, strict=True))))
    return results


def counterexample(word):
    """Independent check on actual maps, including all ties within each reply."""
    flip = (1, 2, -3, 4)
    alt = response(B, flip)
    def records(button):
        return Counter((response(button, m), int(m[0]*m[1] > 0)) for m in MAPS)
    before, after = records(B), records(alt)
    require(before == after, "Unpaired data distinguish the worlds")
    def classify(button):
        observations = records(button)
        kinds = Counter()
        for r in {key[0] for key in observations}:
            n, p = observations[r, 0], observations[r, 1]
            kinds["certain" if n*p == 0 else "balanced" if n == p else "other"] += n+p
        return dict(route=button, counts=dict(kinds), replies=len({key[0] for key in observations}))
    return dict(flip=flip, other_button=alt, rows=sum(before.values()),
                identical=sum((before & after).values()), local_records=len(before),
                program=word, original=classify(route(word)),
                alternative=classify(route(word, A, alt)))


def evaluate(models, labels, forecasts, atlas, local_routes, discovery):
    full = forecasts["team"]
    binary = binary_words()
    programs = tuple(dict.fromkeys((*full, *binary)))
    local_types = {family(a) for a in local_routes}
    unseen = tuple(w for w in full if route(w) not in local_routes)
    fresh = tuple(w for w in full if family(route(w)) not in local_types)
    targets = {w: atlas[route(w)].hist for w in programs}
    sets = dict(canonical=tuple(full), mixed=unseen, new_family=fresh, binary=binary)
    problems = menus(unseen)
    controls = {w: integer_tails(t) for w, t in targets.items()}
    def measure(pred):
        return dict(matches={k: sum(pred[w] == targets[w] for w in subset)
                             for k, subset in sets.items()},
                    menus=choices(pred, controls, problems),
                    discovery=hist_text(pred[discovery]))
    scores = {}
    for name in ("team", "central", "reverse", "recoded"):
        pred = predict(models[name], labels, programs)
        require(all(pred[w] == v for w, v in forecasts[name].items()), "Changing forecasts")
        scores[name] = measure(pred)
    repetitions = []
    for seed in range(31710, 31742):
        controls_b = recoupled(models["team"], labels, shuffled(labels, seed))
        repetitions.append(measure(predict(controls_b, labels, programs)))
    averages = dict(matches={k: str(F(sum(row["matches"][k] for row in repetitions), 32))
                             for k in sets},
                    coverage=str(sum(F(row["menus"]["coverage"]) for row in repetitions)/32))
    return dict(sizes={k: len(v) for k, v in sets.items()},
                menu_count=len(problems), menu_sha256=sha256(repr(problems).encode()).hexdigest(),
                local_families=sorted(local_types),
                new_families=sorted({family(route(w)) for w in fresh}),
                scores=scores, shuffle_mean=averages, shuffled=repetitions,
                recouplings=pairings(models["team"], labels, full, atlas, discovery))
