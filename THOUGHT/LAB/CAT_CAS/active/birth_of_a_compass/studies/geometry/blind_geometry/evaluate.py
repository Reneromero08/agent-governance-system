"""Freeze the observer output before any check on the hidden population.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 experiment selection and Q34 blind reconstruction
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""
from collections import Counter
from hashlib import sha256

from blind import graph, recognize, select
from census import reference
from teaching import transfer
from world import World, base_edges, check, navigation

PREFIXES = (128, 512, 2048)


def freeze(w, method, switches):
    base = w.before(w.bank,"bank")
    columns = w.columns(w.bank,"experiments")
    choice, ties, scores = select(base,columns,method)
    naive, _, _ = select(base,columns,"after")
    old_walk = w.path(set())
    path = w.path(switches)
    old = w.before(path,"walk_before")
    after = w.after(path,choice,"walk_after")
    states = tuple(zip(old,after,strict=True))
    original = graph(old)
    snapshots = []
    for length in PREFIXES:
        g = graph(states[:length+1])
        snapshots.append((g,recognize(g,method)))
    blind = dict(base=base, columns=columns, choice=choice, ties=ties, scores=scores,
                 naive=naive, old=original, pre_code=recognize(original,method),
                 snapshots=snapshots, transcript=sha256(repr((base, columns, old, after)).encode()).hexdigest())
    # This check is evaluator-only. Neither path nor state identity enters
    # the fit. The comparison walk is charged to verification.
    if switches:
        check(old == w.before(old_walk,"twin_verification"), "Visible twin difference")
    return blind


def cuts(assignments):
    return tuple(sorted(tuple(a ^ col[0] for a in col)
                        for col in zip(*assignments,strict=True)))


def evaluate(w, frozen, switches):
    d = w.d
    gold = navigation(d,switches)
    old = w.before(w.states,"validation")
    choice = frozen["choice"]
    after = w.after(w.states,choice,"validation")
    state_keys = tuple(zip(old,after,strict=True))
    old_exact = {old[x]:{old[y] for y in gold[x]} for x in w.states}
    check(len(old_exact) == 2**(d-1), "Incorrect population quotient")
    for x in w.states:
        check(old_exact[old[x]] == {old[y] for y in gold[x]}, "Not a covering")
    recovered = len(set(state_keys)) == len(gold)
    expected = {state_keys[x]: {state_keys[y] for y in gold[x]} for x in w.states}
    truth = cuts([tuple((x >> k)&1 for k in range(d)) for x in w.states])
    valid_cube = reference(gold)
    check(valid_cube == (not switches), "Matched control misclassified at construction")
    prefixes = {}
    identified = None
    for length,(g,coords) in zip(PREFIXES,frozen["snapshots"],strict=True):
        complete = recovered and g == expected
        coordinates = None
        if coords and recovered and set(coords) == set(state_keys):
            coordinates = cuts([coords[q] for q in state_keys])
        exact = bool(complete and valid_cube and coordinates == truth)
        if length == PREFIXES[-1]:
            identified = coordinates
        prefixes[str(length)] = dict(complete=complete, accepted=bool(coords), exact=exact,
                         rejected=bool(complete and not coords), states=len(g),
                         edges=sum(map(len,g.values()))//2,
                         dimension=len(next(iter(coords.values()))) if coords else None)
    return dict(hit=choice == w.gold, ties=frozen["ties"], selected=w.options[choice][0],
                after_only=frozen["naive"] == w.gold, scores=frozen["scores"],
                observed_classes=len(frozen["old"]), old_complete=frozen["old"] == old_exact,
                old_cube=bool(frozen["pre_code"]), distinct=len(set(state_keys)),
                steps=prefixes, transcript=frozen["transcript"], tape=w.tape.receipt()), identified


def run_pair(d, i):
    seed = 31800 + 1000*d + 10*i
    switch = base_edges(d)[i%16] if d == 4 else None
    instances = {}
    for arm in (("cube","twin") if switch else ("cube",)):
        changes = {switch} if arm == "twin" else set()
        for offset,method in enumerate("AB"):
            w = World(d, seed+offset)
            f = freeze(w,method,changes)
            instances[arm,method] = w,f,changes
    teacher,f,_ = instances["cube","A"]
    teaching = transfer(teacher,f["base"],f["columns"],f["choice"],seed+2)
    results, maps = {}, {}
    for (arm,method), (w,f,changes) in instances.items():
        metrics, cut = evaluate(w,f,changes)
        results.setdefault(arm,{})[method] = metrics
        maps[arm,method] = cut
    a,b = (maps["cube",m] for m in "AB")
    return dict(seed=seed, switch=switch, agreement=bool(a and a == b),
                transfer=teaching, **results)


def summarize(rows, arm):
    result = {}
    for method in "AB":
        samples = [row[arm][method] for row in rows]
        stats = {k: sum(r[k] for r in samples) for k in
                 ("hit","after_only","old_complete","old_cube")}
        stats["selection_ties"] = sum(r["ties"] > 1 for r in samples)
        stats["pre_classes"] = dict(Counter(r["observed_classes"] for r in samples))
        stats["post_classes"] = dict(Counter(r["distinct"] for r in samples))
        for length in PREFIXES:
            k = str(length)
            stats[k] = {v: sum(r["steps"][k][v] for r in samples)
                        for v in ("accepted","complete","exact","rejected")}
        result[method] = stats
    return result
