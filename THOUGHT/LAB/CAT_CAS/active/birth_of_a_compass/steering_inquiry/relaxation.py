"""Compare the relaxed search with an independent exhaustive partition solver and realized outcomes.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_steering.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 choose an attainable missing observation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: simulated adaptive observers on anonymous sign panels
"""
from functools import cache

from audit_routes import best, route, tasks
import bank
from bank import ARMS, HOME, digest, encode, journal, lines, panel, seal, source_hashes, word
import fresh
from learner import ALL, Tables, check
from shared import evaluate, select

PINS = {"AFTER.md": "c33dab683aa3f7584e4c71caeceac069ff713acade948a64ec660e2dc28612ac",
        "audit.json": "fac4caaa15de5dd31f57c6eccd2d12ec9b0c401d360546c250f0f6e4b4ed58b1",
        "cover_results.json": "051f8284671ec1988dcbf6b5fa9e604f6fa95a8ff3f6fd9d9e4d6f7268c7fb6e"}


def free(needs, r):
    if needs is None:
        return 2**r
    if not needs:
        return 0
    ids = {}
    renamed = tuple((ids.setdefault(h, len(ids)), bits) for h, bits in needs)
    return brute(renamed, len(ids), r)


@cache
def brute(renamed, n, r):
    # Try even the complement of every column. No grouping by deadline type.
    return max(sum(free(route(renamed, col ^ polarity), r-1) for polarity in (0, ALL))
               for col in range(2**n))


def certify(past, gap, boards):
    needs = tasks(past, gap, 4)
    baseline = [sum(free(route(needs, c ^ flip), 3) for flip in (0, ALL)) for c in boards[0]]
    j, bound, values = select(past, gap, 4, boards[0])
    check(values == baseline and max(values) == bound == values[j], "Different relaxed partitions")
    value, limit = evaluate(past, gap, boards)
    optimum = best(needs, boards)[0]
    check(value <= optimum <= bound == limit, "Wrong ceiling or decision")
    return dict(site=j, actual=value, best=optimum, upper=bound)


def actual(past, gap, panels, hidden, memory=None, age=None):
    path, done = [], False
    for i, (view, w) in enumerate(zip(panels, hidden, strict=True)):
        site, limit, _ = select(past, gap, 4-i, view.table)
        bit = view.buy(w, site)
        past = past[1:]+[view.table[site] ^ (ALL*bit)]
        candidates = ALL
        for t, bad in enumerate(reversed(past)):
            candidates &= bad if gap >> t & 1 else ~bad
        path.append([site, bit, limit])
        done = bool(candidates)
        if memory is not None:
            eligible = ALL ^ past[-1-age]
            remaining = memory.update(past[-1], eligible)
            check(remaining == (0 if done else (1 << gap) | (1 << (1023-gap))), "Partner did not accompany hit")
            if done:
                check(memory.yes == sum(1 << x for x in range(1024) if not x >> age & 1),
                      "Incorrect pair recovery")
        if done:
            break
    return dict(path=path, solved=done)


def first_cases(entry, second, arm, views, hidden):
    boards = [v.table for v in views]
    data = []
    for name, info in entry["outcomes"][arm].items():
        if not second:
            info = info["attempts"][0] if info["attempts"] else None
        if info is None:
            continue
        n, gap = info["n"], info["gap"]
        past = entry["purchases"][arm][n-10:n]
        outcome = actual(past, gap, views, hidden)
        if arm == "fair":
            outcome["fair"] = certify(past, gap, boards)
        data.append(dict(s=entry["s"], arm=arm, name=name, gap=gap, n=n, **outcome))
    return data


def check_partners(views):
    # An opposite row need not be identified in advance. The evaluator
    # confirms that the same partner reverses all columns on this stream.
    possible = [ALL]*96
    for view in views:
        for col in view.table:
            for h in range(96):
                possible[h] &= ~col if col >> h & 1 else col
    check(all(x.bit_count() == 1 for x in possible), "Missing stable opposite row")


def pair_cases(entry, arm, views, hidden):
    paid = entry["purchases"][arm]
    boards = [v.table for v in views]
    data = []
    for age in range(10):
        table = Tables()
        for i, bad in enumerate(paid):
            remaining = table.update(bad, None if i < 9 else ALL ^ paid[i-age])
            if i < 27:
                continue
            check(remaining.bit_count() % 2 == 0, "Odd uncertainty")
            if remaining.bit_count() == 2:
                gap = (remaining & -remaining).bit_length()-1
                check(remaining.bit_length()-1 == 1023-gap and gap == min(1 << age, 1023 ^ (1 << age)),
                      "Wrong pair")
                past = paid[i-9:i+1]
                outcome = actual(past, gap, views, hidden, table, age)
                if arm == "fair":
                    outcome["fair"] = certify(past, gap, boards)
                    # Both targets give identical attainable answer strings.
                    other = certify(past, 1023-gap, boards)
                    check(outcome["fair"] == other, "Non-equivalent partners")
                data.append(dict(s=entry["s"], arm=arm, age=age, n=i+1, gap=gap, **outcome))
                break
    return data


def summarize(entries):
    result = {}
    for arm in ARMS:
        trials = [v for v in entries if v["arm"] == arm]
        stats = dict(cases=len(trials), streams=len({v["s"] for v in trials}), hits=sum(v["solved"] for v in trials))
        if arm == "fair":
            stats.update({k: sum(e["fair"][k] for e in trials)/16 for k in ("actual", "best", "upper")})
            stats["suboptimal"] = [[e["s"], e["gap"], e["n"]] for e in trials if e["fair"]["actual"] < e["fair"]["best"]]
            stats["loose"] = [[e["s"], e["gap"], e["n"]] for e in trials if e["fair"]["best"] < e["fair"]["upper"]]
        result[arm] = stats
    return result


def run(write=False):
    check(source_hashes(HOME, PINS) == PINS, "Post hoc inputs changed")
    reports, paired = [], []
    for second in (False, True):
        entries = []
        raw = fresh.blocks() if second else bank.blocks()
        log = lines("actions.jsonl" if second else "decisions.jsonl")
        for (s, rows), entry in zip(raw, log, strict=True):
            check(s == entry["s"], "Bad stream")
            views = [panel(s, v) for v in rows[92:96]]
            if second:
                check_partners([panel(s, v) for v in rows[4:64]]+views)
            for arm in ARMS:
                hidden = [word(s, v, arm) for v in rows[92:96]]
                entries.extend(first_cases(entry, second, arm, views, hidden))
                if second:
                    paired.extend(pair_cases(entry, arm, views, hidden))
        filename = "shared_new.jsonl" if second else "shared_old.jsonl"
        seal(filename, journal(entries), write)
        reports.append(summarize(entries))
        print(filename, reports[-1], flush=True)
    seal("partners.jsonl", journal(paired), write)
    hashes = source_hashes(HOME, [*PINS, "relaxation.py", "shared.py", "shared_old.jsonl", "shared_new.jsonl",
                                "partners.jsonl"])
    cohort = summarize(paired)
    each = {str(i): summarize([v for v in paired if v["age"] == i]) for i in range(10)}
    seal("relaxation.json", encode(dict(hashes=hashes, first=reports[0], second=reports[1],
                                       pairs=cohort, by_age=each)), write)
    print("Paired", cohort, "age nine", each["9"], digest("relaxation.json"), flush=True)
