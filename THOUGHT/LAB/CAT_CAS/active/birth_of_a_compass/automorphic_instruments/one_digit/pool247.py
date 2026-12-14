"""Combine only the two paid transcripts on a common four-control instrument.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh pool247.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 learn when to withdraw an intervention assumption
BRANCH_STATUS: OPEN
OFF_MOONSHOT: anonymous challenge of a simulated uncertainty panel
OFF-FRAME: classify finite responses on archived numerical levels
"""
from collections import Counter, defaultdict

from blind246 import discover as old
from blind247 import discover as new
from bound235 import load, pins
from learn246 import projected
from learn247 import sample, sockets, WIDTH
from peel227 import digest, encoded, need, mode, save
from rewire247 import WIRING


def contradictions(log):
    observations = defaultdict(dict)
    for i, m, y in log:
        if m in observations[i]:
            need(observations[i][m] == y, "Different answers on a common panel")
        observations[i][m] = y
    witnesses = {}
    for i, replies in observations.items():
        wins = [m for m, y in replies.items() if y]
        failures = [m for m, y in replies.items() if not y]
        pairs = [(a, b) for a in wins for b in failures if a & b == a]
        if pairs:
            witnesses[i] = sorted(pairs)
    return sum(map(len, observations.values())), witnesses


def investigate():
    truth, layout, _, _ = sample()
    baseline = [r[0] for r in truth]
    main = sockets(layout)[:3]
    clean = new(WIDTH, baseline, lambda i, m: truth[i][projected(m, main)])
    _, b_errors = contradictions(clean["trace"])
    need(not b_errors, "Clean transcript is not clean")
    wiring = load(WIRING)
    need(pins(*wiring["inputs"]) == wiring["inputs"], "Wiring file changed")
    stats = defaultdict(Counter)
    study = None
    for mapping in wiring["wiring"]:
        if mapping is None:
            continue
        a, s, q = mapping
        group = stats[f"{a}->{q}"]
        places = main + [s]

        def probe(i, m):
            r = projected(m, places)
            return truth[i][q if r == (8 | a) else r & 7]

        # Both readers face exactly the same live four-address mapping.
        first = old(WIDTH, baseline, probe)
        # The 89-way equality was established by actual reruns in rewire247.
        # Verify it again pointwise before sharing the paid clean transcript.
        need(all(probe(i, m) == y for i, m, y in clean["trace"]), "Clean path would diverge")
        _, a_errors = contradictions(first["trace"])
        total, seen = contradictions(first["trace"] + clean["trace"])
        affected = set()
        for i, r in enumerate(truth):
            row = list(r) * 2
            row[8 | a] = r[q]
            if any(row[m] and not row[m | b] for m in range(16) for b in (1, 2, 4, 8)):
                affected.add(i)
        need(not a_errors and set(seen) <= affected, "Spurious reversal")
        group["wirings"] += 1
        group["actually_reversing"] += bool(affected)
        group["found_by_pool"] += bool(seen)
        group["reversing_rows"] += len(affected)
        group["rows_found_by_pool"] += len(seen)
        if mapping == [1, sockets(layout)[3], 7]:
            need(new(WIDTH, baseline, probe) == clean, "Different new record")
            pivotal = next(w for w in first["witnesses"] if w["action"] == s)
            bad = []
            for i, (yes, _) in enumerate(first["frontier"]):
                if any(any(projected(y, places) & m == projected(y, places) for y in yes) !=
                       truth[i][7 if m == 9 else m & 7] for m in range(16)):
                    bad.append(i)
            study = dict(old=len(first["trace"]), new=len(clean["trace"]), distinct=total,
                         overlap=len(first["trace"]) + len(clean["trace"]) - total,
                         before=[len(a_errors), len(b_errors)], after=len(seen),
                         directly_witnessed_pairs=sum(map(len, seen.values())), observations=seen,
                         affected=sorted(affected), first_pivot=pivotal, old_wrong_rows=bad,
                         old_sha256=digest(encoded(first["trace"])), new_sha256=digest(encoded(clean["trace"])))
    need(study is not None, "Missing review case")
    print("Reviewer mapping", study)
    print("All eight families", dict(stats))
    return dict(inputs=pins("pool247.py", "blind246.py", "blind247.py", WIRING),
                example=study, families={k: dict(v) for k, v in stats.items()})


if __name__ == "__main__":
    write = mode()
    save("pool247.json", encoded(investigate()), write)
