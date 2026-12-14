"""Recalibrate the old reader and search for an unobserved defect in both readers.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh shadow247.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 learn when to withdraw an intervention assumption
BRANCH_STATUS: OPEN
OFF_MOONSHOT: anonymous challenge of a simulated uncertainty panel
OFF-FRAME: classify finite responses on archived numerical levels
"""
from collections import Counter
from functools import lru_cache

from blind246 import discover as previous
from blind247 import discover as current
from bound235 import pins
from grade247 import loaded, truth_table
from learn246 import projected
from learn247 import LEARN, WIDTH, WORLDS, sample, sockets
from peel227 import encoded, digest, mode, need, save

SHADOW = "shadow247.json"


def run():
    frozen = loaded()
    truth, layout, _, _ = sample()
    initial = [r[0] for r in truth]
    wire = sockets(layout)
    masks = [projected(m, wire) for m in range(1 << WIDTH)]

    @lru_cache(None)
    def differences(yes, no, r):
        false_clear = false_block = 0
        for mask, code in enumerate(masks):
            guess = any(a & mask == a for a in yes)
            need(guess != any(b & mask == mask for b in no), "Old rule left a hole")
            false_clear += guess and not r[code]
            false_block += not guess and r[code]
        return false_clear, false_block

    results = {}
    for world in WORLDS:
        profiles = [truth_table(world, i, r) for i, r in enumerate(truth)]
        old = previous(WIDTH, initial, lambda i, m: profiles[i][masks[m]])
        misses = Counter()
        for (yes, no), r in zip(old["frontier"], profiles, strict=True):
            a, b = differences(tuple(yes), tuple(no), r)
            misses["false_clear"] += a
            misses["false_block"] += b
            misses["wrong_rows"] += bool(a or b)
        # Check that every raw observation looked internally consistent.
        for i, m, y in old["trace"]:
            lower, upper = old["frontier"][i]
            need(y == any(a & m == a for a in lower) != any(b & m == m for b in upper),
                 "A paid observation disagreed with closure")
        results[world] = dict(questions=len(old["trace"]), **misses)
        print(world, results[world], flush=True)

    # Construct a single defect off both calibration transcripts. Preserve all
    # singleton replies and all-on. Even the new acquisition is conditional.
    def clean(i, m):
        return truth[i][masks[m] & 7]

    traces = [reader(WIDTH, initial, clean) for reader in (previous, current)]
    need(digest(encoded(traces[1]["trace"])) == frozen["worlds"]["clean"]["trace_sha256"],
         "New reader did not replay")
    seen = [{(i, m) for i, m, _ in d["trace"]} for d in traces]
    paid = seen[0] | seen[1]
    k, a, b = next((i, a, a | (1 << j))
                   for i, a, y in traces[0]["trace"] if y and (i, a) in seen[1]
                   for j in range(WIDTH) if a < a | (1 << j) < (1 << WIDTH)-1
                   and (i, a | (1 << j)) not in paid)

    def twin(i, m):
        return clean(i, m) ^ ((i, m) == (k, b))

    need(twin(k, a) and not twin(k, b), "No inversion")
    for reader, record in zip((previous, current), traces, strict=True):
        need(reader(WIDTH, initial, twin) == record, "Changed transcript")
    twin_case = dict(row=k, success=a, failed_superset=b, unchanged_both=True,
                     untested_by_both=len(initial)*((1 << WIDTH)-1)-len(paid))
    print("Shared blind spot", twin_case)
    return dict(inputs=pins("shadow247.py", "blind246.py", "grade247.py", LEARN),
                old_retrained=results, twin=twin_case)


if __name__ == "__main__":
    write = mode()
    save(SHADOW, encoded(run()), write)
