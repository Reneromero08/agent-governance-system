"""Score frozen live and archive predictions under the three unseen commitments.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B transfer.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 transfer of query timing to unseen activation thresholds
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""
import argparse
import json

from paths import BASES, DEN, HOME, SCALE, WORLDS, encode, journal, require, seal, source_hashes, testing
from catalog import canonical, catalog, routes
from distance_scores import FIELDS, key, summarize
from measure_distance import IDS, records
from paid_paths import blind
from fit_distance import MODEL
from acquire import schedule, worlds

STREAMS, RESULT = HOME / "streams.jsonl", HOME / "results.json"


def stream(s, panels, batches, paths, menu):
    spec = schedule(s)
    fork = spec["fork"]
    width = len(paths)
    groups = {}
    locations = []
    for t, plans in menu.items():
        for base in BASES:
            for k in sorted(set(plans.values())):
                pos = paths.index(canonical(base, k))
                cell = dict(first=None, prompt=False, **{w: [0]*len(FIELDS) for w in WORLDS})
                groups[key(t, base, k)] = cell
                locations.append((t, k, pos, paths.index((base, 4)), cell))

    for i in range(96):
        row = next(panels)
        if i < 16:
            continue
        drafts, sites = next(batches)
        if i <= fork:
            require(drafts == drafts[:width]*4 and sites == sites[:width]*4, "Different prefixes")
        if i < fork:
            continue
        for arm, (w, truth) in enumerate(zip(WORLDS, worlds(row, spec), strict=True)):
            offset = width*arm
            group = drafts[offset:offset+width]
            live = [sum((p-DEN*(truth >> j & 1))**2 for j, p in enumerate(d.parent)) for d in group]
            for t, k, pos, baseline, cell in locations:
                d = group[pos]
                active = d.run >= t
                if w == "return":
                    if i == fork:
                        cell["ready"] = d.h == spec["b"] and d.run < t
                    if active and cell["first"] is None:
                        cell["first"] = i-fork
                        cell["prompt"] = (cell["ready"] and 1 <= i-fork <= t and d.word == truth)
                archive = SCALE*(d.word ^ truth).bit_count() if active else 0
                row_sum = cell[w]
                row_sum[0] += 1
                row_sum[1] += active
                row_sum[2] += testing(d.run, k)
                row_sum[3] += d.run == t-1
                row_sum[4] += sites[offset+pos] != sites[offset+baseline]
                row_sum[5] += archive if active else live[pos]
                row_sum[6] += archive
    return dict(s=s, **spec, cells=groups)


def replay(write=False):
    # The public replay verifies its complete digest before truth is opened.
    issued = iter(blind())
    raw, paths, menu = records(), routes(), catalog()
    streams = [stream(s, raw, issued, paths, menu) for s in IDS]
    require(next(raw, None) is None and next(issued, None) is None, "Trailing observations")
    seal(STREAMS, journal(streams), write)
    report = summarize(streams, json.loads(MODEL.read_bytes()))
    report.update(fields=FIELDS, scale=SCALE, hashes=source_hashes(HOME, ("streams.jsonl", "blind.json",
        "tape.json", "buy_paths.py", "transfer.py", "distance_scores.py")))
    seal(RESULT, encode(report), write)
    print("Gaps", report["gaps"], report["criteria"])
    for name, row in report["paired"].items():
        print(name, row)
    for name, row in report["pooled"].items():
        print(name, row["weighted"], row["brier"], row["stable_uses"], row["shuffle_uses"], row["prompt"])
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    flags = parser.add_mutually_exclusive_group()
    flags.add_argument("--write", action="store_true")
    flags.add_argument("--check", action="store_true")
    replay(parser.parse_args().write)
