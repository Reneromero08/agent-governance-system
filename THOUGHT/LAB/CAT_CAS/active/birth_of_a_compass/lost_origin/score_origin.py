"""Join frozen decisions to the hidden onset and failure for the first time.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_origin.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 test the measurement model and Q34 transfer predictions after phase loss
BRANCH_STATUS: OPEN
OFF_MOONSHOT: two observers of fixed-count synthetic clocks after a hidden reset
"""
from collections import Counter
from statistics import median

from origin_source import (BLOCK, BUDGET, FEE_SCALE, HOME, HORIZON, PANEL, check, digest, read,
                           rows, seal, source_hashes)
from trials_origin import clock, first, labels
from lap_law import LABELS

LOCK = "d5fac91405402fb1b0458463ea8b83a723c0ce29f46620fabbbd0e24596c88e7"


def reveal():
    check(digest("frozen.json") == LOCK, "Frozen record")
    expected = read("frozen.json")["hashes"]
    check(source_hashes(HOME, expected) == expected, "Lock inputs")
    obs = rows("choices.jsonl")
    config = read("design.json")["detected"]
    check([(v["panel"], v["slot"]) for v in obs] ==
          [(p, s) for p in range(PANEL) for s in range(44)], "Panel ordering")
    for panel in range(PANEL):
        check(sorted(clock(panel, s) for s in range(44)) == list(range(44)), "Clocks")
    for v in obs:
        address = v["panel"], v["slot"]
        monitors, types = labels(*address)
        start = first(*address)
        m = dict(zip(monitors, v["monitor"], strict=True))
        a, b = m["healthy"], m["broken"]
        for row in m.values():
            check(1 <= row["time"] <= HORIZON and row["bits"] == 2*BLOCK*row["time"]
                  and row["answer"] in ("alarm", "quiet"), "Monitor cost")
        if min(a["time"], b["time"]) < start:
            check(a["path"] == b["path"] and a["time"] == b["time"], "Early alarm mismatch")
        d = {key: dict(zip(types, v["diagnosis"][key], strict=True)) for key in LABELS}
        for key in LABELS:
            r = config[key]["r"]
            for path in d[key].values():
                check(1 <= path["time"] <= BUDGET//r and path["bits"] == 22*r*path["time"]
                      and path["answer"] in ("R", "I", "?"), "Diagnosis cost")
            if not config[key]["shape"]:
                check(d[key]["R"] == d[key]["perm"], "Shuffling changed counts")
        state = ("miss" if b["answer"] == "quiet" else
                 "early" if b["time"] < start else "timely")
        yield dict(status=state, start=start, control=a, broken=b, diagnosis=d)


def fees(bits):
    return dict(n=len(bits), total=sum(bits), mean_bits=round(sum(bits)/len(bits), 6),
                median_bits=median(bits), mean_fee=round(sum(bits)/(FEE_SCALE*len(bits)), 9))


def alarms(records):
    delays = [BLOCK*(row["broken"]["time"]+1-row["start"])
              for row in records if row["status"] == "timely"]
    return dict(healthy_alarms=sum(row["control"]["answer"] == "alarm" for row in records),
                healthy=fees([row["control"]["bits"] for row in records]),
                broken=fees([row["broken"]["bits"] for row in records]),
                results=dict(Counter(row["status"] for row in records)),
                median_delay_pairs=median(delays) if delays else None,
                delays_pairs={str(x): n for x, n in sorted(Counter(delays).items())})


def breakdown(records, key, case, brier, combined):
    answers = Counter()
    bits = []
    for row in records:
        path = row["diagnosis"][key][case]
        use = not combined or row["status"] == "timely"
        answers[path["answer"] if use else row["status"]] += 1
        bits.append((row["broken"]["bits"] if combined else 0)+(path["bits"] if use else 0))
    # Forecast one common target under every choice of diagnostic.
    # Only paths declaring a common word use a conditional prediction.
    full, count = (sum(brier[tag])/(2*brier["unit"]) for tag in ("shape", "count"))
    f = answers["R"]/len(records)
    shape_gain = dict(R=full, I=-full, perm=2*count-full)[case]
    count_gain = -count if case == "I" else count
    return dict(answers=dict(answers), fees=fees(bits), gain_full=round(f*shape_gain, 12),
                gain_counts=round(f*count_gain, 12))


def run(write=False):
    records = list(reveal())
    brier = read("transfer.json")
    result = dict(hashes=source_hashes(HOME, ["frozen.json", "transfer.json", "score_origin.py"]),
                  alarm=alarms(records), panels=PANEL)
    for combined, label in ((False, "standalone"), (True, "composite")):
        result[label] = {key: {case: breakdown(records, key, case, brier, combined)
                               for case in ("R", "I", "perm")} for key in LABELS}
    seal("scores.json", result, write)
    return result
