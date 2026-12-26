"""Record the stopping choices on the original and held-out calibration panels.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_landing.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 synthesize a phase test and Q34 transfer a sensor choice to a static observer
BRANCH_STATUS: OPEN
OFF_MOONSHOT: paid readings after hidden landings on finite periodic clocks
"""
from hashlib import sha256

from landing_source import (BLOCK, HOME, PANEL, TIMES, borrow, check, journal, rows,
                            seal, source_hashes)
from apparatus import draws, ring, sense, wiring
from detector import Reader, bins, forecast
from stop_policy import HORIZONS, certify

LOCK = {
    "scores.json": "40965596dcbd54f63f3f3d9ffef4ba362d059ee919a6f4cda6ea465ab04f0141",
    "earliest.json": "4f3b62df92d7d1fca96b1294279e66aae1c9cc84122563930422752b14277557",
    "STOPPING.md": "2c74d51d26ea3f7d9a3921a1cf817ae49eede2af7bde6cab4bd08fef1db5386f",
}


def sequence(panel, slot):
    cycle = ring(wiring(panel)[slot])
    where = [cycle.index(i) for i in range(22)]
    word, _, noise = draws(panel, slot)
    learner = Reader("both")
    receipt, path = sha256(), sha256()
    stops, snapshots = {}, []
    certify(stops, learner.weights, 0, path.hexdigest())
    for at in range(0, TIMES[-1], BLOCK):
        q = learner.choose()
        replies = sense(q, cycle, where, word, word, noise, at)
        paid, tape = borrow(replies, [792352, panel, slot, 0, at])
        path.update(bytes(q)+paid.tobytes())
        receipt.update(journal(tape))
        learner.accept(q, bins(paid))
        size = at+BLOCK
        p = None
        if size in TIMES:
            p = forecast(learner.weights)
            snapshots.append(dict(size=size, prediction=p, path=path.hexdigest(),
                                  tape=receipt.hexdigest()))
        certify(stops, learner.weights, size, path.hexdigest(), p)
    return dict(panel=panel, slot=slot, records=snapshots, stops=[stops[h] for h in HORIZONS])


def run(write=False):
    check(source_hashes(HOME, LOCK) == LOCK, "Follow-up protocol or prices")
    original = {(r["panel"], r["slot"]): r for r in rows("forecast.jsonl") if r["policy"] == "both"}
    out = bytearray()
    for panel in range(2*PANEL):
        for slot in range(44):
            report = sequence(panel, slot)
            if panel < PANEL:
                old = original[panel, slot]
                for a, b in zip(report["records"], old["records"], strict=True):
                    check(all(v == b[k] for k, v in a.items()), "Original path disagreement")
            out.extend(journal(report))
        if panel % 4 == 3:
            print("Stopping panel", panel+1, flush=True)
    seal("stops.jsonl", bytes(out), write)
    deps = [*LOCK, "stop_forecasts.py", "stop_policy.py", "stops.jsonl"]
    result = dict(hashes=source_hashes(HOME, deps), new_rows=PANEL*44*TIMES[-1], copies=PANEL*44,
                  new_panels=list(range(PANEL, 2*PANEL)), horizons=HORIZONS)
    seal("followup.json", result, write)
    return result
