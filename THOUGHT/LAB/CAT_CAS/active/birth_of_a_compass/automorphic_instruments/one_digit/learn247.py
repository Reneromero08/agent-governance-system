"""Run the isolated experimental reader on early one-bit replies only.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh learn247.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 learn when to withdraw an intervention assumption
BRANCH_STATUS: OPEN
OFF_MOONSHOT: anonymous challenge of a simulated uncertainty panel
OFF-FRAME: classify finite responses on archived numerical levels
"""
from bound235 import pins
from grade246 import saved
from learn246 import FILE, answers, interact, lessons, projected
from peel227 import digest, encoded, mode, need, save

LEARN = "learned247.json"
WORKER = "blind247.py"
SOURCES = ("PLAN247.md", "learn247.py", WORKER, "learn246.py", FILE, "train245.py")
WORLDS = ("clean", "swap", "priority", "interior", "inhibitor", "crossover")
WIDTH = 14


def sockets(layout):
    # Last address in this physical tuple is a normally inactive replica.
    return [layout.index(k) for k in (4, 5, 6, 7)]


def actual(world, request, row):
    """The teacher can remap a request, never enlarge the initial boxes."""
    x, y, p, spare = (bool(request >> j & 1) for j in range(4))
    if world == "swap" or (world == "crossover" and row % 2):
        x, p = p, x
    elif world == "priority" and p:
        x = False
    elif world == "interior" and p and not y:
        x = False
    elif world == "inhibitor" and spare:
        x = False
    elif world not in WORLDS:
        raise ValueError(world)
    return int(x) + 2*int(y) + 4*int(p)


def sample():
    old = saved()
    seed, edges, sha, tape = lessons()
    raw = answers(seed, edges)
    need(digest(encoded(raw)) == old["answers"], "Training truth changed")
    order = old["cases"]["full"]
    truth = [tuple(not n for n in raw[i]) for i in order]
    panel = old["sessions"]["full14"]
    need([t[0] for t in truth] == panel["baseline"], "Wrong row order")
    return truth, panel["layout"], sha, tape


def simulate(world, truth, layout, reader=None):
    """The primary route uses an isolated process. Shuffles replay that code locally."""
    initial = [t[0] for t in truth]
    width = len(layout)
    addresses = sockets(layout)
    trace = []
    paid = {(i, 0): b for i, b in enumerate(initial)}

    def reply(msg):
        i, mask = msg
        need(type(i) is type(mask) is int and 0 <= i < len(truth)
             and 0 < mask < (1 << width) and (i, mask) not in paid, "Invalid paid request")
        v = truth[i][actual(world, projected(mask, addresses), i)]
        trace.append([i, mask, int(v)])
        paid[i, mask] = v
        return v

    if reader is None:
        record = interact(WORKER, [width, initial], reply)
    else:
        record = reader(width, initial, lambda i, mask: reply([i, mask]))
    need(record["trace"] == trace, "Missing or invented observation")
    found = record["actions"]
    need(found == sorted(set(found)) and all(type(i) is int and 0 <= i < width for i in found),
         "Action outside anonymous panel")
    rev, cross = record["reversal"], record["crossing"]
    if rev is not None:
        i, a, b = rev
        need(a != b and a & b == a and paid[i, a] and not paid[i, b], "Invalid reversal")
    if cross is not None:
        i, j, a, b = cross
        need(paid[i, a] and not paid[i, b] and not paid[j, a] and paid[j, b], "Invalid crossing")
    # Discovery must be witnessed, even when the fourth button is inhibitory.
    support = {}
    for k in found:
        bit = 1 << k
        for (i, m), v in paid.items():
            if not m & bit and (i, m | bit) in paid and paid[i, m | bit] != v:
                support[k] = [i, m, m | bit, int(v)]
                break
    need(len(support) == len(found), "Unwitnessed address")
    ts = {(i, m): j for j, (i, m, _) in enumerate(trace, 1)}
    ts.update({(i, 0): 0 for i in range(len(initial))})
    masks = {0}
    for k in found:
        masks |= {m | 1 << k for m in masks}
    unresolved = [i for i, b in enumerate(initial) if not b]
    complete = all((i, m) in paid for m in masks for i in unresolved)
    return dict(actions=found, tree=record["tree"], reversal=rev, crossing=cross,
                reversal_paid_at=max(ts[rev[0], m] for m in rev[1:]) if rev else None,
                pivots=support, questions=len(trace), presses=sum(m.bit_count() for _, m, _ in trace),
                clear_rows_probed=len({i for i, _, _ in trace if initial[i]}),
                subcube_paid=complete, trace_sha256=digest(encoded(trace)))


def calibrate():
    truth, layout, sha, tape = sample()
    outcomes = {}
    for world in WORLDS:
        d = simulate(world, truth, layout)
        outcomes[world] = d
        print(world, "questions", d["questions"], "presses", d["presses"], "actions", d["actions"],
              "reversal", d["reversal"], "crossing", d["crossing"], "complete", d["subcube_paid"],
              flush=True)
    return dict(inputs=pins(*SOURCES), wave=sha, tape=tape, layout=layout, worlds=outcomes,
                rows=len(truth), warnings=sum(not t[0] for t in truth))


if __name__ == "__main__":
    write = mode()
    save(LEARN, encoded(calibrate()), write)
