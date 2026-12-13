"""Compare learned and explicit readout policies under a fresh invertible loan mixing.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 invent a reversible sensor and Q34 transfer the ability to build one
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite anonymous phase instruments, software only
"""
from copy import copy, deepcopy
from random import Random
from statistics import mean
import subprocess
import sys

from challenge_reader import CAP
from evaluation import judge, tests, totals
from geometry import export_memory, import_memory, inspect_episode
from ledger import HERE, check, decode, digest, filehash, ident, pack, pins, retain, span
from loop import Gate, attempt, training, worker
from panel import Panel
from reader import prioritize
from relearn import basis, rotate

STUDENT_PIN = "7b8657fd594f003925193d2d2143fc25504775027d3ecd688a56a4eb156c81af"


def schedule():
    conditions = [dict(size=d, seed=1097100+100*j+i, public_bits=1, sealed=i >= 12)
                  for j, d in enumerate((6, 8, 10)) for i in range(16)]
    Random(121).shuffle(conditions)
    return conditions


def device(condition):
    d = Panel(**condition)
    mix = basis(d.size, Random(3125111+condition["seed"]))
    check(span(mix) == d.size, "Noninvertible challenge")
    d.wires = [(a, rotate(b, mix)) for a, b in d.wires]
    return d


def plan(geometry, info):
    payload = pack(dict(survey=geometry.decode(), pin=digest(geometry),
                        student=(HERE/"student.holo").read_text(),
                        old=(HERE/"pointer.holo").read_text()))
    proc = subprocess.run([sys.executable, "-B", "-s", str(HERE/"challenge_reader.py")],
                          input=payload, capture_output=True, timeout=180, cwd=HERE)
    check(proc.returncode == 0, proc.stderr.decode()[-900:])
    data = decode(proc.stdout)
    check(data["tables"]["student"] == info["learned"] and
          data["tables"]["initial"] == info["initial"] and
          data["tables"]["original"] == training()["table"], "Wrong proposal table")
    return data


def after_survey(panel):
    replica = copy(panel)
    replica.dirt = deepcopy(panel.dirt)
    replica.pre, replica.post = panel.pre.copy(), panel.post.copy()
    replica.totals = panel.totals.copy()
    return replica


def collect(info):
    base = [device(args) for args in schedule()]
    initial = [dict(survey=d.survey(), trials=[]) for d in base]
    geometry = export_memory(initial)
    data = plan(geometry, info)
    arms = list(data["plans"])
    # Each arm gets a separate replica at the same point after calibration.
    devices = {k: [after_survey(d) for d in base] for k in arms}
    packets = {k: geometry for k in arms}
    queues = deepcopy(data["plans"])
    gates = Gate()
    stages = []
    for j in range(3):
        current, pending = {}, []
        for k in arms:
            episodes = import_memory(packets[k], digest(packets[k]))
            current[k] = episodes
            for d, ep, queue in zip(devices[k], episodes, queues[k], strict=True):
                state = inspect_episode(ep)
                if not queue or state["status"] != "continue":
                    continue
                # Reorder just the unspent proposals using the installed bank.
                if k != "algebra":
                    queue[:] = prioritize(queue, state["instruments"], len(d.wires))
                while queue and inspect_episode(ep)["status"] == "continue":
                    trial = attempt(d, ep, queue.pop(0))
                    if trial is not None:
                        pending.append((d, ep, trial))
                        break
        if pending:
            gates.install(pending)
        for k in arms:
            packets[k] = export_memory(current[k])
        stages.append(dict(installed=len(pending), pins={k: digest(v) for k, v in packets.items()}))
        print("Acquisition", j+1, len(pending), flush=True)
        if not pending:
            break
    terminal = gates.complete([d for k in arms for d in devices[k]],
                              [ep for k in arms for ep in current[k]])
    for k in arms:
        check(all(len(ep["trials"]) <= CAP for ep in current[k]), "Trial cap")
    constants = dict(proposals=ident(data), tables=data["tables"], conditions=schedule(),
                     survey=digest(geometry), stages=stages, terminal=terminal,
                     verification=gates.receipt(),
                     tapes={k: [d.receipt() for d in devices[k]] for k in arms})
    return constants, packets


def evaluate(key, raw, record):
    stages = record["stages"]
    pin = stages[-1]["pins"][key]
    eps = import_memory(raw, pin)
    ds = [device(args) for args in schedule()]
    queries, hidden = zip(*(tests(d, e) for d, e in zip(ds, eps, strict=True)), strict=True)
    decisions = worker(dict(geometry=raw.decode(), pin=pin, queries=queries))
    rows = []
    for fields in zip(ds, eps, hidden, decisions, schedule(), strict=True):
        row = judge(*fields)
        if row["terminal"] == "continue":
            row["terminal"] = "proposal queue spent"
        rows.append(row)
    return dict(open=totals([r for r in rows if not r["sealed"]]),
                sealed=totals([r for r in rows if r["sealed"]]),
                separation=[r["full"] for r in rows if not r["sealed"]],
                tests=[r["tests"] for r in rows if not r["sealed"]],
                cases_digest=ident(rows), decisions=ident(decisions),
                acquisition={key2: sum(t[key2] for t in record["tapes"][key])
                             for key2 in ("shots", "pulses")},
                deployment={key2: sum(r["scored_tape"][key2] for r in rows)
                            for key2 in ("shots", "pulses")})


def compare(results):
    for k, r in results.items():
        check(r["open"]["queries"] == 28*36 and r["sealed"]["queries"] == 28*12,
              "Unbalanced evaluation")
        check(r["sealed"]["installed"] == 0 and r["open"]["false_splits"] == 0,
              "Invalid decision")
    out = {}
    for k in results:
        if k == "student":
            continue
        delta = [a-b for a, b in zip(results["student"]["separation"],
                                     results[k]["separation"], strict=True)]
        out[k] = dict(wins=sum(d > 0 for d in delta), losses=sum(d < 0 for d in delta),
                      ties=delta.count(0), difference=sum(delta), mean_gap=round(mean(delta)/28, 8))
    return out


def run(write=False):
    check(filehash("student.json") == STUDENT_PIN, "Changed follow-up")
    training()
    student = decode((HERE/"student.json").read_bytes())
    check(pins(*student["hashes"]) == student["hashes"], "Changed lesson")
    deps = pins("mixed.py", "challenge_reader.py", "student.json", "decisions.json",
                "training.json", "evaluation.py", "reader.py", "loop.py", "verifier.py", "Pulses.lean")
    record, packets = collect(student)
    check(deps == pins(*deps), "Changed while acquiring")
    retain("mixed.holo", packets["student"], write)
    record["hashes"] = {**deps, **pins("mixed.holo")}
    key = retain("mixed_decisions.json", record, write)
    print("All choices fixed", key, flush=True)
    scores = {k: evaluate(k, raw, record) for k, raw in packets.items()}
    result = dict(hashes={"mixed_decisions.json": key}, scores=scores, versus=compare(scores))
    print("Outcome", retain("mixed_results.json", result, write), flush=True)
    for k, r in scores.items():
        print(k, r["open"]["split"], r["open"]["complete"], r["open"]["installed"],
              r["acquisition"], result["versus"].get(k), flush=True)


if __name__ == "__main__":
    check(sys.argv[1:] in (["record"], ["check"]), "Use record or check")
    run(sys.argv[1] == "record")
