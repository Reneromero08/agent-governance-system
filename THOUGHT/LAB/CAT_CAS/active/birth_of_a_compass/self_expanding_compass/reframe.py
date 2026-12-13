"""Re-search after an observed shortage of independent experiments. No test-time labels.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 invent a reversible sensor and Q34 transfer the ability to build one
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite anonymous phase instruments, software only
"""
from collections import Counter
from random import Random
import subprocess
import sys

from evaluation import judge, tests, totals
from geometry import export_memory, import_memory, inspect_episode
from ledger import HERE, cells, check, decode, digest, filehash, ident, pack, pins, retain
from loop import Gate, attempt, training, worker
from mixed import STUDENT_PIN, after_survey, compare
from panel import Panel
from reader import prioritize
from relearn import basis, rotate


def schedule():
    cases = [dict(size=d, seed=1913100+100*j+i, public_bits=1, sealed=i >= 12)
             for j, d in enumerate((7, 8, 10)) for i in range(16)]
    Random(197121).shuffle(cases)
    return cases


def device(args):
    n, seed = args["size"], args["seed"]
    if n == 7:
        pairs = [(i, j) for i in range(3) for j in range(3, 7)]
    elif n == 8:
        pairs = [(i, i ^ b) for i in range(8) for b in (1, 2, 4) if i < i ^ b]
    else:
        check(n == 10, "Use 7, 8 or 10 lines")
        pairs = ([(j+i, j+(i+1) % 5) for j in (0, 5) for i in range(5)]
                 + [(i, i+5) for i in range(5)])
    # Reuse the anonymous pilots and physical tape, replacing the wiring.
    d = Panel(6, seed, args["public_bits"])
    d.size, d.wires = n, []
    rng = Random(seed+447808)
    mix = basis(n, rng)
    offsets = [rng.randrange(16) for _ in mix]
    for i, j in pairs:
        signal = rng.randrange(16)
        if args["sealed"]:
            signal = offsets[i] ^ offsets[j]
            for m in d.public:
                if rng.getrandbits(1):
                    signal ^= m
        d.wires.append((signal, mix[i] ^ mix[j]))
    rng.shuffle(d.wires)
    return d


def prepare(initial, compare_all):
    check(filehash("student.json") == STUDENT_PIN, "Changed frozen weights")
    raw = export_memory(initial)
    payload = dict(pin=digest(raw), survey=raw.decode(), compare=compare_all,
                   student=(HERE/"student.holo").read_text())
    if compare_all:
        payload.update(old=(HERE/"pointer.holo").read_text())
    proc = subprocess.run([sys.executable, "-B", "-s", str(HERE/"frames.py")],
                          input=pack(payload), capture_output=True, timeout=180, cwd=HERE)
    check(proc.returncode == 0, proc.stderr.decode()[-900:])
    proposals = decode(proc.stdout)
    student = decode((HERE/"student.json").read_bytes())
    check(proposals["tables"]["student"] == student["learned"], "Policy mismatch")
    return proposals


def cycle(devices, eps, queues, gate, direct=False):
    # At most one installation per device before the next serialization.
    pending = []
    for d, ep, queue in zip(devices, eps, queues, strict=True):
        state = inspect_episode(ep)
        if not direct:
            queue[:] = prioritize(queue, state["instruments"], len(d.wires))
        while queue and inspect_episode(ep)["status"] == "continue":
            trial = attempt(d, ep, queue.pop(0))
            if trial is not None:
                pending.append((d, ep, trial))
                break
    if gate is not None:
        gate.install(pending)
    return pending


def acquire():
    base = [device(args) for args in schedule()]
    initial = [dict(survey=d.survey(), trials=[]) for d in base]
    plans = prepare(initial, True)
    pending_digest = ident(plans)
    arms = list(plans["proposals"])
    queues = {key: [x[0] for x in plans["proposals"][key]] for key in arms}
    diagnoses = {key: [x[1] for x in plans["proposals"][key]] for key in arms}
    replicas = {key: [after_survey(d) for d in base] for key in arms}
    packets = {key: export_memory(initial) for key in arms}
    stages = []
    gate = Gate()
    for j in range(3):
        current, candidates = {}, []
        for key in arms:
            eps = import_memory(packets[key], digest(packets[key]))
            candidates.extend(cycle(replicas[key], eps, queues[key], None, key == "algebra"))
            current[key] = eps
        gate.install(candidates)
        packets = {key: export_memory(v) for key, v in current.items()}
        stages.append({k: digest(v) for k, v in packets.items()})
        print("Kernel round", j+1, len(candidates), flush=True)
        if not candidates:
            break
    terminal = gate.complete([d for k in arms for d in replicas[k]],
                             [e for k in arms for e in current[k]])
    records = dict(stages=stages, terminal=terminal, verification=gate.receipt(), cases=schedule(),
                   proposal_digest=pending_digest, tables=plans["tables"], diagnoses=diagnoses,
                   costs={k: [d.receipt() for d in replicas[k]] for k in arms})
    return records, packets


def assess(key, raw, record):
    pin = record["stages"][-1][key]
    eps = import_memory(raw, pin)
    ds = [device(args) for args in schedule()]
    requests, labels = zip(*(tests(d, e) for d, e in zip(ds, eps, strict=True)), strict=True)
    actions = worker(dict(geometry=raw.decode(), pin=pin, queries=requests))
    rows = []
    for inputs in zip(ds, eps, labels, actions, schedule(), strict=True):
        row = judge(*inputs)
        check(row["tests"] <= 8, "Charge exceeded")
        if row["terminal"] == "continue":
            row["terminal"] = "proposal queue spent"
        rows.append(row)
    diagnosis = record["diagnoses"][key]
    return dict(open=totals([x for x in rows if not x["sealed"]]),
                sealed=totals([x for x in rows if x["sealed"]]),
                separation=[x["full"] for x in rows if not x["sealed"]],
                families={str(n): totals([x for x in rows if not x["sealed"] and x["size"] == n])
                          for n in (7, 8, 10)},
                decision_digest=ident(actions), cases_digest=ident(rows),
                alarms=sum(s.get("alarm", False) for s in diagnosis),
                enumerated=sum(s.get("enumerated", 0) for s in diagnosis),
                stable_rank=sum(s.get("combined", 0) for s in diagnosis),
                pre_rank=sum(s.get("initial", 0) for s in diagnosis),
                acquisition={k: sum(x[k] for x in record["costs"][key]) for k in ("shots", "pulses")},
                deployment={k: sum(x["scored_tape"][k] for x in rows) for k in ("shots", "pulses")})


def run(write=False):
    training()
    files = ("reframe.py", "frames.py", "REFRAME.md", "mixed_results.json", "student.json",
             "challenge_reader.py", "Pulses.lean", "reader.py", "loop.py", "evaluation.py",
             "verifier.py", "mixed.py", "training.json")
    deps = pins(*files)
    record, packets = acquire()
    check(deps == pins(*files), "Changed during capture")
    for a, b in zip(record["diagnoses"]["student"], record["diagnoses"]["fixed"], strict=True):
        check(a["initial"] == b["initial"] and a["alarm"] == b["alarm"], "Unmatched first batch")
    retain("adapted.holo", packets["student"], write)
    record["hashes"] = {**deps, **pins("adapted.holo")}
    key = retain("frame_decisions.json", record, write)
    print("Locked", key, flush=True)
    scores = {k: assess(k, raw, record) for k, raw in packets.items()}
    out = dict(hashes={"frame_decisions.json": key}, scores=scores, versus=compare(scores))
    print("Outcome", retain("frame_results.json", out, write))
    for k, r in scores.items():
        print(k, r["open"]["split"], r["open"]["complete"], r["open"]["installed"],
              r["pre_rank"], r["stable_rank"], r["acquisition"], out["versus"].get(k), flush=True)


if __name__ == "__main__":
    check(sys.argv[1:] in (["record"], ["check"]), "Use record or check")
    run(sys.argv[1] == "record")
