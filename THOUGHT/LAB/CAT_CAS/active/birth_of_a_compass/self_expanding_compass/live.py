"""Operate a fresh reader, save its certified state, or resume after a process restart.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 invent a reversible sensor and Q34 transfer the ability to build one
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite anonymous phase instruments, software only
"""
from copy import deepcopy
from pathlib import Path
import re

from evaluation import judge, tests
from geometry import export_memory, import_memory, inspect_episode
from ledger import (HERE, canonical, cells, check, decode, digest, filehash, ident, pack,
                    pins, residual)
from loop import Gate, training, worker
from reframe import cycle, device, prepare

STORE = HERE/"sessions"


def paths(name):
    check(re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,47}", name), "Use a short lowercase session name")
    check(not STORE.is_symlink(), "Redirected session directory")
    return STORE/(name+".holo"), STORE/(name+".json")


def save(name, state, ep, gate):
    holo, record = paths(name)
    STORE.mkdir(exist_ok=True)
    check(not any(p.exists() or p.is_symlink() for p in (record, holo)), "Use a new session name")
    raw = export_memory([ep])
    manifest = dict(**state, proofs=gate.receipt(),
                    hashes={holo.name: digest(raw), "../student.json": filehash("student.json"),
                            "../live.py": filehash("live.py"), "../Pulses.lean": filehash("Pulses.lean")})
    content = pack(manifest)+b"\n"
    with holo.open("xb") as f:
        f.write(raw)
    with record.open("xb") as f:
        f.write(content)
    check(record.read_bytes() == content and holo.read_bytes() == raw, "Save interrupted")
    return digest(content)


def verify_existing(d, ep):
    # A verifier may access the simulated panel description. It sends no
    # secret masks to the worker. Recheck every stored instrument afresh.
    obs = ep["survey"]
    check(obs["lines"] == d.size and obs["response"] == [n for _, n in d.wires] and
          obs["public"] == canonical(d.token(x) for x in d.pilots), "Panel mismatch")
    gate = Gate()
    rebuilt = dict(survey=obs, trials=[])
    for trial in ep["trials"]:
        if trial["proof"] is not None:
            draft = dict(trial, proof=None)
            gate.install([(d, rebuilt, draft)])
            check(draft == trial, "Changed installation certificate")
        else:
            w = trial["word"]
            if not residual(obs["response"], w):
                a = 0
                for j in w:
                    a ^= d.wires[j][0]
                bits = sum(((x & a).bit_count() % 2) << i for i, x in enumerate(d.pilots))
                check(bits == trial["bits"], "Altered redundant trial")
            rebuilt["trials"].append(trial)
    check(ep == rebuilt, "Broken history")
    return gate


def restore(name, pin):
    holo, record = paths(name)
    check(not record.is_symlink() and not holo.is_symlink(), "Redirected checkpoint")
    content = record.read_bytes()
    check(digest(content) == pin, "Incorrect receipt pin")
    m = decode(content)
    h = m.pop("hashes")
    check(h["../student.json"] == filehash("student.json") and
          h["../Pulses.lean"] == filehash("Pulses.lean") and
          h["../live.py"] == filehash("live.py"), "Updated controller")
    ep, = import_memory(holo.read_bytes(), h[holo.name])
    panel = device(m["condition"])
    gate = verify_existing(panel, ep)
    if inspect_episode(ep)["status"] != "continue":
        gate.complete([panel], [ep])
    check(gate.receipt() == m.pop("proofs"), "Proof receipt differs")
    # A new session starts with unrelated loan contents.
    panel.dirt.seed(int(pin, 16))
    return panel, ep, gate, m


def status(ep):
    data = inspect_episode(ep)
    n = cells(data["labels"])
    pairs = sum(a == b for j, a in enumerate(data["labels"]) for b in data["labels"][:j])
    return f"{n} classes, {pairs} unresolved pilot pairs"


def show(before, after):
    left, right = [inspect_episode(e) for e in (before, after)]
    if len(left["instruments"]) == len(right["instruments"]):
        print("No additional verified distinction in this queue.")
        return
    pair = next((j, i) for i, x in enumerate(left["labels"]) for j in range(i)
                if x == left["labels"][j] and right["labels"][i] != right["labels"][j])
    print("Installed", right["instruments"][-1], "after the kernel and all-loan audit.")
    print("Previously tied handles", *pair, "now separate.", status(after))


def interact(args):
    training()
    if args.mode == "resume":
        d, ep, gate, state = restore(args.name, args.pin)
        print("Verified retained bank.", status(ep))
    else:
        config = dict(size=args.lines, seed=args.seed, public_bits=args.public, sealed=args.sealed)
        d = device(config)
        ep = dict(survey=d.survey(), trials=[])
        print("Initial observations.", status(ep), flush=True)
        proposals = prepare([ep], False)
        queue, diagnosis = proposals["proposals"]["student"][0]
        print("Independent stable drafts before and after the second batch",
              diagnosis["initial"], diagnosis["combined"], "of", diagnosis["capacity"])
        print("Alternative calibration columns examined", diagnosis["enumerated"])
        gate = Gate()
        state = dict(condition=config, queue=queue, diagnosis=diagnosis, charges=[])
    was_open = inspect_episode(ep)["status"] == "continue"
    for _ in range(args.steps):
        if inspect_episode(ep)["status"] != "continue" or not state["queue"]:
            break
        before = deepcopy(ep)
        cycle([d], [ep], [state["queue"]], gate)
        handoff = export_memory([ep])
        ep, = import_memory(handoff, digest(handoff))
        show(before, ep)
    state["charges"].append(d.receipt())
    result = inspect_episode(ep)["status"]
    if result != "continue" and was_open:
        gate.complete([d], [ep])
    print("Physical shots", sum(x["shots"] for x in state["charges"]),
          "across", len(state["charges"]), "sessions.")
    if result != "continue" or not state["queue"]:
        print(result if result != "continue" else "Budget exhausted. Remaining capacity unknown.")
        fresh = device(state["condition"])
        queries, labels = tests(fresh, ep)
        raw = export_memory([ep])
        decisions, = worker(dict(geometry=raw.decode(), pin=digest(raw), queries=[queries]))
        outcome = judge(fresh, ep, labels, decisions, state["condition"])
        print("Unseen pairs split", outcome["full"], "of", outcome["queries"],
              "with", outcome["possible"], "attainable. False splits", outcome["false_splits"])
        print("Deployment shots", outcome["scored_tape"]["shots"])
    else:
        print("Additional questions remain.")
    if args.save:
        pin = save(args.save, state, ep, gate)
        print("python -B expand.py resume", args.save, pin)
