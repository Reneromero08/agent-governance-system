"""Resume the sealed reader after each discovery and challenge the attribution of its choices.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 invent a reversible sensor and Q34 transfer the ability to build one
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite anonymous phase instruments, software only
"""
from copy import deepcopy
import sys
import torch

from ledger import HERE, check, decode, digest, filehash, ident, pack, pins, retain
from geometry import export_memory, import_memory, inspect_episode
from loop import cases, training, worker
from panel import Panel
from pointer import Pointer, scores
from reader import request
from verifier import description, exhaustive, kernel, statement

ROOT = "5dce4050930786285204661a31ee81b60db5a35140d095fb2bf857708ede7e31"


def snapshot(ep, stage):
    partial = dict(survey=ep["survey"], trials=[])
    if stage:
        count = 0
        for t in ep["trials"]:
            partial["trials"].append(t)
            count += int(bool(t["proof"]))
            if count == stage:
                break
    return partial


def interaction(v):
    return round(v[0]+v[3]-v[1]-v[2], 9)


def replay(write=False):
    check(filehash("decisions.json") == ROOT, "Changed decision root")
    rec = decode((HERE/"decisions.json").read_bytes())
    check(pins(*rec["hashes"]) == rec["hashes"], "Record dependencies")
    record = rec["modes"]["learned"]
    saved = (HERE/"retained.holo").read_bytes()
    episodes = import_memory(saved, record["final"])
    learned = training()["table"]
    torch.manual_seed(41204)
    initial = scores(Pointer().eval())
    overlap = [0, 0, 0, 1]
    tally = dict(programs=0, trained=0, initialized=0, simple_overlap=0,
                 changed_by_memory=0, learned_after_restart=0)
    panels = [Panel(**x) for x in cases()]
    proof_log = record["verification"]
    # Re-derive the exact prefixes without simulating the training process.
    for stage in range(3):
        before = [snapshot(e, stage) for e in episodes]
        raw = export_memory(before)
        pin = record["checkpoints"][stage]["pin"]
        check(digest(raw) == pin, "Wrong snapshot")
        if stage == 1:
            check((HERE/"after_first.holo").read_bytes() == raw, "Cold start")
        reloaded = import_memory(raw, pin)
        batch = []
        for i, (ep, end, device) in enumerate(zip(reloaded, episodes, panels, strict=True)):
            state = inspect_episode(ep)
            if state["status"] != "continue":
                continue
            target = snapshot(end, stage+1)["trials"][len(ep["trials"]):]
            n = len(target)
            check(n, "Missing continuation")
            expected = [t["word"] for t in target]
            tally["programs"] += n
            for key, v in (("trained", learned), ("initialized", initial), ("simple_overlap", overlap)):
                plan = request(v, i, ep)
                tally[key] += sum(a == b for a, b in zip(plan["words"][:n], expected, strict=True))
                if key == "trained":
                    tally["changed_by_memory"] += int(plan["changed"])
            for t in target:
                if t["proof"]:
                    check(t is target[-1], "New instrument inside unchanged stage")
                    claim = statement(description(device), state["instruments"], t["word"])
                    cases_run = exhaustive(device, state["instruments"], t["word"], t["bits"])
                    binding = dict(batch=proof_log["batches"][stage]["source"], position=len(batch),
                                   claim=ident(claim), physical=cases_run, prefix=ident(ep))
                    check(binding == proof_log["installed"][t["proof"]] and ident(binding) == t["proof"],
                          "Misbound proof")
                    batch.append(claim)
                    tally["learned_after_restart"] += int(stage > 0)
                ep["trials"].append(t)
        check(kernel(batch) == proof_log["batches"][stage], "Wrong certification")
    terminal = [statement(description(d), inspect_episode(ep)["instruments"], None)
                for d, ep in zip(panels, episodes, strict=True)]
    check(kernel(terminal) == proof_log["batches"][-1], "Obstructions")
    check(tally["programs"] == tally["trained"] and
          tally["changed_by_memory"] == sum(record["reorders"]), "Incomplete replay")
    output = dict(hashes=pins("recall.py", "decisions.json"), tally=tally,
                  initial=initial, before_interaction=interaction(initial),
                  after_interaction=interaction(learned))
    retain("recall.json", output, write)
    print(output, flush=True)


if __name__ == "__main__":
    check(sys.argv[1:] in (["record"], ["check"]), "Use record or check")
    replay(sys.argv[1] == "record")
