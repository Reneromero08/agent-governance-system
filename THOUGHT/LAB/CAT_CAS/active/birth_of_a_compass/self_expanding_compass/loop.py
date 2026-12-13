"""Separate observation, proposal, certification, adoption and the next question.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 invent a reversible sensor and Q34 transfer the ability to build one
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite anonymous phase instruments, software only
"""
from copy import deepcopy
from random import Random
import subprocess
import sys

from geometry import export_memory, import_memory, inspect_episode, SCHEMA_HASH
from ledger import (HERE, LIMIT, add_reading, cells, check, decode, digest, filehash, ident,
                    legal, pack, pins, residual)
from panel import Panel
from pointer import algebra, SOURCE
from verifier import (AUDITOR, description, exhaustive, kernel, statement, version)

TRAINING = "9d8c3d51af542cb84240d3fbe494b7c8496b0c769e852f26d041253202e54ddb"
MODES = ("learned", "erased", "algebra", "matched")


def training():
    check(filehash("training.json") == TRAINING, "New training run")
    data = decode((HERE/"training.json").read_bytes())
    check(pins(*data["hashes"]) == data["hashes"], "Changed policy or source")
    check(data["engine"] == SOURCE and data["schema"] == SCHEMA_HASH, "Upstream code changed")
    return data


def cases():
    # Test seed and condition never cross into the reader.
    schedule = []
    for j, size in enumerate((6, 8, 10)):
        for i in range(12):
            schedule.append(dict(size=size, seed=913000+100*j+i,
                                 public_bits=1+((i+j) % 3), sealed=i >= 8))
    Random(90240).shuffle(schedule)
    return schedule


def worker(message):
    proc = subprocess.run([sys.executable, "-B", "-s", str(HERE/"reader.py")],
                          input=pack(message), capture_output=True, timeout=120, cwd=HERE)
    check(proc.returncode == 0, proc.stderr.decode()[-900:])
    return decode(proc.stdout)


def plans(mode, raw, pin, scheduled=None):
    episodes = import_memory(raw, pin)
    if mode in ("learned", "erased"):
        message = dict(geometry=raw.decode(), pin=pin, mode=mode,
                       policy=(HERE/"pointer.holo").read_text())
        output = worker(message)
        expected = training()["table" if mode == "learned" else "erased"]
        check(output["table"] == expected, "Wrong weights after restart")
        return output["plans"]
    moves = []
    for i, ep in enumerate(episodes):
        if mode == "algebra":
            words = algebra(ep["survey"])
        else:
            check(mode == "matched", "Bad comparison")
            rng = Random(800000+i)
            buttons = range(len(ep["survey"]["response"]))
            words = [rng.sample(buttons, length) for length in scheduled[i]]
        moves.append(dict(words=words[len(ep["trials"]):], changed=False))
    return moves


class Gate:
    def __init__(self):
        self.batches = []
        self.installed = {}
        self.version = version()

    def install(self, pending):
        if not pending:
            return
        # All drafts in this round stay outside the bank until every check passes.
        claims, physical = [], []
        for device, ep, trial in pending:
            bank = inspect_episode(ep)["instruments"]
            claims.append(statement(description(device), bank, trial["word"]))
            physical.append(exhaustive(device, bank, trial["word"], trial["bits"]))
        receipt = kernel(claims)
        self.batches.append(receipt)
        for i, (_, ep, trial) in enumerate(pending):
            binding = dict(batch=receipt["source"], position=i, claim=receipt["claims"][i],
                           physical=physical[i], prefix=ident(ep))
            key = ident(binding)
            self.installed[key] = binding
            trial["proof"] = key
            ep["trials"].append(trial)

    def complete(self, devices, episodes):
        claims = []
        for d, ep in zip(devices, episodes, strict=True):
            state = inspect_episode(ep)
            if state["status"] in ("span exhausted", "pilots separated"):
                claims.append(statement(description(d), state["instruments"], None))
        if claims:
            self.batches.append(kernel(claims))
        return len(claims)

    def receipt(self):
        return dict(compiler=self.version, auditor=AUDITOR, batches=self.batches, installed=self.installed)


def attempt(device, ep, word):
    obs = ep["survey"]
    prior = inspect_episode(ep)["labels"]
    pair = device.measure(word)
    trial = dict(word=word, bits=None, proof=None)
    if residual(obs["response"], word) == 0:
        check(pair[0] == pair[1], "Repeatability failed")
        trial["bits"] = pair[0]
        if cells(add_reading(prior, pair[0])) > cells(prior):
            return trial
    ep["trials"].append(trial)
    return None


def experiment(mode, scheduled=None):
    devices = [Panel(**condition) for condition in cases()]
    episodes = [dict(survey=d.survey(), trials=[]) for d in devices]
    gate = Gate()
    checkpoints, changed = [], []
    first, first_pin = None, None
    for stage in range(4):
        raw = export_memory(episodes)
        key = digest(raw)
        checkpoints.append(dict(pin=key, bytes=len(raw)))
        if stage == 1:
            first, first_pin = raw, key
        # Capacity at most three additional independent binary coordinates.
        # The learner never sees this bound, or the scorer's data labels.
        episodes = import_memory(raw, key)
        if stage == 3 or all(inspect_episode(e)["status"] != "continue" for e in episodes):
            break
        program_lists = plans(mode, raw, key, scheduled)
        pending = []
        reorders = 0
        for d, ep, plan in zip(devices, episodes, program_lists, strict=True):
            reorders += int(plan["changed"])
            for word in plan["words"]:
                if inspect_episode(ep)["status"] != "continue":
                    break
                trial = attempt(d, ep, word)
                if trial is not None:
                    pending.append((d, ep, trial))
                    break
        changed.append(reorders)
        if not pending:
            break
        gate.install(pending)
    check(first is None or digest(first) == first_pin, "Changed checkpoint")
    terminal = gate.complete(devices, episodes)
    padding = 0
    if mode == "matched":
        # Spend any unused part of the predetermined schedule after stopping.
        # Neither the bank nor the decisions can use these surplus readings.
        for j, (d, ep) in enumerate(zip(devices, episodes, strict=True)):
            rng = Random(800000+j)
            for i, n in enumerate(scheduled[j]):
                w = rng.sample(range(len(d.wires)), n)
                if i < len(ep["trials"]):
                    check(ep["trials"][i]["word"] == w, "Changed sham schedule")
                else:
                    d.measure(w)
                    padding += 1
    final = export_memory(episodes)
    details = dict(checkpoints=checkpoints, reorders=changed, terminal=terminal, padding=padding,
                   tape=[d.receipt() for d in devices], verification=gate.receipt(),
                   final=digest(final), bytes=len(final))
    if mode == "learned":
        check(first is not None, "No successful transfer to continue")
    return final, first, details


def lengths(episodes):
    return [[len(t["word"]) for t in ep["trials"]] for ep in episodes]
