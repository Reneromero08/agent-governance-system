"""Meter the reader's purchases and separate learning, blind predictions and cold transfer.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn how to search for a missing joint observation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite paired phase decks with constructed search priors
"""
from collections import defaultdict
from contextlib import contextmanager
import subprocess
import sys

from bridge import HOME, INITIAL, PILOT, PROGRAM, check, decode, digest, hashes, ident, pack, preserve
from deck import measure, wiring

ARMS = ("original", "prior", "edited", "random", "shortest", "direct", "empirical")
SHAPES = {"train": {"explore": (0, 48), "validate": (1000, 32)},
          "discover": {"fresh": (2000, 128), "null": (3000, 16)},
          "follow": {"cues": (2000, 128)}}


def write_to(p, obj):
    p.stdin.write(pack(obj)+b"\n")
    p.stdin.flush()


def answer(p):
    raw = p.stdout.readline()
    check(bool(raw), "Reader stopped")
    return decode(raw)


@contextmanager
def worker(stage):
    with subprocess.Popen([sys.executable, "-B", "-s", "blind_joint.py", stage], cwd=HOME,
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
        try:
            yield proc
        finally:
            if proc.poll() is None:
                try:
                    write_to(proc, dict(pin="", packet=""))
                except BrokenPipeError:
                    pass
                proc.stdin.close()
            check(proc.wait(timeout=120) == 0, "Reader exited abnormally")


def load(p, payload, pin):
    check(digest(payload) == pin, "Bad packet at handoff")
    write_to(p, dict(pin=pin, packet=payload.decode()))
    ack = answer(p)
    check(set(ack) == {"loaded"}, "Load failed")
    return ack["loaded"]


def basket(stage, round_no):
    return {k: [wiring(round_no, start, i) for i in range(n)]
            for k, (start, n) in SHAPES[stage].items()}


def run_round(proc, stage, rd, initial, pin, prior, write):
    loaded = load(proc, initial, pin)
    env = basket(stage, rd)
    public = {k: [v["cues"][2:] if stage == "follow" else v["cues"][:2] for v in group]
              for k, group in env.items()}
    if stage == "follow":
        raw = (HOME/f"found{rd}.holo").read_bytes()
        check(digest(raw) == prior[str(rd)]["pin"], "Substituted predictions")
        public.update(file=raw.decode(), sha=digest(raw))
    write_to(proc, public)
    paid = defaultdict(set)
    ledger = defaultdict(list)
    while True:
        msg = answer(proc)
        if set(msg) == {"done"}:
            output = msg["done"]
            break
        check(set(msg) == {"buy"}, "Unauthorized signal")
        label, idx, slot, q = msg["buy"]
        if stage == "train":
            section = "explore" if label == "acquire" else "validate"
            check(label in ("acquire", "prior", "weight", "length", "trailing", "mod7", "runs"),
                  "Undeclared arm")
        else:
            who, section = label.split(".")
            check(who in ARMS and (section == "follow") == (stage == "follow"), "Unknown control")
            if stage == "follow":
                section = "cues"
        check(section in env and 0 <= idx < len(env[section]) and
              (slot in (2, 3) if stage == "follow" else slot in (0, 1)), "Unauthorized pairing")
        key = label, idx
        limit = 128 if section == "explore" else (2 if stage == "follow" else 20)
        check(len(paid[key]) < limit and (slot, q) not in paid[key], "Overspend or duplicate")
        paid[key].add((slot, q))
        value, receipt = measure(env[section][idx], slot, q)
        ledger[label].append([idx, slot, q, value, *receipt])
        write_to(proc, {"response": value})
    bill = {k: dict(purchases=len(v), shots=sum(e[4] for e in v), digest=ident(v))
            for k, v in ledger.items()}
    entry = dict(parent=pin, loaded=loaded, charges=bill)
    if stage == "follow":
        entry["replies"] = output["results"]
    else:
        raw = output["packet"].encode()
        path = ("generation" if stage == "train" else "found")+str(rd)+".holo"
        entry.update(pin=preserve(path, raw, write), bytes=len(raw))
        if stage == "train":
            entry["work"] = output["log"]
    print(stage, rd, entry.get("pin", ident(output)), sum(b["purchases"] for b in bill.values()),
          "joint observations", flush=True)
    return entry


def record(stage):
    obj = decode((HOME/(stage+".json")).read_bytes())
    check(obj["hashes"] == hashes(*obj["hashes"]), "Changed "+stage+" stage")
    return obj["stages"]


def run(stage, write):
    check(stage in SHAPES, "Bad stage")
    locked = hashes(*PROGRAM)
    out = {}
    if stage == "train":
        payload = (PILOT/"candidate.holo").read_bytes()
        pin = INITIAL
        for rd in range(1, 4):
            with worker(stage) as proc:
                out[str(rd)] = run_round(proc, stage, rd, payload, pin, {}, write)
            pin = out[str(rd)]["pin"]
            payload = (HOME/f"generation{rd}.holo").read_bytes()
        files = [f"generation{i}.holo" for i in range(1, 4)]
    else:
        packets = record("train")
        files = ["train.json"]
        prior = {}
        if stage == "follow":
            prior = record("discover")
            files.append("discover.json")
        else:
            files.extend(f"found{i}.holo" for i in range(1, 4))
        with worker(stage) as proc:
            for rd in range(1, 4):
                payload = (HOME/f"generation{rd}.holo").read_bytes()
                pin = packets[str(rd)]["pin"]
                out[str(rd)] = run_round(proc, stage, rd, payload, pin, prior, write)
    check(locked == hashes(*PROGRAM), "Producer changed during stage")
    obj = dict(hashes=hashes(*PROGRAM, *files), stages=out)
    print(stage, preserve(stage+".json", obj, write), flush=True)


if __name__ == "__main__":
    check(len(sys.argv) == 3 and sys.argv[2] in ("record", "check"), "Use stage record or check")
    run(sys.argv[1], sys.argv[2] == "record")
