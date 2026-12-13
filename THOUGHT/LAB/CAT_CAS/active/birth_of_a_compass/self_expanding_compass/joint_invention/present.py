"""Keep the hidden laws and restoration receipts on the other side of a closed protocol.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, construct a joint phase observation from measured ambiguities
BRANCH_STATUS: OPEN
OFF_MOONSHOT: reversible two-frame software decks with exact histograms
"""
from random import Random
import subprocess
import sys

from base_joint import BOOK, HERE, check, decode, digest, hashes, ident, keep, load, pack

SEALED = "c3ce0e9a978ed3477ff4f4e7079e2f46430c0c812a7049faebede3dcc4cab9c2"


def worlds():
    batch = []
    for family in (0, 1):
        for law in range(448):
            seed = 77000000+1000*family+law
            rng = Random(seed)
            x = rng.randrange(64)
            y = x ^ (1 << rng.randrange(6))
            extra = rng.sample([c for c in range(64) if c not in (x, y)], 2)
            batch.append(dict(seed=seed, family=family, rule=law if law < 384 else None,
                              cues=[x, y]+extra, sign=[rng.randrange(2) for _ in range(4)]))
    Random(76631007).shuffle(batch)
    return batch


def rows(env, slot):
    if env["rule"] is None:
        return list(range(256))
    axis, shift = divmod(env["rule"], 64)
    u = env["cues"][slot]
    mode = BOOK[env["family"]][(((u << axis) | (u >> (6-axis))) & 63) ^ shift]
    return [x for x in range(256) if (mode & x).bit_count() % 2 == env["sign"][slot]]


def measure(domain, table, seed):
    rng = Random(seed)
    before, after = bytearray(), bytearray()
    total = 0
    for x in domain:
        loan = rng.getrandbits(1)
        before.append(loan)
        meter = 0
        for turn in range(2):
            meter ^= loan
            loan ^= table >> x & 1
            meter ^= loan
            loan ^= table >> x & 1
            if not turn:
                total += 1-2*meter
        after.append(loan+2*meter)
    check(before == after, "Failed restoration")
    return total, digest(before), digest(after)


def send(p, obj):
    p.stdin.write(pack(obj)+b"\n")
    p.stdin.flush()


def receive(p):
    msg = p.stdout.readline()
    check(bool(msg), "Cold worker stopped")
    return decode(msg)


def run(stage, write, previous=None):
    check(stage in ("lock", "resume"), "Bad mode")
    seal = load("sealed.json", SEALED)
    inputs = ["present.py", "sealed.json", "reader.holo"]
    if stage == "resume":
        locked = load("locked.json", previous)
        inputs.extend(["locked.json", "rules.holo"])
    before = hashes(*inputs)
    batch = worlds()
    bills = []
    with subprocess.Popen([sys.executable, "-B", "-s", "remote_joint.py", stage], cwd=HERE,
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE) as p:
        send(p, dict(reader=(HERE/"reader.holo").read_text(), pin=seal["pin"]))
        check(receive(p) == dict(tables=seal["output"]["tables"]), "Wrong weights")
        if stage == "lock":
            send(p, dict(pairs=[dict(family=w["family"], cues=w["cues"][:2]) for w in batch]))
        else:
            send(p, dict(packet=(HERE/"rules.holo").read_text(), pin=locked["packet"],
                         future=[w["cues"][2:] for w in batch]))
        for i, world in enumerate(batch):
            events = []
            while True:
                msg = receive(p)
                if msg == {"next": i+1}:
                    break
                check(set(msg) == {"purchase"}, "Unexpected query")
                slot, table = msg["purchase"]
                check(type(slot) is int and type(table) is int and 0 <= table < 1 << 256 and
                      ((stage == "lock" and slot in (0, 1) and len(events) < 20) or
                       (stage == "resume" and slot == 2+len(events) and slot <= 3)), "Invalid query")
                pairs = rows(world, slot)
                seed = world["seed"]*128+32*slot+len(events)
                total, pre, post = measure(pairs, table, seed)
                events.append([slot, table, total, len(pairs), pre, post])
                send(p, dict(observation=total))
            bills.append(events)
        answer = receive(p)
        check(p.wait(timeout=90) == 0, "Interrupted inference")
    check(before == hashes(*inputs), "Evaluation drift")
    result = dict(hashes=before, trials=len(batch), batch=ident(batch), receipts=ident(bills),
                  requests=sum(map(len, bills)), shots=sum(item[3] for b in bills for item in b))
    if stage == "lock":
        raw = answer["packet"].encode()
        result["packet"] = keep("rules.holo", raw, write)
        result["hashes"].update(hashes("rules.holo"))
        sha = keep("locked.json", result, write)
    else:
        result["answers"] = answer["answers"]
        sha = keep("cold.json", result, write)
    print(stage, result["requests"], result["shots"], sha, flush=True)


if __name__ == "__main__":
    check(sys.argv[1] in ("record", "check"), "Use record or check")
    run("lock", sys.argv[1] == "record")
