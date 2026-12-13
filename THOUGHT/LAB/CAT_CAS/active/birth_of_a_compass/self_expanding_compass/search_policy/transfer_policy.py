"""Compare paid searches and isolate cold inference from raw response rows and training.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, discover search policies by editing inherited weights
BRANCH_STATUS: OPEN
OFF_MOONSHOT: simulated finite paid support queries
"""
from random import Random
import subprocess
import sys

from lineage import BASE, check, checked, decode, digest, ident, mode, pack, pins, retain, span
from search_policy.checkpoint import TRAINING
from agenda import read
from market import Device
from panel import Panel
from relearn import basis, rotate

ADMISSION = "8b4d530f180d40d67c7c207fe7f31dbd0d8ceeb398a9db880949e550a9995dd4"
PIN = "9057c8cdfd9a667d211f607b2a2441eb53107a21cb17f6820af49bd65dc3a0be"
FILES = ("transfer_policy.py", "candidate.json", "candidate.holo", "training.json",
         "market.py", "../panel.py", "../relearn.py")
PHASES = ("normal", "reversed", "flat", "shift", "shift_reversed")


def devices():
    result = []
    for i in range(96):
        seed = 41900000+i
        rng = Random(seed)
        dim = 3+i//12 if i < 84 else int(i >= 90)
        lines = 12 if i >= 84 else min(12, 16-dim)
        base = [1 << j for j in range(lines)]
        extra = []
        if i >= 90:
            extra = [(1 << (8+i%5))-1]
        while len(extra) < dim:
            if i%2:
                m = rng.randrange(1, 1 << lines)
            else:
                lo, hi = sorted(rng.sample(range(lines+1), 2))
                m = (1 << hi)-(1 << lo)
            if m.bit_count() > 1 and m not in extra:
                extra.append(m)
        mix = basis(lines, rng)
        rows = [rotate(m, mix) for m in base+extra]
        rng.shuffle(rows)
        d = Panel(6, seed, 1)
        d.size = lines
        d.wires = [(rng.randrange(16), r) for r in rows]
        obs = d.survey()
        check(obs["response"] == rows and span(rows) == lines, "Changed calibration")
        level = (2, 3, 5)[i%3]
        result.append(dict(seed=seed, level=level, dim=dim, rows=rows, receipt=d.receipt(),
                           kind="controls" if i >= 84 else ("mixture" if i%2 else "interval")))
    check(len({ident(e["rows"]) for e in result}) == 96, "Repeated survey")
    return result


def build(case):
    return Device(case["rows"], case["seed"]+6500000, case["level"])


def exchange(p, msg):
    p.stdin.write(pack(msg)+b"\n")
    p.stdin.flush()
    response = p.stdout.readline()
    check(bool(response), "Inference worker stopped")
    return decode(response)


def cold(devs, approval):
    packet = (BASE/"candidate.holo").read_bytes()
    check(digest(packet) == PIN, "Unauthenticated reader")
    out = []
    with subprocess.Popen([sys.executable, "-B", "-s", "remote.py"], cwd=BASE,
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE) as p:
        ack = exchange(p, dict(packet=packet.decode("ascii"), pin=PIN))
        check(ack == dict(loaded=ident([*approval["inherited"], approval["policy"]])),
              "Wrong restored policy")
        for dev in devs:
            for j in range(len(PHASES)):
                meter = dev.ticket(j)
                msg = exchange(p, dict(tags=dev.tags, budget=dev.budget))
                while set(msg) == {"buy"}:
                    msg = exchange(p, dict(ticket=meter.request(msg["buy"])))
                check(set(msg) == {"result"}, "Extra output")
                a = msg["result"]
                check([tuple(v[:4]) for v in a["trace"]] == meter.invoices and
                      a["balance"] == meter.left and a["denied"] == meter.denied, "Invoice disagreement")
                out.append(a)
        p.stdin.write(pack(dict(stop=True))+b"\n")
        p.stdin.flush()
        check(p.wait(timeout=120) == 0, "Failed shutdown")
    return out


def policies(log):
    champ = next(r for r in log["runs"] if r["seed"] == log["selected"]["seed"])
    return dict(log["controls"], **champ["controls"], edited=log["selected"]["policy"])


def run(write):
    src = pins(*FILES)
    admission = checked("candidate.json", ADMISSION)
    training = checked("training.json", TRAINING)
    check(admission["hashes"]["candidate.holo"] == PIN, "Wrong packet")
    cases = devices()
    machines = [build(v) for v in cases]
    observed = cold(machines, admission)
    pattern, code = admission["inherited"]
    arms = policies(training)
    trials = [(dev, j) for dev in machines for j in range(len(PHASES))]
    records = {}
    for name, program in arms.items():
        outcomes = [read(d.ticket(j).open(), pattern, code, program) for d, j in trials]
        records[name] = ident(outcomes)
    check(records["edited"] == ident(observed), "Cold drift")
    check(src == pins(*FILES), "Changed implementation")
    result = dict(hashes=src, cases=cases, policy=arms, phases=PHASES,
                  warm=records, cold=ident(observed), edited=observed)
    print("Blind trials", len(observed), "arms", len(arms), "cold", result["cold"],
          retain("trials.json", result, write), flush=True)


if __name__ == "__main__":
    run(mode())
