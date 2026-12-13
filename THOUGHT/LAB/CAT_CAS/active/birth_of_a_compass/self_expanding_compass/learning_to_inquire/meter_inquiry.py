"""Follow sealed trees on every possible private state with fresh arbitrary loan bits.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, discover what to measure to learn a new decision rule
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite public calibration laws and reversible four-frame software decks
"""
from functools import lru_cache
from hashlib import sha256
from random import Random

from inquiry_base import HOME, TREE, check, checked, cli, hashes, ident, open_record, save, wrap
from inquiry_core import reopen
from inquiry_trial import CONTROLS
from panels_inquiry import cases


@lru_cache(1024)
def taps(deck):
    rows = [i for i in range(256) if (deck >> i) & 1]
    check(len(rows)==128, "Wrong deck size")
    return tuple(sum(((x >> j)&1) << k for k, x in enumerate(rows)) for j in range(8))


def acquire(deck, mask, borrowed):
    check(0 < mask < 256 and 0 <= borrowed < 1 << 128, "Unknown tap or tape")
    active = [z for j,z in enumerate(taps(deck)) if mask >> j & 1]
    loan, meter = borrowed, 0
    pre = sha256(loan.to_bytes(16, "big")).digest()
    for i in range(2):
        meter ^= loan
        for signal in active:
            loan ^= signal
        meter ^= loan
        for signal in reversed(active):
            loan ^= signal
        if not i:
            total = 128-2*meter.bit_count()
    check(loan == borrowed and not meter and sha256(loan.to_bytes(16, "big")).digest() == pre,
          "Dirty tape or nonempty meter")
    return total, pre.hex()


def deploy(world, addresses, program, key):
    if not program["success"]:
        return None
    # Each receiver reveals its context only after the sender stops.
    log = []
    prices, count, gates = [], 0, 0
    for state, (role, _) in enumerate(world.roles):
        rand = Random(f"{key}/{state}")
        node = program["tree"]
        trace, cost = [], 0
        while node[0] == "query":
            j, mask, price = addresses[node[1]]
            cost += price
            check(cost <= world.budget, "Exceeded price ceiling")
            value, receipt = acquire(world.decks[j][state], mask, rand.getrandbits(128))
            trace.append([j, mask, value, receipt])
            node = dict(node[2])[value]
            count += 1
            gates += 4*128*mask.bit_count()
        check(node[0] == "output", "No answer")
        action = dict(node[1])[role]
        inputs = rand.sample(range(4), 4)
        log.append([trace, [[x, x ^ action] for x in inputs]])
        prices.append(cost)
    return dict(receipt=ident(log), queries=count, cost=sum(prices), maximum=max(prices),
                states=len(log), followups=4*len(log), rows=count*128, tap_gates=gates)


def solve(world, case, pin):
    from plan_inquiry import menu
    check(ident(vars(world)) == case["world"], "Different installation")
    addresses = [q[:3] for q in menu(world).questions]
    return {arm: deploy(world, addresses, plan, pin+case["world"])
            for arm,plan in case["results"].items()}


def committed(row):
    rd = row["rd"]
    raw = (HOME/f"trees{rd}.holo").read_bytes()
    obj = open_record(raw, row["pin"], TREE)
    check(obj["parent"] == row["parent"] and wrap(TREE, obj) == raw, "Incorrect deployment")
    return obj["tests"]


def run(write, pin):
    sealed = checked("blind.json", pin)
    results = []
    for rd, row in enumerate(sealed["rounds"], 1):
        core, _ = reopen((HOME/f"reader{rd}.holo").read_bytes(), row["parent"])
        data = committed(row)
        check(data["evidence"] == ident(core["events"]), "Different history")
        cases_out = [solve(w, plan, pin) for w, plan in zip(cases(rd, 20000, 128),
                          data["tests"], strict=True)]
        controls = {kind:[solve(w, plan, pin) for w, plan in zip(cases(rd, offset, 16, kind),
                    data["controls"][kind], strict=True)] for kind,offset in CONTROLS}
        result = dict(pin=row["pin"], tests=cases_out, controls=controls)
        results.append(result)
        print("Cold", rd, ident(result), flush=True)
    print("Restored", save("cold.json", dict(hashes=hashes("blind.json"), rounds=results), write))


if __name__ == "__main__":
    run(*cli(1))
