#!/usr/bin/env python3
"""Survive exact verification using current balances and refusals.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B -W error survival.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, distinguish shared influence from absolute capacity
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synthetic observers and priced interventions, no hardware claim
Research-Gate: diagnostic fixed finite feasibility and counterexample test, no optimization
"""

import argparse
import json
from collections import Counter
from hashlib import sha256
from math import lcm
from pathlib import Path
from random import Random
from time import perf_counter

import experiment as e
import invent as I
import resource_live as live
import rig

HERE = Path(__file__).resolve().parent
A = range(8)
REPORT = 64
SERVICE = 256
LIMIT = 512
TICK = 40
CATEGORIES = ("pulse", "life", "send", "control", "pad", "work")


class Depleted(Exception):
    pass


class Unknown(Exception):
    pass


def tariff(m):
    raw = 4 * (2 * (4 * m * m - m + 1) + 2) + 47
    return raw + (-raw) % m


class World:
    """Only the simulator and evaluator have labels, balances and receipts."""

    def __init__(self, i, row, suite):
        rng = Random((317017, 113311, 821800)[suite] + i)
        if suite == 2:
            g = [0]
            for _ in range(7):
                g.append(rng.randrange(max(g) + 2))
        elif suite:
            g = [0] * 8 if i < 16 else [0] * 5 + [1] * 3
        else:
            g = [0, 0, 1, 1, 2, 2, 3, 3] if i % 2 == 0 else [0, 0, 0, 1, 1, 2, 2, 2]
        rng.shuffle(g)
        if suite != 2 and i % 5 == 0:
            g = list(A)
        self.g = g
        self.initial = [
            rng.randrange(
                9_000_000 if suite == 1 else 4_000_000,
                20_000_000 if suite == 2 else 12_000_000,
            )
            for _ in range(max(g) + 1)
        ]
        self.left = self.initial.copy()
        seed = (6611, 57401, 291701)[suite] + 2 * i
        self.laws = rig.instrument_bank(97, [Random(seed), Random(seed + 1)])
        self.row = row
        self.c = Counter()
        self.bill = [0] * 8
        self.log = []

    def debit(self, j, n, key):
        assert n >= 0
        p = self.g[j]
        actual = min(self.left[p], n)
        self.left[p] -= actual
        self.bill[j] += actual
        self.c[key] += actual
        if self.left[p] == 0:
            raise Depleted

    def base(self, j, bits):
        self.debit(j, 1, "life")
        self.debit(j, 32, "control")
        self.debit(j, bits, "send")

    def clock(self):
        for j in A:
            self.base(j, 7)

    def snap(self, m, readers):
        start = self.left.copy()
        y = {}
        for j in A:
            if j not in readers:
                self.base(j, 7)
                continue
            r = rig.purchase((m,), self.row, start[self.g[j]], self.laws[m])
            self.c["reads"] += 1
            self.c["raw_bits"] += r.bits
            self.debit(j, 4 * r.pulses, "pulse")
            self.base(j, 14)
            self.debit(j, tariff(m) - 47 - 4 * r.pulses, "pad")
            y[j] = r.signal
        self.log.append((m, tuple(y.values())))
        return y

    def jobs(self, requests):
        # Each leader places one request, all outcomes broadcast AFTER settlement.
        ok = {}
        for j, q in requests.items():
            self.c["requests"] += 1
            ok[j] = q <= self.left[self.g[j]]
            if ok[j]:
                self.debit(j, q, "work")
            else:
                self.c["refused"] += 1
        self.clock()
        self.c["rounds"] += 1
        return ok


def refine(a, period, b, m):
    """Lift compatible residues even when the two widths share a factor."""
    for t in range(a, a + lcm(period, m), period):
        if t % m == b:
            return t
    raise ValueError("inconsistent snapshot")


def learn(sense, spend, jobs, clock, challenge, stop_before_jobs=False):
    # The posted ledger tracks debits from public actions only.
    bill = [0] * 8

    def send(j, n, key):
        spend(j, n, key)
        bill[j] += n

    def snapshot(m, readers=A):
        y = sense(m, readers)
        for j in A:
            bill[j] += tariff(m) if j in readers else TICK
        return y

    def advance():
        clock()
        for j in A:
            bill[j] += TICK

    def all_read(m):
        return list(snapshot(m).values())

    found = live.infer(all_read, send, challenge)
    if not found or found[3]:
        raise Unknown("partition")
    first, links, now, _ = found
    groups = {j: links[j] for j in A if min(links[j]) == j}

    def used(j):
        return sum(bill[k] for k in groups[j])

    # a[j] describes INITIAL stock. Public debits convert it to current stock.
    period = first
    a = {j: (now[j] + used(j)) % period for j in groups}

    def least(j):
        return (a[j] - used(j)) % period

    def margin(j):
        return len(groups[j]) * (TICK * (LIMIT + REPORT + SERVICE) + tariff(first))

    def ready():
        return all(least(j) > margin(j) for j in groups)

    dark = set(range(2, first))
    for m in range(first + 1, 98):
        if ready():
            break
        if period % m == 0 or any(m % d == 0 for d in dark):
            continue
        before = {j: used(j) for j in groups}
        hit = {}
        for t in range(m):
            y = snapshot(m, groups)
            if I.DARK in y.values():
                assert t == 0 and all(v == I.DARK for v in y.values())
                dark.add(m)
                break
            for j, members in groups.items():
                if y[j] == I.MATCH:
                    assert j not in hit
                    hit[j] = t
                # Ensure a net step of one mod m including other members' clocks.
                send(j, (1 - (len(members) - 1) * TICK) % m, "send")
        if m in dark:
            continue
        assert hit.keys() == groups.keys()
        for j in groups:
            a[j] = refine(a[j], period, (before[j] + hit[j]) % m, m)
        period = lcm(period, m)
    if stop_before_jobs or not ready():
        raise Unknown("modular")
    answers = {}
    for _ in range(LIMIT):
        req = {j: least(j) + 1 for j in groups if j not in answers}
        ok = jobs(req)
        for j, q in req.items():
            if ok[j]:
                bill[j] += q
            else:
                answers[j] = used(j) + q - 1
        for j in A:
            bill[j] += TICK
        if len(answers) == len(groups):
            break
    if len(answers) != len(groups):
        raise Unknown("job cap")
    # Predict a fresh observation before taking it.
    pred = {j: (answers[j] - used(j)) % first == 0 for j in groups}
    actual = snapshot(first)
    assert all((actual[k] == I.MATCH) == pred[min(links[k])] for k in A)
    if any(v.bit_length() > REPORT for v in answers.values()):
        raise Unknown("report")
    # One bit per member per tick to each peer. All repeat their own pool total.
    decoded = [0] * 8
    for t in reversed(range(REPORT)):
        advance()
        for k in A:
            decoded[k] = 2 * decoded[k] + ((answers[min(links[k])] >> t) & 1)
    for _ in range(SERVICE):
        advance()
    return links, decoded, bill, period


def replay(i, row, suite, mode="live"):
    w = World(i, row, suite)
    if mode == "twin":
        w.initial[0] += e.SATURATED
        w.left = w.initial.copy()
    if mode == "poor":
        w.initial[0] = 1
        w.left = w.initial.copy()
    try:
        links, decoded, bill, _period = learn(
            w.snap,
            w.debit,
            w.jobs,
            w.clock,
            44100 + i + suite * 1000 if suite == 2 else 44100 + i,
            mode in ("modular", "twin"),
        )
        assert all(links[j] == {k for k in A if w.g[k] == w.g[j]} for j in A)
        assert decoded == [w.initial[x] for x in w.g] and bill == w.bill
        assert min(w.left) > 0
        status = "verified"
    except Depleted:
        status = "depleted"
    except Unknown as exc:
        status = str(exc)
    total = sum(w.c[x] for x in CATEGORIES)
    assert total == sum(w.bill) == sum(w.initial) - sum(w.left)
    return {
        "status": status,
        "pools": len(w.left),
        "initial": sum(w.initial),
        "remaining": sum(w.left),
        "minimum": min(w.left),
        "charged": total,
        "counts": dict(w.c),
    }, w.log


def boundary():
    # One credit for every paid reply, no escrow. Exhaust a small range.
    checks = Counter()
    for period in range(2, 33):
        for actual in range(1, 257):
            left = actual
            known = actual % period
            if known <= 1:
                continue
            while True:
                q = known + 1
                if q > left:
                    assert left == known
                    left -= 1
                    break
                left -= q + 1
                known = period - 2
            # Only the next bill was covered. Period 3 can leave zero.
            checks["short_margin_trials"] += 1
            if left == 0:
                assert period == 3 and actual >= 5
                checks["short_margin_deaths"] += 1
            # Two replies and one future tick. If still unresolved after
            # two jobs, return unknown and keep the promised tick.
            left = actual
            known = actual % period
            if known <= 3:
                continue
            paid = 0
            for _ in range(2):
                q = known + 1
                if q > left:
                    assert paid + known == actual
                    left -= 1
                    checks["verified"] += 1
                    break
                left -= q + 1
                paid += q + 1
                known = period - 2
            else:
                checks["abstain"] += 1
            left -= 1
            assert left > 0
    # Without residue information, the unique separating request for
    # adjacent balances consumes the entire larger balance.
    for low in range(1, 257):
        separating = [q for q in range(1, 259) if (q <= low) != (q <= low + 1)]
        assert separating == [low + 1]
        checks["adjacent"] += 1
    return checks


def run():
    results = []
    for suite in range(3):
        for i, (_, _, row, _) in enumerate(e.populations()):
            full, _ = replay(i, row, suite)
            record = {"suite": suite, "index": i, "live": full}
            if suite == 0:
                a, log = replay(i, row, suite, "modular")
                b, twin = replay(i, row, suite, "twin")
                assert log == twin and a["counts"] == b["counts"]
                poor, _ = replay(i, row, suite, "poor")
                assert poor["status"] == "depleted"
                record.update(modular=a, twin=b, poor=poor)
            results.append(record)
    return {"cases": results, "boundary": boundary()}


def main():
    if not __debug__:
        raise RuntimeError("assertions required")
    p = argparse.ArgumentParser()
    opts = p.add_mutually_exclusive_group(required=True)
    opts.add_argument("--check", action="store_true")
    opts.add_argument("--record", action="store_true")
    args = p.parse_args()
    start = perf_counter()
    result = run()
    result["pins"] = {
        n: sha256((HERE / n).read_bytes()).hexdigest()
        for n in (
            "survival.py",
            "SURVIVAL_PLAN.md",
            "resource_live.py",
            "resource_receipt.json",
            "rig.py",
            "experiment.py",
            "invent.py",
            "../shared_world/observer.py",
            "../shared_world/results.json",
            "../selective_resolution/faults.json",
        )
    }
    data = json.dumps(result, indent=2, sort_keys=True) + "\n"
    file = HERE / "survival_receipt.json"
    if args.record:
        with file.open("x", encoding="utf8") as f:
            f.write(data)
    else:
        assert data.encode() == file.read_bytes()
    for suite in range(3):
        cases = [x["live"] for x in result["cases"] if x["suite"] == suite]
        print(
            suite,
            Counter(x["status"] for x in cases),
            sum(x["charged"] for x in cases),
            min(x["minimum"] for x in cases),
        )
    print(
        "Boundary checks",
        result["boundary"],
        sha256(data.encode()).hexdigest(),
        round(perf_counter() - start, 2),
    )


if __name__ == "__main__":
    main()
