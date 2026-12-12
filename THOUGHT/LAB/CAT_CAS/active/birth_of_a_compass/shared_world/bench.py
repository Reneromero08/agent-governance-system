"""Local copies, mutable joint registers and matched counterfactuals.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 test mutual influence between calibrated observers
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact synthetic measurements on primitive sums
OFF-FRAME: resolves a decision about shared observations
"""
from functools import lru_cache
from typing import NamedTuple

import observer

MODES = ("shared", "isolated", "one_way", "delayed", "binary",
         "relay", "shifted", "twin", "display")
DOUBLES = ("relay", "shifted", "display")


class Local(NamedTuple):
    chart: observer.Chart | None
    pulses: int
    bits: int
    paid: bytes


@lru_cache(1024)
def local(p, a, b, mapping):
    """Memoize only identical modular trials. Charge every local copy."""
    paid = bytearray()
    pulses = 0

    def ask(total, m, n):
        nonlocal pulses
        if not (0 <= m < p and (n is None or 0 <= n < p)):
            raise ValueError("Command outside panel")
        delta = mapping[m] + (0 if n is None else mapping[n])
        pulses += 1 if n is None else 2
        bit = (b+(delta+total)*a) % p == 0
        paid.extend((total, m, 255 if n is None else n, bit))
        return bit

    chart = observer.calibrate(p, ask)
    if pulses > 4*p*p-p+1:
        raise ValueError("Calibration overspend")
    trace = iter(paid)

    def replay(total, m, n):
        if next(trace) != total or next(trace) != m or next(trace) != (255 if n is None else n):
            raise ValueError("Unpaid observation")
        return bool(next(trace))

    if observer.calibrate(p, replay) != chart or next(trace, None) is not None:
        raise ValueError("Local replay failed")
    if chart is not None:
        if any(mapping[label] != k for k, label in enumerate(chart.inverse)):
            raise ValueError("Wrong local command table")
        if (b+chart.root*a) % p:
            raise ValueError("Wrong local root")
    return Local(chart, pulses, len(paid)//4, bytes(paid))


def train(p, row, law):
    a, b, c = row
    if a+b != c:
        raise ValueError("Broken preparation")
    return local(p, a % p, b % p, law)


def round_trip(mode, sender, initial, first, second, previous):
    """One fresh preparation. Return the displayed and actual second term.

    initial holds two (a,b) pairs. Only b is stored mutably since c=a+b.
    first and second are actual coefficients obtained by the simulator.
    """
    receiver = 1-sender
    if mode == "shared":
        a, b = initial[0]
        register = [b]
        register[0] += first*a
        register[0] += second*a
        return register[0], register[0]

    registers = [initial[0][1], initial[1][1]]
    registers[sender] += first*initial[sender][0]
    if (mode in ("relay", "shifted", "twin") or (mode == "one_way" and sender == 0)
            or (mode == "binary" and first < 2)):
        registers[receiver] += first*initial[receiver][0]
    elif mode == "delayed":
        registers[receiver] += previous*initial[receiver][0]
    elif mode not in MODES:
        raise ValueError(mode)

    registers[receiver] += second*initial[receiver][0]
    # Route the second pulse too. The sender receives no feedback in this trial.
    if (mode in ("relay", "shifted", "twin") or (mode == "one_way" and receiver == 0)
            or (mode == "binary" and second < 2)):
        registers[sender] += second*initial[sender][0]
    physical = registers[receiver]
    shown = physical + first*initial[receiver][0] if mode == "display" else physical
    return shown, physical


def prepare(charts, draws):
    """Four batches in order A binary, A fresh, B binary, B fresh."""
    batches = []
    for i, rounds in enumerate(draws):
        sender = i//2
        receiver = 1-sender
        batch = []
        for alphabet, secret, guess in rounds:
            second = observer.listen(charts[receiver], alphabet, guess)
            first = observer.send(charts[sender], alphabet, secret)
            batch.append((first, second, guess, secret))
        batches.append(batch)
    return batches


def exchange(mode, p, rows, laws, batches):
    initial = tuple((a % p, b % p) for a, b, _ in rows)
    correct = []
    paid = bytearray()
    disagreement = 0
    for i, batch in enumerate(batches):
        sender = i//2
        previous = score = 0
        for first, second, guess, secret in batch:
            delta = laws[sender][first]
            reaction = laws[1-sender][second]
            shown, physical = round_trip(mode, sender, initial, delta, reaction, previous)
            previous = delta
            bit = shown % p == 0
            disagreement += bit != (physical % p == 0)
            prediction = observer.decode(guess, bit)
            paid.extend((first, second, bit))
            score += prediction == secret
        correct.append(score)
    return correct, bytes(paid), disagreement
