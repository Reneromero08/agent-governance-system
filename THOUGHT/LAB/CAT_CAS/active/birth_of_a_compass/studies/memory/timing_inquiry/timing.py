"""Use only past paid matches to choose how to question the current public panel.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B train_timing.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 when to test a stored rule and when to distinguish its rivals
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""
from pathlib import Path
import sys

HOME = Path(__file__).resolve().parent
PREV = HOME.parent / "challenge_memory"
sys.path.insert(0, str(PREV))
from questions import DEN, Observer, frozen_policy, journal, seal, source_hashes


# Codes 0..6 are fitted thresholds. Six always splits.
UNIFORM, FALLBACK, COIN = 7, 8, 9
FIXED = dict(uniform=UNIFORM, challenge=0, split=6, switch=4, fallback=FALLBACK, wait=5, coin=COIN)


def modes(fitted):
    if type(fitted) is not int or not 0 <= fitted <= 6:
        raise ValueError("Unknown fitted threshold")
    names = dict(FIXED)
    alias = next((name for name, code in names.items() if code == fitted), "fitted")
    if alias == "fitted":
        names[alias] = fitted
    return names, alias


def objective(code, run, coin):
    if run < 0 or code == UNIFORM:
        return "uniform"
    if code == COIN:
        return "challenge" if coin else "split"
    if code == FALLBACK:
        return "challenge" if run >= 4 else "uniform"
    if code not in range(7):
        raise ValueError("Invalid timing policy")
    return "challenge" if min(run, 5) >= code else "split"


class Reader(Observer):
    """Use the frozen parent reader, replacing only the current site choice."""

    def __init__(self, code, table):
        super().__init__("uniform", table)
        self.code = code

    def query(self, x, q, coin):
        draft = super().choose(x, q)
        run, test, split = (draft.state[k] for k in (2, 9, 10))
        mode = objective(self.code, run, coin)
        return draft._replace(site=dict(uniform=q, split=split, challenge=test)[mode])


def rollout(codes, panels):
    """All readers freeze their forecasts and queries before each release."""
    table = frozen_policy()
    codes = tuple(codes)
    for _ in range(64):
        people = [Reader(code, table) for _ in range(4) for code in codes]
        for i in range(96):
            x, q, coin, pay = next(panels)
            if type(x) is not int or not 0 <= x < 1 << 48 or q not in range(16) or type(coin) is not bool:
                raise ValueError("Invalid public input")
            if i < 16:
                for reader, y in zip(people, pay([q]*len(people)), strict=True):
                    reader.live.send((x, q, y))
                continue
            decisions = [person.query(x, q, coin) for person in people]
            bits = pay([d.site for d in decisions])
            for person, d, bit in zip(people, decisions, bits, strict=True):
                person.update(x, d, bit)
            yield decisions
    if next(panels, None) is not None:
        raise ValueError("Trailing input")
