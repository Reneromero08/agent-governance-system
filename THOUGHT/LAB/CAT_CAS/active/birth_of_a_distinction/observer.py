"""Learn a partition by composing reversible experiments.

FRAME: bridge
CONSTRUCTION INPUTS: public buttons, panel size, one scalar per trial, resource caps
VERIFICATION INPUTS: none here. Hidden relations and test panels stay in run.py.
CARRIER: catalytic_tape
REPRO: python3 -B run.py --check
MOONSHOT_BRANCH: birth_of_a_distinction
CORE_TARGET: reusable questions about unresolved families
BRANCH_STATUS: OPEN
OFF_MOONSHOT: bounded program search on a calibration family
"""

from collections import deque
from dataclasses import dataclass, field
from itertools import product
from random import Random
from typing import Iterable

from world import Read

Signature = tuple[int, ...]
MAX_LENGTH = 6
MEMORY = 128
POLICIES = ("flat", "sham", "first", "recursive")
FOLLOWUP = ("first_prefix", "shorter")


def words(tokens: tuple[str, ...], length: int) -> Iterable[str]:
    for seq in product(tokens, repeat=length):
        yield "".join(seq)


def stable(read: Read, word: str, count: int) -> Signature | None:
    """Early rejection is allowed. Acceptance requires every dirty replica."""
    column = []
    for index in range(count):
        value = read(word, index, 0)
        if any(read(word, index, trial) != value for trial in range(1, 4)):
            return None
        column.append(value)
    return tuple(column)


def classes(columns: list[Signature]) -> int:
    return len(set(zip(*columns, strict=True))) if columns else 1


class Exhausted(Exception):
    """The next operation would exceed the common research budget."""


@dataclass
class Bill:
    limit: int
    proposed: int = 0
    issued_bytes: int = 0
    retained_bytes: int = 0
    reads: int = 0
    forward: int = 0
    replacements: list[tuple[str, str]] = field(default_factory=list)

    @property
    def spent(self) -> int:
        # Per read: a scalar, two hashes and a byte comparison. All macro
        # invocations are expanded before both the forward and inverse runs.
        return self.issued_bytes + self.retained_bytes + 4*self.reads + 2*self.forward

    def allow(self, cost: int) -> None:
        if self.spent + cost > self.limit:
            raise Exhausted

    def keep(self, size: int) -> None:
        self.allow(size)
        if self.retained_bytes + size > MEMORY:
            raise Exhausted
        self.retained_bytes += size

    def query(self, sensor: Read, word: str, size: int) -> Signature | None:
        self.allow(len(word) + 1)
        self.issued_bytes += len(word) + 1
        self.proposed += 1

        def measured(program: str, index: int, trial: int) -> int:
            self.allow(2*len(program) + 4)
            self.forward += len(program)
            self.reads += 1
            return sensor(program, index, trial)

        return stable(measured, word, size)


@dataclass(frozen=True)
class Discovery:
    word: str
    column: Signature
    groups: int
    cost: int


def extend(buttons: str, base: str, depth: int, *, prefix_only=False) -> Iterable[str]:
    for length in range(1, depth + 1):
        for extra in words(tuple(buttons), length):
            yield extra + base
            if not prefix_only:
                yield base + extra


def discover(sensor: Read, buttons: str, size: int, policy: str, bill: Bill,
             *, seed: int = 0, inherited: tuple[str, ...] = ()) -> list[Discovery]:
    """All arms resume the original enumeration, including after a bad proposal."""
    if policy not in POLICIES + FOLLOWUP:
        raise ValueError(policy)
    if any(not 0 < len(w) <= MAX_LENGTH or set(w) - set(buttons) for w in inherited):
        raise ValueError("Invalid imported program")
    rng = Random(seed)
    raw = (word for n in range(1, MAX_LENGTH + 1) for word in words(tuple(buttons), n))
    pending = deque([iter(inherited)])
    found: list[Discovery] = []
    columns: list[Signature] = []
    try:
        bill.keep(sum(1 + len(word) for word in inherited))
        original = bill.query(sensor, "", size)
        if original is None or len(set(original)) != 1:
            raise ValueError("Expected one common initial observation")
        while classes(columns) < size:
            while pending:
                word = next(pending[0], None)
                if word is not None:
                    break
                pending.popleft()
            else:
                word = next(raw, None)
                if word is None:
                    break
            column = bill.query(sensor, word, size)
            if column is None:
                continue
            groups = classes(columns + [column])
            if groups == classes(columns):
                # Only the follow-up may change a representative of a split.
                # A sign flip preserves the partition. No target is needed.
                if policy == "shorter":
                    for i, old in enumerate(found):
                        if len(word) >= len(old.word):
                            continue
                        if column != old.column and column != tuple(-x for x in old.column):
                            continue
                        bill.keep(len(word) + 1 + size)
                        bill.replacements.append((old.word, word))
                        columns[i] = column
                        found[i] = Discovery(word, column, groups, bill.spent)
                        pending.append(extend(buttons, word, 1))
                        break
                continue

            bill.keep(len(word) + 1 + size)
            columns.append(column)
            found.append(Discovery(word, column, groups, bill.spent))
            if groups == size:
                break
            remaining = MAX_LENGTH - len(word)
            if not remaining or policy == "flat":
                continue
            if policy in ("first", "first_prefix"):
                if len(found) == 1:
                    pending.append(extend(buttons, word, remaining, prefix_only=policy == "first_prefix"))
            else:
                if policy == "sham":
                    bill.keep(1 + len(word))
                    word = "".join(rng.choices(buttons, k=len(word)))
                pending.append(extend(buttons, word, 1))
    except Exhausted:
        pass
    return found
