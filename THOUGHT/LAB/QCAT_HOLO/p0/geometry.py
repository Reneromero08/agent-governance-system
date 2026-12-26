"""Compile read-after-write edges for two unit-speed binary tapes.

Only the evaluator imports the Wall harness. An open entry has no tape, prefix
or callback. Its branch label supplies a bit at each first visit in time order,
lane 0 before lane 1. Closed execution resolves those same requests itself.
"""

from array import array
from dataclasses import dataclass
from itertools import permutations
from typing import Iterable, NamedTuple


BLOCK = 4
INITIAL = -1
EXTERNAL = -2
MAX_TIME = (1 << 64) - 1


@dataclass(frozen=True, slots=True)
class Program:
    """Four 16-bit words per state, indexed by left | (right << 1)."""

    code: bytes

    def __post_init__(self):
        c = self.code
        if type(c) is not bytes or not 8 <= len(c) <= 2048 or len(c) % 8:
            raise ValueError("expected 1..256 complete states")
        for i in range(0, len(c), 2):
            if c[i] >= self.states or c[i + 1] >= 64:
                raise ValueError("bad next state or reserved flags")

    @property
    def states(self):
        return len(self.code) // 8

    @classmethod
    def encode(cls, rows: Iterable[tuple[int, int, int, int]]):
        code = bytearray()
        for q, write, move, turn in rows:
            if not (0 <= q < 256 and 0 <= write < 4 and 0 <= move < 4 and 0 <= turn < 4):
                raise ValueError("transition outside format")
            code.extend((q, write | move << 2 | turn << 4))
        return cls(bytes(code))


def coupled_program() -> Program:
    """Generate the S5 table without an oracle, multiplication table or input."""
    def rows():
        for p in permutations(range(5)):
            for read in range(4):
                a, b = read & 1, read >> 1
                left = (1, 0, 2, 3, 4) if a ^ b else (1, 2, 3, 4, 0)
                s = tuple(p[k] for k in left)
                u = a ^ b ^ int((s[0] > s[1] and s[2] != 2) or s[3] == 0)
                right = (0, 2, 3, 4, 1) if b ^ u else (1, 2, 0, 3, 4)
                r = tuple(s[k] for k in right)
                v = b ^ u ^ int((r[4] > r[3] and r[1] != 1) or r[2] == 4)
                # Lexicographic rank of the composed permutation.
                q = sum(f * sum(z < r[i] for z in r[i + 1:])
                        for i, f in enumerate((24, 6, 2, 1)))
                write = u | v << 1
                yield q, write, (write ^ q ^ 3) & 3, int(q & 7 == 3) | (int(q >> 2 & 7 == 5) << 1)
    return Program.encode(rows())


class Control(NamedTuple):
    q: int
    x: int
    y: int
    dx: int
    dy: int
    reversals: int


class Event(NamedTuple):
    left_source: int
    right_source: int
    read: int
    write: int
    after: Control


class Block(NamedTuple):
    start: int
    before: Control
    events: tuple[Event, ...]
    first_reads: int

    @property
    def after(self):
        return self.events[-1].after


def _step(code: bytes, w: int, t: int, c: Control, read: int):
    i = 8 * c.q + 2 * read
    q, flags = code[i], code[i + 1]
    x, y, dx, dy, rev = c.x, c.y, c.dx, c.dy, c.reversals
    phase = t % max(2, w // 2)
    if phase == 0 and flags & 16:
        dx, rev = -dx, rev + 1
    if phase == 1 and flags & 32:
        dy, rev = -dy, rev + 1
    if flags & 4:
        if not 0 <= x + dx < w:
            dx, rev = -dx, rev + 1
        x += dx if w > 1 else 0
    if flags & 8:
        if not 0 <= y + dy < w:
            dy, rev = -dy, rev + 1
        y += dy if w > 1 else 0
    return Control(q, x, y, dx, dy, rev), flags & 3


def _entry(p, w, start, length, before, branch, frontier):
    # Addresses are disjoint even when x == y. No move reads its destination.
    local = {}
    events = []
    first = 0
    c = before
    for t in range(start, start + length):
        read = 0
        src = []
        for lane, address in enumerate((c.x, w + c.y)):
            if address in local:
                owner, bit = local[address]
            else:
                if frontier is None:
                    owner, bit = EXTERNAL, branch >> first & 1
                else:
                    owner, bit = frontier.owner[address] - 1, _read(frontier.cells, address)
                first += 1
            src.append(owner)
            read |= bit << lane
        after, write = _step(p.code, w, t, c, read)
        local[c.x] = (t, write & 1)
        local[w + c.y] = (t, write >> 1)
        events.append(Event(src[0], src[1], read, write, after))
        c = after
    return Block(start, before, tuple(events), first)


def open_entry(p: Program, width: int, start: int, length: int, before: Control, branch: int) -> Block:
    """One local factor. Unused high bits of the 2*length-bit branch are ignored."""
    if (type(p) is not Program or type(before) is not Control or
            any(type(i) is not int for i in (width, start, length, branch, *before)) or
            not 1 <= length <= BLOCK or start < 0 or start + length > MAX_TIME or
            not 0 <= branch < 1 << (2 * length) or not 0 <= before.q < p.states or
            not 0 <= before.x < width or not 0 <= before.y < width or
            before.dx not in (-1, 1) or before.dy not in (-1, 1) or
            not 0 <= before.reversals <= 3 * start):
        raise ValueError("bad open block coordinate")
    return _entry(p, width, start, length, before, branch, None)


def _read(cells, address):
    return cells[address >> 3] >> (address & 7) & 1


def _write(cells, address, bit):
    mask = 1 << (address & 7)
    if bit:
        cells[address >> 3] |= mask
    else:
        cells[address >> 3] &= ~mask


def _init(p, left, right, horizon):
    if (type(p) is not Program or type(left) is not bytes or type(right) is not bytes
            or not left or len(left) != len(right)
            or type(horizon) is not int or not 0 <= horizon <= MAX_TIME):
        raise ValueError("expected immutable equal nonempty rows and a 64-bit horizon")
    w = len(left)
    cells = bytearray((2 * w + 7) // 8)
    for lane, line in enumerate((left, right)):
        for i, bit in enumerate(line):
            if bit > 1:
                raise ValueError("nonbinary input")
            _write(cells, lane * w + i, bit)
    return w, cells, Control(0, 0, w - 1, 1, -1, 0)


def _answer(c, w, cells, bit_only):
    if bit_only:
        return c.q & 1
    return (c.q, tuple(_read(cells, i) for i in range(w)),
            tuple(_read(cells, i) for i in range(w, 2 * w)), c.reversals)


class Geometry:
    """Single-pass binding. Only the current values and most recent writers persist."""

    __slots__ = ("program", "horizon", "width", "cells", "owner", "control", "time")

    def __init__(self, program: Program, left: bytes, right: bytes, horizon: int):
        self.width, self.cells, self.control = _init(program, left, right, horizon)
        self.program, self.horizon, self.time = program, horizon, 0
        # 0 = initial input. Transition t owns label t+1, including a no-change write.
        self.owner = array("Q", [0]) * (2 * self.width)

    def take(self, length: int) -> Block:
        if type(length) is not int or not 1 <= length <= min(BLOCK, self.horizon - self.time):
            raise ValueError("block outside computation")
        b = _entry(self.program, self.width, self.time, length, self.control, 0, self)
        for e in b.events:
            x, y = self.control.x, self.width + self.control.y
            self.time += 1
            self.owner[x] = self.owner[y] = self.time
            _write(self.cells, x, e.write & 1)
            _write(self.cells, y, e.write >> 1)
            self.control = e.after
        return b

    def finish(self, *, bit_only=False):
        while self.time < self.horizon:
            self.take(min(BLOCK, self.horizon - self.time))
        return _answer(self.control, self.width, self.cells, bit_only)


def cold_block(program, left, right, horizon, start, length):
    """Resolve one requested block from scratch. Prefix steps count in full."""
    run = Geometry(program, left, right, horizon)
    if (type(start) is not int or type(length) is not int or start < 0 or
            not 1 <= length <= BLOCK or start + length > horizon):
        raise ValueError("invalid cold request")
    while run.time < start:
        run.take(min(BLOCK, start - run.time))
    return run.take(length)


def direct(program, left, right, horizon, *, bit_only=False):
    """Same transition table, no provenance. The low-bit path skips the last update."""
    w, cells, c = _init(program, left, right, horizon)
    for t in range(horizon):
        y = w + c.y
        read = _read(cells, c.x) | _read(cells, y) << 1
        if bit_only and t + 1 == horizon:
            return program.code[8 * c.q + 2 * read] & 1
        nxt, write = _step(program.code, w, t, c, read)
        _write(cells, c.x, write & 1)
        _write(cells, y, write >> 1)
        c = nxt
    return _answer(c, w, cells, bit_only)
