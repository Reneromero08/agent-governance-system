"""P0.2. A finite history law and a separate exact join operation."""

from collections import Counter
from fractions import Fraction
from itertools import product
from typing import NamedTuple

if __package__:
    from . import geometry as g
else:
    import geometry as g


ONE = Fraction(1)


class Lane(NamedTuple):
    """Population and ones for each side, including a pending arrival."""

    left: int = 0
    left_ones: int = 0
    right: int = 0
    right_ones: int = 0
    pending: int = 1  # -1 or +1 for arrival, 2 or 3 for a stationary value

    def depart(self, delta, bit):
        if delta == 1:
            return Lane(self.left + 1, self.left_ones + bit, self.right, self.right_ones, 1)
        if delta == -1:
            return Lane(self.left, self.left_ones, self.right + 1, self.right_ones + bit, -1)
        if delta:
            raise ValueError("nonlocal move")
        return self._replace(pending=2 + bit)

    def arrivals(self, tape, pos, local, work):
        """Return (read, remaining counts, probability) triples, before writing."""
        if self.pending >= 2:
            bit = self.pending - 2
            if local is not None and bit != local:
                raise ValueError("inconsistent stationary read")
            return ((bit, self, ONE),)
        n, ones = (self.left, self.left_ones) if self.pending < 0 else (self.right, self.right_ones)
        if not n:
            if local is not None:
                raise ValueError("local read outside visited interval")
            work["input_reads"] += 1
            return ((tape[pos], self, ONE),)
        opts = []
        for bit, count in ((0, n - ones), (1, ones)):
            if not count or (local is not None and bit != local):
                continue
            if self.pending < 0:
                after = self._replace(left=n - 1, left_ones=ones - bit)
            else:
                after = self._replace(right=n - 1, right_ones=ones - bit)
            opts.append((bit, after, ONE if local is not None else Fraction(count, n)))
        if not opts:
            raise ValueError("local return contradicts side population")
        return opts


class State(NamedTuple):
    clock: int
    control: g.Control
    a: Lane
    b: Lane


class Offer(NamedTuple):
    block: g.Block
    state: State
    probability: Fraction


def weight_bits(p):
    return p.numerator.bit_length() + p.denominator.bit_length()


class Law:
    """The complete proposal distribution. No access to a verifier or mutable row."""

    __slots__ = ("program", "left", "right", "horizon", "work")

    def __init__(self, program, left, right, horizon):
        if (type(program) is not g.Program or type(left) is not bytes or type(right) is not bytes
                or not left or len(left) != len(right) or type(horizon) is not int
                or not 0 <= horizon <= g.MAX_TIME or max(left) > 1 or max(right) > 1):
            raise ValueError("expected a program, immutable binary input and horizon")
        self.program, self.left, self.right, self.horizon = program, left, right, horizon
        self.work = Counter(validation_reads=2 * len(left))

    def initial(self):
        return State(0, g.Control(0, 0, len(self.left) - 1, 1, -1, 0), Lane(), Lane(pending=-1))

    def offers(self, state):
        """All continuations of one block, streamed in a depth-first traversal."""
        n = min(g.BLOCK, self.horizon - state.clock)
        if n <= 0:
            raise ValueError("already at horizon")
        block = self._entry(state, n, 0)
        yield from self._visit(state, n, block, 0, 0, 0, state.a, state.b, ONE)

    def _entry(self, state, n, label):
        self.work["entry_calls"] += 1
        self.work["proposal_steps"] += n
        return g.open_entry(self.program, len(self.left), state.clock, n, state.control, label)

    def _visit(self, state, n, block, i, label, used, a, b, weight):
        work = self.work
        if i == n:
            if used != block.first_reads:
                raise ValueError("wrong branch length")
            work["offers"] += 1
            work["max_offer_bits"] = max(work["max_offer_bits"], weight_bits(weight))
            yield Offer(block, State(state.clock + n, block.after, a, b), weight)
            return
        # Unknown high bits were provisionally zero. Both current addresses
        # and internal reads depend only on the already committed prefix.
        c = block.before if i == 0 else block.events[i - 1].after
        e = block.events[i]
        ext_a = e.left_source == g.EXTERNAL
        ext_b = e.right_source == g.EXTERNAL
        opts_a = a.arrivals(self.left, c.x, None if ext_a else e.read & 1, work)
        opts_b = b.arrivals(self.right, c.y, None if ext_b else e.read >> 1, work)
        for (u, a0, pa), (v, b0, pb) in product(opts_a, opts_b):
            new = label
            if ext_a:
                new |= u << used
            if ext_b:
                new |= v << (used + ext_a)
            chosen = self._entry(state, n, new) if new != label else block
            step = chosen.events[i]
            if step.read != u + 2 * v:
                raise ValueError("compiler disagrees with proposal")
            na = a0.depart(step.after.x - c.x, step.write & 1)
            nb = b0.depart(step.after.y - c.y, step.write >> 1)
            yield from self._visit(state, n, chosen, i + 1, new, used + ext_a + ext_b,
                                   na, nb, weight * pa * pb)


class Join:
    """Explicitly paid verifier. Neither its packed rows nor its decisions enter Law."""

    __slots__ = ("program", "cells", "width", "control", "time", "horizon", "work")

    def __init__(self, program, left, right, horizon):
        self.width, self.cells, self.control = g._init(program, left, right, horizon)
        self.time, self.horizon, self.program = 0, horizon, program
        self.work = Counter(packing_reads=2 * self.width)

    def compatible(self, block):
        """Nonmutating probe. Stage at most two writes per event locally."""
        if (block.before != self.control or block.start != self.time or
                len(block.events) != min(g.BLOCK, self.horizon - self.time) or not block.events):
            return False
        c, first, local = self.control, 0, {}
        for t, step in enumerate(block.events, self.time):
            read = 0
            for lane, address in enumerate((c.x, self.width + c.y)):
                if address in local:
                    source, value = local[address]
                else:
                    source, value = g.EXTERNAL, g._read(self.cells, address)
                    first += 1
                    self.work["packed_reads"] += 1
                if step[lane] != source:
                    return False
                read |= value << lane
            if read != step.read:
                return False
            self.work["verifier_steps"] += 1
            after, write = g._step(self.program.code, self.width, t, c, read)
            if after != step.after or write != step.write:
                return False
            local[c.x] = t, write & 1
            local[self.width + c.y] = t, write >> 1
            c = after
        return first == block.first_reads

    def _commit(self, block):
        for step in block.events:
            g._write(self.cells, self.control.x, step.write & 1)
            g._write(self.cells, self.width + self.control.y, step.write >> 1)
            self.time += 1
            self.control = step.after
        self.work["packed_writes"] += 2 * len(block.events)

    def answer(self, *, bit_only=False):
        if self.time != self.horizon:
            raise ValueError("incomplete path")
        return g._answer(self.control, self.width, self.cells, bit_only)


class History:
    """Resolve exact joins without enumerating suffixes of invalid prefixes."""

    def __init__(self, program, left, right, horizon, *, score=True):
        self.law = Law(program, left, right, horizon)
        self.state = self.law.initial()
        self.checker = Join(program, left, right, horizon)
        self.mass = ONE if score else None
        self.mass_peak = 2 if score else 0
        self.temp_bound = 0

    def advance(self):
        """Return one exact block and its original conditional proposal weight."""
        winner, total = None, Fraction(0)
        work = self.checker.work
        for proposal in self.law.offers(self.state):
            size = weight_bits(total) + weight_bits(proposal.probability)
            work["join_sum_operand_bits"] = max(work["join_sum_operand_bits"], size)
            total += proposal.probability
            if self.checker.compatible(proposal.block):
                if winner is not None:
                    raise ValueError("multiple continuations of a valid prefix")
                winner = proposal
        if total != 1 or winner is None:
            raise ValueError("missing mass or no valid continuation")
        if self.mass is not None:
            # Conservative integer payload for the old and new masses, the
            # multiplier and cross-products. Python peaks are measured separately.
            bits = weight_bits(self.mass) + weight_bits(winner.probability)
            self.temp_bound = max(self.temp_bound, 3 * bits)
            self.mass *= winner.probability
            self.mass_peak = max(self.mass_peak, weight_bits(self.mass))
        self.checker._commit(winner.block)
        self.state = winner.state
        return winner

    def finish(self, *, bit_only=False):
        while self.state.clock < self.law.horizon:
            self.advance()
        return self.checker.answer(bit_only=bit_only)
