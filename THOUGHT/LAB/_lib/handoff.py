"""Exact, noiseless one-way communication with receiver side information.

One row gives (available sender readings, receiver context, required answer).
Include every allowed combination. Reading costs one per column. The receiver
sees only the message and its context. No timing or query transcript is sent.
Exponential searches are intended for small, finite experiments.
"""
from dataclasses import dataclass
from functools import cache
from itertools import combinations
from operator import index

from .observability import conflict, least_cost


def _members(mask):
    while mask:
        bit = mask & -mask
        yield bit.bit_length()-1
        mask ^= bit


@dataclass(frozen=True)
class Protocol:
    tree: object
    decoder: dict
    depth: int
    symbols: int

    @property
    def bits(self):
        return (self.symbols-1).bit_length()

    def send(self, read):
        """Call read(column) only along the realized path."""
        node = self.tree
        while isinstance(node, tuple):
            column, branches = node
            node = branches[read(column)]
        return node

    def receive(self, message, context):
        return self.decoder[message, context]


class Handoff:
    """Finite input table with hashable readings and receiver contexts.

    Keep a single required answer for each (readings, context) pair. Codes
    follow the first-occurrence order of distinct readings in self.inputs.
    """

    def __init__(self, rows):
        data = [(tuple(x), s, y) for x, s, y in rows]
        if not data or any(len(x) != len(data[0][0]) for x, _, _ in data):
            raise ValueError("Expected a nonempty rectangular observation table")
        clash = conflict(((x, s) for x, s, y in data), (y for x, s, y in data))
        if clash is not None:
            raise ValueError(f"Even complete observations conflict at rows {clash}")
        ids = {}
        groups = {}
        for x, s, y in data:
            i = ids.setdefault(x, len(ids))
            groups.setdefault(s, {})[i] = y
        self.inputs = tuple(ids)
        self.groups = groups
        self.all = (1 << len(ids))-1
        # Two local readings need different messages exactly when the same
        # context can occur with both but the required answers disagree.
        self.edges = [0]*len(ids)
        for answers in groups.values():
            for i, j in combinations(answers, 2):
                if answers[i] != answers[j]:
                    self.edges[i] |= 1 << j
                    self.edges[j] |= 1 << i
        self.columns = []
        for column in zip(*self.inputs):
            masks = {}
            for i, value in enumerate(column):
                masks[value] = masks.get(value, 0) | (1 << i)
            self.columns.append(masks)
        self._search = self._planner(self.edges)

    def fixed(self, costs=None):
        """Cheapest fixed set. Every conflicting pair must differ somewhere."""
        width = len(self.columns)
        differences = {(False,)*width}
        for i, adj in enumerate(self.edges):
            for j in _members(adj & ((1 << i)-1)):
                differences.add(tuple(a != b for a, b in zip(self.inputs[i], self.inputs[j])))
        rows = tuple(differences)
        return least_cost(rows, map(any, rows),
                          (1,)*width if costs is None else costs)

    def _splits(self, live):
        for j, column in enumerate(self.columns):
            groups = {v: live & mask for v, mask in column.items() if live & mask}
            if len(groups) > 1:
                yield j, groups

    def _planner(self, edges):
        @cache
        def search(live):
            if not any(edges[i] & live for i in _members(live)):
                return 0, None
            return min((1+max(search(child)[0] for child in groups.values()), j)
                       for j, groups in self._splits(live))
        return search

    @property
    def depth(self):
        """Minimum worst-case adaptive reads with unrestricted message size."""
        return self._search(self.all)[0]

    def clique(self):
        """Return a clique as a lower bound on symbols. It may miss a larger one."""
        def grow(i):
            result = [i]
            live = self.edges[i]
            while live:
                j = max(_members(live), key=lambda k: (live & self.edges[k]).bit_count())
                result.append(j)
                live &= self.edges[j]
            return tuple(result)
        return max(map(grow, range(len(self.inputs))), key=len)

    def compile(self, code):
        """Validate one symbol per distinct sender input and build an optimal read tree."""
        code = tuple(map(index, code))
        if len(code) != len(self.inputs) or set(code) != set(range(len(set(code)))):
            raise ValueError("Expected dense nonnegative message IDs in input order")
        decoder = {}
        for s, answers in self.groups.items():
            for i, y in answers.items():
                if decoder.setdefault((code[i], s), y) != y:
                    raise ValueError("Incompatible readings share a message")
        colors = {}
        for i, c in enumerate(code):
            colors[c] = colors.get(c, 0) | (1 << i)
        plan = self._planner([self.all ^ colors[c] for c in code])

        def build(live):
            _, j = plan(live)
            if j is None:
                return code[next(_members(live))]
            return j, {v: build(live & mask) for v, mask in self.columns[j].items() if live & mask}

        return Protocol(build(self.all), decoder, plan(self.all)[0], len(colors))

    def encode(self, symbols, depth=None):
        """Find a code within both budgets, or None if provably impossible.

        Z3 is only needed for synthesis. Unresolved searches raise, never
        return an impossibility. Use compile() to replay a code without Z3.
        """
        import z3

        symbols = index(symbols)
        depth = len(self.columns) if depth is None else index(depth)
        if symbols <= 0 or depth < 0:
            raise ValueError("Invalid handoff budget")
        clique = self.clique()
        if symbols < len(clique) or depth < self.depth:
            return None
        count = min(symbols, len(self.inputs))
        width = max(1, (count-1).bit_length())
        colors = [z3.BitVec(f"message_{i}", width) for i in range(len(self.inputs))]
        solver = z3.Solver()
        for j, i in enumerate(clique):
            solver.add(colors[i] == j)
        for i, mask in enumerate(self.edges):
            solver.add(z3.ULE(colors[i], count-1))
            for j in _members(mask & ((1 << i)-1)):
                solver.add(colors[i] != colors[j])

        @cache
        def possible(live, left):
            # A constant message works at a leaf. Otherwise a single read
            # must leave a solvable problem for every possible answer.
            if left >= live.bit_count()-1:
                return True
            options = []
            if not self._search(live)[0]:
                first = colors[next(_members(live))]
                options.append(z3.And([colors[i] == first for i in _members(live)]))
            if left:
                for _, groups in self._splits(live):
                    if all(self._search(g)[0] < left for g in groups.values()):
                        options.append(z3.And([possible(g, left-1) for g in groups.values()]))
            return z3.Or(options)

        if depth < len(self.columns):
            solver.add(possible(self.all, depth))
        result = solver.check()
        if result == z3.unsat:
            return None
        if result != z3.sat:
            raise ArithmeticError(solver.reason_unknown())
        model = solver.model()
        dense = {}
        return tuple(dense.setdefault(model.eval(c, model_completion=True).as_long(), len(dense))
                     for c in colors)

    def minimum(self, depth=None):
        """Minimize symbols at a chosen depth, defaulting to all reads."""
        if depth is not None and depth < self.depth:
            return None
        for k in range(len(self.clique()), len(self.inputs)+1):
            code = self.encode(k, depth)
            if code is not None:
                return code
        raise ArithmeticError("Full input code unexpectedly unavailable")
