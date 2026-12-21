"""Expand the consequences of a returned word through conditional experiments.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_relay.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, discovering reusable interventions through conditional measurements
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite exact linear software devices, no hardware claim
"""
from collections import deque
from itertools import product
from random import Random

from loom import FULL, LETTERS, ONES, normalize, vector, Z

PHASE = '+i-j'
ALL = frozenset(FULL)
PAIRS = tuple(''.join(p) for p in product(LETTERS, repeat=2))


def step(row, program):
    return ''.join(PHASE[(PHASE.index(x)+PHASE.index(y)) % 4]
                   for x, y in zip(row, program, strict=True))


def sequence(program, length):
    row = ONES
    for _ in range(length):
        yield row
        row = step(row, program)


def choose(records, index, arm):
    remaining = [c for _, c in records]
    plan = []
    if arm == 'recent':
        for p, _ in reversed(records):
            if p not in plan and len(plan) < 4:
                plan.append(p)
    elif arm == 'fixed':
        plan.append(PHASE)
    elif arm != 'cold':
        while remaining and len(plan) < 4:
            p = max(FULL, key=lambda r: sum(r in c for c in remaining))
            assert any(p in c for c in remaining)
            plan.append(p)
            remaining = [c for c in remaining if p not in c]
    selected = len(plan)
    shuffle = list(FULL)
    Random(918101+index).shuffle(shuffle)
    plan.extend(p for p in shuffle if p not in plan)
    return plan[:4], selected


def isolate(ask, recipe, delta):
    current = recipe
    for i, s in enumerate(recipe):
        for j, a in enumerate(LETTERS):
            proposal = current[:i]+(a,)+current[i+1:]
            result = ask(proposal) if j < 3 else delta/vector(s)[j]
            if result:
                current, delta = proposal, result
                break
    assert delta and ask(current) == delta
    return ''.join(current)


class Relay:
    def __init__(self, arm):
        self.arm = arm
        self.records = []
        self.tables = {}
        self.evals = 0

    def options(self, table):
        if table not in self.tables:
            valid = set()
            for p in FULL:
                for u in FULL:
                    self.evals += 1
                    x, y = vector(u), vector(step(u, p))
                    if not sum((v*x[int(pair[0])]*y[int(pair[1])] for pair, v in table), Z):
                        break
                else:
                    valid.add(p)
            self.tables[table] = frozenset(valid)
        return self.tables[table]

    def discover(self, ask, word):
        pending = deque((word, i, None) for i in range(len(word)-1))
        seen, events, valid = set(), [], ALL
        shallow = ALL
        while pending and len(events) < 512:
            w, i, parent = pending.popleft()
            context = w[:i], w[i+2:]
            if context in seen:
                continue
            seen.add(context)
            table = {}
            for pair in PAIRS:
                trial = w[:i]+pair+w[i+2:]
                value = ask(tuple(trial))
                if value:
                    table[pair] = value
                    if (self.arm == 'live' and trial != w and i+2 < len(w)):
                        pending.append((trial, i+1, len(events)))
            assert w[i:i+2] in table
            normalized = normalize(table)
            possible = self.options(normalized)
            if parent is None:
                shallow = shallow & possible
            events.append(dict(w=w, i=i, parent=parent, table=normalized,
                               depth=1 if parent is None else events[parent]['depth']+1,
                               removed=sorted(valid-possible)))
            valid = valid & possible
        return dict(events=events, shallow=sorted(shallow), predicted=sorted(valid),
                    capped=bool(pending))

    def encounter(self, read, index):
        plan, selected = choose(self.records, index, self.arm)
        cache, before = {}, self.evals
        def ask(p):
            if p not in cache:
                cache[p] = read(p)
            return cache[p]
        row = dict(plan=plan, selected=selected, winner=None, word=None)
        for j, p in enumerate(plan):
            seq = tuple(sequence(p, 64))
            for k in range(2, 65):
                value = ask(seq[:k])
                if not value:
                    continue
                word = isolate(ask, seq[:k], value)
                row.update(winner=p, position=j, word=word, solve_reads=len(cache))
                if self.arm in ('live', 'flat'):
                    row.update(self.discover(ask, word))
                    valid = frozenset(row['predicted'])
                    row['conflict'] = p not in valid or bool(valid.intersection(plan[:j]))
                    if row['conflict']:
                        valid = frozenset([p])
                    row.update(evaluations=self.evals-before, unique_tables=len(self.tables))
                    self.records.append((p, valid))
                elif self.arm == 'recent':
                    self.records.append((p, frozenset([p])))
                return row
        return row
