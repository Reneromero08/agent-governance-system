"""Recover nested letter classes, identify private pairs and turn a policy into paid requests.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 infer measurement geometry and robust decision cost from anonymous trials
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite panels of hidden observer families with reliable training
OFF-FRAME: resolves the hidden token under corrupted replies
"""
from collections import defaultdict
from typing import NamedTuple


class Chart(NamedTuple):
    shape: str
    columns: tuple
    tokens: tuple
    extras: tuple
    letters: tuple


def infer(matrix):
    """Inputs are anonymous token rows of the measured alphabet matrix."""
    if not matrix or not matrix[0]:
        raise ValueError("Empty calibration")
    n = len(matrix[0])
    if len(matrix) != 2*n or any(len(row) != n or max(row) >= 7 for row in matrix):
        raise ValueError("Malformed calibration")
    root = frozenset(range(len(matrix)))
    classes = []
    pairs = {}
    # A letter column is a partition of the tokens. Collect the actual
    # cells, without labeling any internal level or supplying a reference.
    cells = {root}
    for p, col in enumerate(zip(*matrix)):
        atoms = defaultdict(list)
        for x, letter in enumerate(col):
            atoms[letter].append(x)
        reverse = {frozenset(part): letter for letter, part in atoms.items()}
        unique = frozenset(x for part in reverse if len(part) == 1 for x in part)
        if len(unique) != 2 or unique in pairs:
            raise ValueError("Missing or repeated private pair")
        pairs[unique] = p
        cells.update(reverse)
        classes.append(reverse)
    if sorted(x for pair in pairs for x in pair) != list(range(2*n)):
        raise ValueError("Private pairs overlap")

    chains = [[] for _ in matrix]
    for cell in cells:
        for x in cell:
            chains[x].append(cell)
    edges = defaultdict(set)
    paths = {}
    for x, chain in enumerate(chains):
        chain.sort(key=len)
        for low, high in zip(chain, chain[1:]):
            if not low < high:
                raise ValueError("Crossing letter classes")
            edges[high].add(low)
        paths[x] = chain
    if any(len(children) != 2 for children in edges.values()):
        raise ValueError("Expected binary branching")

    def visit(block):
        if block in pairs:
            return ".", (pairs[block],), tuple(sorted(block)), ()
        if len(block) < 3:
            raise ValueError("Missing sibling pair")
        a, b = sorted(visit(part) for part in edges[block])
        extra = (a[1][0],) if a[0] == b[0] == "." else ()
        return ("+"+a[0]+b[0], a[1]+b[1], a[2]+b[2], a[3]+b[3]+extra)

    shape, columns, tokens, extras = visit(root)
    letters = []
    for p, x, y in zip(columns, tokens[::2], tokens[1::2], strict=True):
        path = paths[x]
        parts = [high-low for low, high in zip(path, path[1:])]
        if parts[0] != {y} or set(parts+[path[0]]) != set(classes[p]):
            raise ValueError("Question alphabet disagrees with recovered tree")
        letters.append(tuple(classes[p][cell] for cell in parts))
    return Chart(shape, columns, tokens, extras, tuple(letters))


def requests(chart):
    """Index the distinct predicates, using the first private token as bit zero."""
    yield None
    for p, letters in zip(chart.columns, chart.letters):
        masks = [0]
        for letter in letters:
            masks.extend([m | 1 << letter for m in masks])
        for m in masks[1:]:
            yield p, m


def compile_tree(chart, matrix, program, bound):
    questions = list(requests(chart))
    words = iter(program)
    n = len(chart.columns)
    stock = [3+int(p in chart.extras) for p in range(n)]
    used, masks = [0]*n, {}
    rows = tuple(zip(*matrix))

    def emit(clean, spent, depth):
        code = next(words, None)
        if code is None or depth > bound:
            raise ValueError("Truncated policy or too many questions")
        if code == 0:
            live = clean | spent
            if live.bit_count() != 1:
                raise ValueError("Ambiguous or unreachable decision")
            return live.bit_length()-1
        if not 1 <= code//2 < len(questions):
            raise ValueError("Bad question")
        p, mask = questions[code//2]
        copy = used[p]
        if copy >= stock[p]:
            raise ValueError("Overspent family")
        if (p, mask) not in masks:
            masks[p, mask] = sum(1 << x for x, z in enumerate(rows[p]) if mask >> z & 1)
        high = masks[p, mask]
        used[p] += 1
        children = [None, None]
        for bit in (code % 2, 1-code % 2):
            agree = high if bit else ~high
            children[bit] = emit(clean & agree, (spent & agree) | (clean & ~agree), depth+1)
        used[p] -= 1
        return p, copy, mask, *children

    policy = emit((1 << len(matrix))-1, 0, 0)
    if next(words, None) is not None:
        raise ValueError("Trailing program")
    return policy
