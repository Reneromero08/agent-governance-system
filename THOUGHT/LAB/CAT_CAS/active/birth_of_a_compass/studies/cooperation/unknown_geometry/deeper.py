"""Compare frequency tables and shallow splits on deeper synthetic instruments.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B holdout.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 infer measurement geometry and robust decision cost from anonymous trials
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite panels of hidden observer families with reliable training
OFF-FRAME: resolves the hidden token under corrupted replies
"""
from collections import Counter, defaultdict
from functools import cache
from itertools import combinations_with_replacement, product
import os
from pathlib import Path
from random import Random
import subprocess
import tempfile

from partitions import Chart
from rejections import demand


HERE = Path(__file__).resolve().parent


def build_solver():
    # The existing solver uses u64 token masks, a u16 question index and
    # room for 128 local predicates. Extend the input width check by one
    # level. Compile directly from bytes to leave the old source pinned.
    src = (HERE/"policies.rs").read_bytes()
    guard = b"assert!(list.len() <= 6);"
    demand(src.count(guard) == 1, "Unexpected solver")
    lifted = src.replace(guard, b"assert!(list.len() <= 7);")
    scratch = Path(os.environ["TMPDIR"]).resolve(strict=True)
    kind = subprocess.check_output(["findmnt", "-no", "FSTYPE", "-T", str(scratch)], text=True)
    demand(kind.strip() not in ("tmpfs", "ramfs"), "Disk-backed Scratch required")
    binary = Path(tempfile.mkdtemp(prefix="deeper-", dir=scratch))/"policies"
    subprocess.run(["rustc", "--edition=2021", "-O", "-", "-o", str(binary)],
                   input=lifted, check=True)
    return binary, lifted


@cache
def shapes(n, height):
    # Along each path store the sizes of off-path children in units of
    # families. Each contributes one letter with twice that many tokens.
    if n == 1:
        return [(".", (b"",))]
    if n > 1 << height:
        return []
    out = []
    for k in range(1, n//2+1):
        a, b = shapes(k, height-1), shapes(n-k, height-1)
        pairs = product(a, b) if k != n-k else combinations_with_replacement(a, 2)
        for (x, xs), (y, ys) in pairs:
            words = [bytes(sorted(w+bytes([j]))) for items, j in ((xs, n-k), (ys, k)) for w in items]
            out.append(("+"+min(x, y)+max(x, y), tuple(sorted(words))))
    return out


def selection():
    inventory, full = {}, Counter()
    for n in range(1, 26):
        bins = defaultdict(list)
        for shape, table in shapes(n, 6):
            full[n] += 1
            bins[table].append(shape)
        for table, matches in bins.items():
            if n <= 14 or len(matches) > 1:
                for shape in matches:
                    demand(shape not in inventory, "Repeated geometry")
                    inventory[shape] = table
        shapes.cache_clear()
    return inventory, full


@cache
def split(t):
    pending = 1
    for j in range(1, len(t)-1):
        pending += 1 if t[j] == "+" else -1
        if not pending:
            return t[1:j+1], t[j+1:]
    raise ValueError("Malformed tree")


def cut(t, levels=2):
    if t == "." or levels == 0:
        return 0, t.count("."), t.count("+..")
    return (1, *sorted(cut(x, levels-1) for x in split(t)))


def sample(shape, seed):
    """Synthetic instrument. Local letters distinguish the first differing branch."""
    rng = Random(seed)

    def paths(t, head):
        if t == ".":
            return [head]
        a, b = split(t)
        return paths(a, head+"0")+paths(b, head+"1")

    columns = paths(shape, "")
    worlds = list(product(columns, (0, 1)))
    rng.shuffle(columns)
    rng.shuffle(worlds)
    names = [rng.sample(range(8), 8) for _ in columns]

    def value(p, x, k):
        if p == x:
            return len(p)+k
        return next(j for j, (u, v) in enumerate(zip(p, x)) if u != v)

    return tuple(bytes(code[value(p, x, k)] for code, p in zip(names, columns))
                 for x, k in worlds)


def histogram(matrix):
    return tuple(sorted(bytes(sorted(v//2 for v in Counter(col).values() if v > 1))
                        for col in zip(*matrix)))


def recover(matrix):
    """Reconstruct via pairwise differences of rows, without the synthetic paths."""
    cols = list(zip(*matrix))
    private = []
    for col in cols:
        counts = Counter(col)
        pair = tuple(x for x, letter in enumerate(col) if counts[letter] == 1)
        demand(len(pair) == 2, "Bad pair")
        private.append(pair)
    demand(sorted(x for pair in private for x in pair) == list(range(len(matrix))), "Bad ownership")
    letters = [[cols[p][y]] for p, (_, y) in enumerate(private)]

    def visit(group):
        first = min(group)
        if len(group) == 1:
            return ".", (first,), private[first], ()
        x = private[first][0]
        far = {p for p in group if all(cols[q][x] != cols[q][private[p][0]] for q in group)}
        demand(far and first not in far, "Missing measured split")
        a, b = sorted((visit(group-far), visit(far)))
        for source, sibling in ((a, b), (b, a)):
            for p in source[1]:
                choices = {cols[p][j] for j in sibling[2]}
                demand(len(choices) == 1, "Inaccessible split")
                letters[p].append(choices.pop())
        extra = (a[1][0],) if a[0] == b[0] == "." else ()
        return "+"+a[0]+b[0], a[1]+b[1], a[2]+b[2], a[3]+b[3]+extra

    t, order, tokens, added = visit(set(range(len(cols))))
    for p in order:
        all_letters = letters[p]+[cols[p][private[p][0]]]
        demand(len(set(all_letters)) == len(all_letters) == len(set(cols[p])), "Aliased symbols")
    return Chart(t, order, tokens, added, tuple(tuple(letters[p]) for p in order))
