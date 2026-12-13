"""Generate a nine-letter world and verify a policy for each newly needed cost.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B relay.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 infer measurement geometry and robust decision cost from anonymous trials
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite panels of hidden observer families with reliable training
OFF-FRAME: resolves the hidden token under corrupted replies
"""
from collections import Counter, defaultdict
from hashlib import sha256
import os
from pathlib import Path
from random import Random
import subprocess
import tempfile

from deeper import HERE, recover
from partitions import compile_tree
from rejections import demand
from solver import run


def instrument(tree, seed):
    """Build by joining partitions bottom-up, without numeric addresses."""
    tokens = iter(range(2*tree.count(".")))
    symbols = iter(tree)
    columns = []

    def visit():
        if next(symbols) == ".":
            x, y = next(tokens), next(tokens)
            columns.append([(x,), (y,)])
            return (x, y)
        i = len(columns)
        left = visit()
        j = len(columns)
        right = visit()
        for c in columns[i:j]:
            c.append(right)
        for c in columns[j:]:
            c.append(left)
        return left+right

    order = list(visit())
    rng = Random(seed)
    rng.shuffle(order)
    rng.shuffle(columns)
    matrix = [bytearray(len(columns)) for _ in order]
    for p, col in enumerate(columns):
        for label, group in zip(rng.sample(range(9), len(col)), col, strict=True):
            for x in group:
                matrix[x][p] = label
    return tuple(bytes(matrix[x]) for x in order)


def observe(matrix):
    """Cover both private tokens and all ordered pairs of distinct instruments."""
    cols = list(zip(*matrix))
    mult = [Counter(c) for c in cols]
    profiles = [tuple(sorted(d.values())) for d in mult]
    seen, readings = defaultdict(set), Counter()
    for i, source in enumerate(cols):
        for k, letter in enumerate(source):
            if mult[i][letter] != 1:
                continue
            for j, r in enumerate(cols):
                if i != j:
                    key = profiles[i], profiles[j]
                    seen[key].add(mult[j][r[k]])
                    readings[key] += 1
    demand(sum(readings.values()) == 2*len(cols)*(len(cols)-1), "Missed a choice")
    return tuple(sorted(profiles)), seen, readings


def build():
    # At most 8 free cells once one token's bit is fixed to remove complements.
    src = (HERE/"policies.rs").read_bytes()
    for key, value in [(b"assert!(list.len() <= 6);", b"assert!(list.len() <= 8);"),
                       (b"let mut seen = [0u64; 128];", b"let mut seen = [0u64; 256];")]:
        demand(src.count(key) == 1, "Unexpected solver text")
        src = src.replace(key, value)
    scratch = Path(os.environ["TMPDIR"]).resolve(strict=True)
    kind = subprocess.check_output(["findmnt", "-no", "FSTYPE", "-T", str(scratch)], text=True)
    demand(kind.strip() not in ("tmpfs", "ramfs"), "Disk-backed Scratch required")
    binary = Path(tempfile.mkdtemp(prefix="relay-", dir=scratch))/"policies"
    subprocess.run(["rustc", "--edition=2021", "-O", "-", "-o", str(binary)], input=src, check=True)
    return binary, sha256(src).hexdigest()


def verify(policy, matrix, chart, depth):
    copies = [(p, j) for p in chart.columns for j in range(3+int(p in chart.extras))]
    legal = set(copies)
    paths, deepest = 0, 0
    for x, row in enumerate(matrix):
        for bad in [None]+copies:
            used, node = set(), policy
            while not isinstance(node, int):
                p, j, mask, lo, hi = node
                demand((p, j) in legal and (p, j) not in used and 0 < mask < 511, "Illegal test")
                used.add((p, j))
                node = hi if (mask >> row[p] & 1) ^ (bad == (p, j)) else lo
            demand(node == x, "Wrong setting")
            deepest = max(deepest, len(used))
            paths += int(bad is None or bad in used)
    demand(deepest == depth, "Loose upper bound")
    return Counter(policies=1, assignments=len(matrix)*(1+len(copies)), paths=paths)


def price(binary, need, rig, seed):
    new, checks, totals = {}, {}, Counter()
    for n in sorted({s.count(".") for s in need}):
        batch = sorted(s for s in need if s.count(".") == n)
        obs = {}
        for j, t in enumerate(batch):
            matrix = rig.store(instrument(t, seed+10000*n+j))
            chart = recover(matrix)
            demand(chart.shape == t, "Wrong inferred shape")
            obs[t] = matrix, chart
        plans, checks[n] = run(binary, [obs[t][1].shape for t in batch])
        for t in batch:
            depth, words = plans[t]
            new[t] = depth
            matrix, chart = obs[t]
            policy = compile_tree(chart, matrix, words, depth)
            totals.update(verify(policy, matrix, chart, depth))
        print("Checked new costs", n, len(batch), checks[n]["checks"]["rows"], flush=True)
    return dict(depths=new, search=checks, totals=totals)
