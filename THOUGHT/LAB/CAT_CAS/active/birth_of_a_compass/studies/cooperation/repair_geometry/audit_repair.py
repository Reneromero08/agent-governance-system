"""Reconstruct anchors independently, check alarms and score outcome by outcome.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_repair.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 design the missing observation and Q34 transmit a repaired predictive law
BRANCH_STATUS: OPEN
OFF_MOONSHOT: anonymous finite clocks with controlled high sites and random wiring
"""
import ast
from collections import defaultdict
from fractions import Fraction as F
from hashlib import sha256
from itertools import combinations, permutations, product
from math import prod

import numpy as np

from repair_source import HOME, check, read, rows, seal, source_hashes
from freeze_repair import settings
from learner_repair import Instrument, LIMIT, Q, SCALE
from private_repair import secret, trial_data
from score_repair import HELD, physical_coordinates, price
from score_support import by_size, reports
from world_repair import lower, physical, private


def imports():
    result = {}
    allowed = {"numpy", "math", "fractions", "itertools", "collections",
               "blind_maps", "learner_repair"}
    for name in ("blind_maps", "learner_repair", "support_repair"):
        tree = ast.parse((HOME/(name+".py")).read_text())
        deps = set()
        for t in ast.walk(tree):
            if isinstance(t, ast.Import):
                deps.update(entry.name for entry in t.names)
            if isinstance(t, ast.ImportFrom):
                deps.add(t.module)
        check(deps <= allowed, "Observer imported private dependencies")
        result[name] = sorted(deps)
    return result


def anchors():
    old, _ = lower()
    # Infer all placements of the three unswitched inputs using pairs.
    # Check other coordinates against these three alone first.
    def ok(i, j, a, b):
        return (1 << a)+(1 << b) in old[(1 << i)+(1 << j)]

    triples = [t for t in permutations(range(11), 3)
               if all(ok(8+i, 8+j, t[i], t[j]) for i, j in combinations(range(3), 2))]
    pairs, full = [], []
    for t in triples:
        domains = [[u for u in range(11) if u not in t
                    and all(ok(i, j+8, u, x) for j, x in enumerate(t))] for i in range(8)]
        check(all(len(d) == 2 for d in domains), "Anchor domains")
        for v in product(*domains):
            f = v+t
            if len(set(f)) < 11:
                continue
            check(all(ok(i, j, f[i], f[j]) for i, j in combinations(range(11), 2)),
                  "Anchor extension")
            pairs.append(f)
            if all(sum(1 << f[i] for i in range(11) if s >> i & 1) in outputs
                   for s, outputs in old.items()):
                full.append(f)
    check(sorted(full) == sorted(f for _, _, f in physical()), "Wrong surviving support")
    check(len(triples) == 22 and len(pairs) == 352, "Pair reflection")
    return dict(anchors=len(triples), pairs=len(pairs), maps=len(full))


def direct_rows():
    # Construct the output distortions from the physical switches, without
    # image_table, response, the learned basis or a Gram calculation.
    blocks = {}
    for k in (5, 6, 7):
        entries = []
        useful = 0
        for s in combinations(range(11), k):
            values = defaultdict(lambda: [0]*11)
            for j in range(16):
                sites = [i ^ ((j >> (i//2)) & 1) for i in s]
                for r in range(11):
                    key = tuple(sorted((x+r) % 11 for x in sites))
                    values[key][r] += (-1)**j.bit_count()
            nonzero = [x for x in values.values() if any(x)]
            entries.extend(nonzero)
            useful += int(bool(nonzero))
        mat = np.array(entries, dtype=np.int64)
        check(len(entries)*(2*Q*int(abs(mat).sum(axis=1).max()))**2 < 2**63, "Sum overflow")
        blocks[k] = mat, useful
    return blocks


def direct_price(blocks, y, w):
    result = dict(by_size(y, w))
    total = gain = 0
    for k, (mat, _) in blocks.items():
        truth = mat @ y
        residual = truth - mat @ w
        cap = int((truth**2).sum())
        delta = cap-int((residual**2).sum())
        den = sum(s.bit_count() == k for s in HELD)*(352*Q)**2
        check((F(cap, den), F(delta, den)) == result[k], "Size disagreement")
        total += cap
        gain += delta
    den = len(HELD)*(352*Q)**2
    check((F(total, den), F(gain, den)) == price(y, w), "Price disagreement")


def replay(model, p, slot, acts, logs):
    raw = trial_data(p, slot, acts)
    z = np.packbits(np.count_nonzero(raw, axis=2) > 2, axis=1,
                    bitorder="little").copy().view("<u2").ravel()
    signs = model.sign[acts]
    sums = np.cumsum(signs[:, None]*model.inc[z], axis=0)
    used = np.cumsum(abs(signs))
    path = sha256()
    # Recompute the LR by exact products per block and outward rounding
    # only between blocks. Refuse to validate an ambiguous decision.
    unit = 1 << 96
    lo = hi = unit
    w, alarm, tested = [0]*11, None, 0
    for n in range(32, LIMIT+1, 32):
        sl = slice(n-32, n)
        path.update(acts[sl].astype("<u2").tobytes())
        path.update(raw[sl].tobytes())
        if not alarm:
            terms = [(model.a[t], a) for t, a in zip(z[sl], signs[sl].tolist()) if a]
            num = prod(row[0]*Q + a*sum(row[j+1]*w[j] for j in range(11))
                       for row, a in terms)
            den = prod(row[0]*Q for row, _ in terms)
            lo = lo*num//den
            hi = -((-hi*num)//den)
            tested += 1
            check(lo >= unit*100 or hi < unit*100, "Ambiguous stop")
            if lo >= unit*100:
                alarm = n
        divisor = SCALE*(int(used[n-1])+64)
        w = []
        for x in sums[n-1].tolist():
            v, rem = divmod(abs(x)*Q, divisor)
            w.append((1 if x >= 0 else -1)*min(Q, v+int(2*rem >= divisor)))
        keys = [str(n)] if n in (256, LIMIT) else []
        if n == (alarm or LIMIT):
            keys.append("stopped")
        for key in keys:
            log = logs[key]
            check((log["n"], log["alarm"], log["informative"], log["weights"],
                   log["charged"], log["path"]) == (n, alarm, used[n-1], w if alarm else [0]*11,
                                                   132*n, path.hexdigest()), "Policy drift")
    return tested


def run(write=False):
    blocks = direct_rows()
    old = rows("forecasts.jsonl")
    fresh = {r["panel"]: r for r in reports()}
    tests = count = 0
    for p in range(48):
        prior, _ = lower(*private(p))
        model = Instrument(prior)
        trans = physical_coordinates(p, model.family, model.basis)
        for slot in range(6):
            if p in fresh:
                paths = {"designed": fresh[p]["paths"][slot]}
                check(fresh[p]["action"] == model.action, "Calibration disagreement")
            else:
                row = old[p*6+slot]
                paths = row["arms"]
                check(row["design"]["probe"] == model.action, "Probe disagreement")
            actions = settings(model, p, slot)
            y = secret(p, slot)[1]*(Q//2)
            for arm, states in paths.items():
                tests += replay(model, p, slot, actions[arm], states)
                for state in states.values():
                    w = trans @ np.array(state["weights"])
                    direct_price(blocks, y, w)
                    count += 1
        if p % 16 == 15:
            print("Audited through chart", p+1, flush=True)
    check(count == 1440, "Unexpected number of checkpoints")
    files = ["audit_repair.py", "calibrated.json"]
    out = dict(hashes=source_hashes(HOME, files), imports=imports(), anchors=anchors(),
               trials=count//3*LIMIT, checkpoints=count, block_tests=tests, actions=len(HELD),
               useful=[v[1] for v in blocks.values()])
    seal("audit.json", out, write)
    return out
