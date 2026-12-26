"""Exact checks for the weighted last-message bound.

FRAME: bridge
CARRIER: catalytic_tape
MOONSHOT_BRANCH: global_ports
CORE_TARGET: two-party communication and balanced_s5_pingpong
BRANCH_STATUS: OPEN
OFF_MOONSHOT: proof audit on complete finite protocol tables
Research-Gate: diagnostic rank, return, factorization and adaptive halting
CONSTRUCTION INPUTS: port maps, public rounds, grid width
VERIFICATION INPUTS: analytic answers, all dirty labels, prior S5 receipt
REPRO: python3 -B -W error global_ports.py --check
"""
from collections import Counter, defaultdict
from fractions import Fraction
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
CORE = HERE.parent / "moonshot_core"
sys.path.insert(0, str(CORE))
from core_wall2_harness import S5, oracle_balanced_s5_pingpong


def check(test):
    if not test:
        raise AssertionError("port audit")


def basis(rows, prime):
    pivots, ids = {}, []
    for index, row in enumerate(rows):
        v = list(row)
        for j in range(len(v)):
            a = v[j]
            if not a:
                continue
            if j not in pivots:
                pivots[j] = [(b*pow(a, -1, prime)) % prime for b in v]
                ids.append(index)
                break
            v = [(b-a*c) % prime for b, c in zip(v, pivots[j])]
    return ids


def shifts(r, d, a, b, z, uneven):
    # Each letter encodes the complete accumulator and dirty bank.
    # Relabel the entire port by a public bijection at every crossing.
    k = (r-1)//2
    D = 1 << d
    value, word = 1, []
    for t in range(r+1):
        if t <= 2*k+1:
            i, owner = divmod(t, 2)
            data = b if owner else a
            if i:
                z ^= (data >> (2*d*(i-1))) & (D-1)
            lo, hi = (0, k) if i == owner*k else (i+owner-1, i+owner)
            for j in range(lo, hi):
                value ^= (z & (data >> ((2*j+1)*d))).bit_count() & 1
            if i < k:
                z ^= (data >> (2*i*d)) & (D-1)
        if t < r:
            letter = (3*(z+value*D)+t+1) % (2*D)
            if uneven and t+1 == r and z == 0 and value and b % 2:
                letter = 2*D
            word.append(letter)
    return tuple(word), value, z


def adaptive(x, y, z):
    # First coordinate compared by Bob, then Alice, Bob and Alice.
    # A detected mismatch may carry an explicit failure one extra hop.
    if x == 16:
        return (), 0, z
    word = []
    failed = False
    for t in range(5):
        sender = y if t % 2 else x
        if t and (failed or ((sender >> (t-1)) & 1) != word[-1] % 4):
            if failed or z == 0 or t == 4:
                return tuple(word), 0, z
            failed = True
        if t != 4:
            word.append(z*4 + (2 if failed else (sender >> t) & 1))
    return tuple(word), 1, z


def audit(r, W, D, nx, ny, run, answer, fixed=True):
    local, first, last = {}, {}, defaultdict(set)
    paths = Counter()
    matrix = []
    # Reconstruct the complete reachable local machines. No history
    # or free seed may be used when a message is received.
    for x in range(nx):
        matrix.append([])
        for y in range(ny):
            matrix[-1].append(answer(x, y))
            for z in range(D):
                word, bit, returned = run(x, y, z)
                n = len(word)
                check(n <= r and (not fixed or n == r))
                check(returned == z and bit == matrix[-1][-1])
                paths[n] += 1
                for t in range(n+1):
                    key = (t, y if t % 2 else x, word[t-1] if t else z)
                    action = (bit, returned) if t == n else word[t]
                    check(local.setdefault(key, action) == action)
                    if t < n:
                        check(0 <= word[t] < W)
                if n:
                    check(first.setdefault((x, z), word[0]) == word[0])
                if n == r and r % 2 == 0:
                    last[x, z].add(word[-1])
    nonconstant = [j for j, row in enumerate(matrix) if len(set(row)) > 1]
    selected = list(range(nx)) if fixed else nonconstant
    ids = [selected[j] for j in basis([matrix[t] for t in selected], 3)]
    rank = len(basis(matrix, 3))
    check(rank <= len(ids)+int(not fixed))
    if r % 2:
        check(rank*D <= W**r)
        return dict(r=r, W=W, D=D, paths=paths, rank_mod3=rank)
    groups = defaultdict(list)
    sizes, weights = Counter(), Fraction()
    for x in ids:
        check(len({first[x, z] for z in range(D)}) == D)
        check(sum(len(last[x, z]) for z in range(D)) <= W)
        for z in range(D):
            h = len(last[x, z])
            sizes[h] += 1
            groups[first[x, z]].append((x, z, max(1, h)))
    # Generate all Bob-compatible column indicators, grouped by
    # middle transcript. Each row is their disjoint sum on acceptance.
    blocks = 0
    early = sum(W**i for i in range(r-1)) if not fixed else 0
    for first_letter, group in groups.items():
        columns = {}
        for x, z, size in group:
            stack = [((first_letter,), set(range(ny)))]
            support = set()
            while stack:
                word, ys = stack.pop()
                t = len(word)
                if t % 2:
                    responses = defaultdict(set)
                    for y in ys:
                        out = local[t, y, word[-1]]
                        if isinstance(out, tuple):
                            if out[0]:
                                responses["accept"].add(y)
                        else:
                            responses[out].add(y)
                    if t == r-1:
                        vs = {v for v in responses if v != "accept"}
                        check(vs <= last[x, z])
                        if vs:
                            check(columns.setdefault(("block", word), vs) == vs)
                    for v, subset in responses.items():
                        if v == "accept":
                            check(columns.setdefault(("short", word), subset) == subset)
                            check(not support.intersection(subset))
                            support.update(subset)
                        else:
                            stack.append((word+(v,), subset))
                else:
                    out = local[t, x, word[-1]]
                    if not isinstance(out, tuple):
                        stack.append((word+(out,), ys))
                    elif out[0]:
                        if t < r:
                            check(columns.setdefault(("short", word), ys) == ys)
                        check(not support.intersection(ys))
                        support.update(ys)
            check(support == {j for j, bit in enumerate(matrix[x]) if bit})
        costs = [len(v) if kind == "block" else 1 for (kind, _), v in columns.items()]
        blocks += len(costs)
        check(len(costs) <= W**(r-2)+early)
        for b in {h for _, _, h in group}:
            check(sum(h <= b for _, _, h in group) <= sum(v for v in costs if v <= b))
        total = sum(Fraction(1, h) for _, _, h in group)
        check(total <= len(costs))
        weights += total
    check(weights * (W if fixed else W+D) >= len(ids)*D**2)
    return dict(r=r, W=W, D=D, paths=paths, rank_mod3=rank, weighted_rows=len(ids),
                inverse_sum=str(weights), used_blocks=blocks, final_fibres=sizes)


def exercise(r, d, uneven=False):
    k, D = (r-1)//2, 1 << d
    N = D**(2*k)
    def expected(a, b):
        swapped = sum(((b >> ((i ^ 1)*d)) & (D-1)) << (i*d) for i in range(2*k))
        return 1 ^ ((a & swapped).bit_count() % 2)
    record = audit(r, 2*D+int(uneven), D, N, N,
                   lambda x, y, z: shifts(r, d, x, y, z, uneven), expected)
    check(record["rank_mod3"] == N)
    return record


def erase():
    # Clean equality with a failure sentinel. The first message
    # discards the whole bank. Always return zero.
    words = list(product(range(4), range(3), range(3), range(3)))
    rows = []
    for x in words:
        row = []
        for y in words:
            a = x[0]
            b = y[1] if y[0] == a else 3
            c = x[2] if x[1] == b else 3
            d = y[3] if y[2] == c else 3
            row.append(int(x[3] == d))
            check(row[-1] == int(x == y))
        rows.append(row)
    rank = len(basis(rows, 3))
    check(rank == 108 and rank > 4**4//2**2)
    return dict(rank=rank, wrong_returns=len(rows)**2, clean_bound=4**4, restored_bound=64)


def grid():
    saved = json.loads((HERE/"tensor_workspace.json").read_text())
    check(sha256((CORE/"core_wall2_harness.py").read_bytes()).hexdigest() == saved["core_sha256"])
    check([item["w"] for item in saved["final_bit"]] == list(range(4, 18, 2)))
    signs = [sum(x > y for i, x in enumerate(p) for y in p[i+1:]) % 2 for p in S5.perms]
    out = []
    for old in saved["final_bit"]:
        w = old["w"]
        words = list(product((0, 1), repeat=w//2))
        results = [[oracle_balanced_s5_pingpong(x+y, w) for y in words] for x in words]
        rows = [[bits[0] for _, bits in row] for row in results]
        digest = sha256(json.dumps([int("".join(map(str, row)), 2) for row in rows]).encode()).hexdigest()
        rank = len(basis(rows, 2))
        check(rank == old["mod2_rank"] and digest == old["matrix_sha256"])
        row = dict(w=w, rank=rank, sha256=digest)
        if w >= 14:
            row["head_sign_rank"] = len(basis([[signs[q] for q, _ in line] for line in results], 2))
        out.append(row)
    return out


def main():
    receipt = dict(shift=[exercise(r, d) for r, d in
                         [(3, 1), (3, 2), (4, 2), (5, 1), (6, 1), (7, 1), (8, 1), (3, 3)]],
                   uneven=exercise(4, 2, True),
                   stops=audit(4, 8, 2, 17, 16, adaptive, lambda x, y: int(x == y), False),
                   erased=erase(), grid=grid())
    text = json.dumps(receipt, indent=2, sort_keys=True)+"\n"
    if sys.argv[1:] == ["--check"]:
        check(text == (HERE/"global_ports.json").read_text())
        print("PASS complete transcript and S5 checks")
    else:
        print(text, end="")


if __name__ == "__main__":
    main()
