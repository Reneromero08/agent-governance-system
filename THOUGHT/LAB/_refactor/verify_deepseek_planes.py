"""Independent checks of the slot test and DeepSeek's homogeneous D5 certificates.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B _refactor/verify_deepseek_planes.py --scratch "$AGS_LAB_SCRATCH"
MOONSHOT_BRANCH: c_wall_3_global_gluing_i6
CORE_TARGET: verify the Dec 16 four- and five-input finite comparisons
BRANCH_STATUS: OPEN
OFF_MOONSHOT: checks the published finite systems only

The C programs generate orbits and candidate D5 certificates. This checker
does not import the probe implementations. It checks the whole four-bit
classification against the previously saved per-rank digests. A D5 dual is
verified as a sum of exterior products, a D5 assignment by expansion of its
active monomials. No inference to unrestricted five-bit tables is made.
"""
import argparse
import ast
import hashlib
import itertools
import json
import os
import subprocess
import tempfile
from collections import Counter
from pathlib import Path

BASE = Path(__file__).resolve().parents[1] / "CAT_CAS/active/c_wall_2_multitape/catalytic_2026"
D4 = BASE / "d4_audit"
D5 = BASE / "i7_dimension_strike"


def require(ok, tag):
    if not ok:
        raise ValueError(tag)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def pinned(path, digest):
    data = path.read_bytes()
    require(sha(data) == digest, path)
    return data


def span(words):
    space = [0]
    for w in words:
        space += [v ^ w for v in space]
    return space


def slots(word, m):
    vals = [(word >> (m*i)) & ((1 << m)-1) for i in range(m)]
    return vals + [span(vals)[-1]]


def parity_mask(word, m):
    mask = 0
    for t in slots(word, m):
        mask ^= 1 << t
    return mask


def triple(a, b, c, m):
    # For multiplicity n, choose(n,2) == floor(n/2) mod 2.
    # XOR of masks locates all odd counts, including count at slot value 0.
    return tuple(sorted((m+1 - (x ^ y).bit_count()//2) % 2
                        for x, y in ((a,b), (a,c), (b,c))))


def check_four(root):
    ref = json.loads(pinned(D4 / "results.json",
        "4af6eeace98ff7bbf3110a2ac85d779a3b7d3f60ca48eed8e3a8ff63724a3d92"))
    src = D4 / "orbits.cpp"
    pinned(src, "f3f16b79de1d6085d91fbf82c84d2e107902c08138f78e187b5d409fbc5ac86f")
    subprocess.run(["g++", "-O3", "-std=c++17", src, "-o", root / "orbits"], check=True)
    raw = subprocess.check_output([root / "orbits"])
    require(sha(raw) == ref["census_sha256"], "orbit census")
    probe = ast.parse(pinned(BASE / "algebraic_plane_probe.py",
        "ddbe02c5d246c4c1a5fa1f3e88ac46f1089feab3abb49fe52c66bdd3fd7d7302"))
    embedded, = [ast.literal_eval(t.value) for t in probe.body if isinstance(t, ast.Assign)
                 and getattr(t.targets[0], "id", "") == "ORBIT_REPS"]
    codes = {s: bytearray() for s in range(10, 17)}
    codes[16].append(2)
    wh = [parity_mask(w, 4) for w in range(65536)]
    reps, excluded, counts = [], [], Counter()
    tested = 0
    for line in raw.splitlines():
        d, mass, *basis = map(int, line.split())
        words = span(basis)[1:]
        bad = False
        for x in words:
            for y in words:
                if x < y < (x ^ y):
                    tested += 1
                    t = triple(wh[x], wh[y], wh[x ^ y], 4)
                    bad |= t[0] != t[2]
                    if d == 2:
                        counts[t] += 1
                        reps.append((*basis, mass))
                        if bad:
                            excluded.append(basis)
        codes[16-d].append(0 if bad else 2)
    require(tuple(reps) == embedded, "embedded 157 planes or masses")
    require(excluded == ref["classification"]["minimal"], "minimal list")
    for s, data in codes.items():
        require(sha(data) == ref["classification"]["widths"][str(s)]["grades_sha256"], s)
    print("D4", sum(map(len, codes.values())), "classes,", tested, "plane occurrences,", counts)


def bits(x):
    while x:
        yield x & -x
        x &= x-1


def quotient(words):
    # Reduce relations by their low pivot, then compress the free coordinates.
    rows = {}
    for w in words:
        for i in sorted(rows):
            if w & i:
                w ^= rows[i]
        require(w, "dependent basis")
        pivot = w & -w
        for i in rows:
            if rows[i] & pivot:
                rows[i] ^= w
        rows[pivot] = w
    free = [1 << i for i in range(25) if 1 << i not in rows]
    cols = [sum(1 << i for i, v in enumerate(free) if rows.get(b, b) & v)
            for b in (1 << j for j in range(25))]
    for w in words:
        z = 0
        for v in bits(w):
            z ^= cols[v.bit_length()-1]
        require(z == 0, "quotient")
    return cols, len(free)


def wedge(forms):
    # Squarefree top degree. A repeated coordinate contributes only below it.
    poly = {0}
    for f in forms:
        out = set()
        for p in poly:
            out.symmetric_difference_update(p | b for b in bits(f & ~p))
        poly = out
    return poly


def dual(cols, s, selection):
    selected = set(selection)
    if not selected or len(selected) != len(selection):
        return False
    parity, rhs, eid = set(), 0, 0
    for d in range(1, 6):
        for subset in itertools.combinations(range(5), d):
            products = [wedge(cols[j*5+i] for i in subset) for j in range(5)]
            for K in itertools.combinations(range(s), 5-d):
                if eid in selected:
                    selected.remove(eid)
                    rhs ^= int(d == 5)
                    k = sum(1 << i for i in K)
                    for j, prod in enumerate(products):
                        parity.symmetric_difference_update((j, k | z) for z in prod if not k & z)
                eid += 1
    return not selected and not parity and rhs == 1


def witness(cols, s, raw):
    # Input bits 0..4, register bits starting at 5. Accumulate columns
    # for the active coefficients, canceling the pure register terms.
    factors = [[(32 << i) | sum(1 << b for b in range(5) if cols[5*j+b] >> i & 1)
                for i in range(s)] for j in range(5)]
    masks = sorted(sum(1 << i for i in row) for row in itertools.combinations(range(s), 5))
    target = {31}
    for n, byte in enumerate(raw):
        for bit in bits(byte):
            q, j = divmod(8*n + bit.bit_length()-1, 5)
            if q >= len(masks):
                return False
            expr = wedge(factors[j][b.bit_length()-1] for b in bits(masks[q]))
            target.symmetric_difference_update(v for v in expr if v & 31)
    return not target and len(raw) == (5 * len(masks) + 7)//8


def certify(exe, words, record=None):
    text = subprocess.check_output([exe, *map(str, words)], text=True)
    data = dict(row.split(" ", 1) for row in text.splitlines())
    cols, s = quotient(words)
    if data["STATUS"] == "UNSAT":
        ids = list(map(int, data["PROOF_IDS"].split()))
        require(dual(cols, s, ids) and not dual(cols, s, ids[:-1]), "dual")
        field = "proof_digest"
        value = sha("".join(f"{i}\n" for i in ids).encode())
        if record is not None:
            require(len(ids) == record["proof_count"], "proof length")
    else:
        require(data["STATUS"] == "SAT", "solver outcome")
        raw = bytearray.fromhex(data["WITNESS"])
        require(witness(cols, s, raw), "witness")
        raw[0] ^= 1
        require(not witness(cols, s, raw), "damaged witness")
        field = "witness_sha256"
        value = sha(data["WITNESS"].encode())
    if record is not None:
        require(record[field] == value, "certificate digest")
    return data["STATUS"]


def relations(w):
    return tuple(i for i, v in enumerate(span(slots(w, 5))) if not v)


def line_classes(words):
    # Two six-tuples are GL(5)-equivalent iff the linear relations on
    # their six letters agree. A slot permutation just permutes the bits
    # of every relation. This also works for slots with repeated letters.
    reps = {}
    for w in words:
        rel = relations(w)
        if rel in reps:
            continue
        for perm in itertools.permutations(range(6)):
            rename = span(1 << i for i in perm)
            key = tuple(sorted(rename[x] for x in rel))
            require(reps.setdefault(key, w) == w, "line orbit overlap")
    return Counter(reps[relations(w)] for w in words)


def check_five(root):
    info = json.loads(pinned(D5 / "i7_dimension_results.json",
        "20ad3952bb32d9168b1c4aa367b96f387290f3068094030233c9564ec0b49960"))
    src = D5 / "i7_d5_solver.c"
    pinned(src, "3703c28fade62179888e92ca89f699e0cef2c02a64c3f684ee3c5447d7769347")
    exe = root / "d5"
    subprocess.run(["gcc", "-std=c99", "-O2", src, "-o", exe], check=True)
    anchor = info["i7_anchor"]
    basis = [int(x, 16) for x in anchor["kernel_basis_hex"]]
    cols = sum(anchor["columns"], [])
    pivots = {}
    for x in cols:
        while x and x.bit_length() in pivots:
            x ^= pivots[x.bit_length()]
        if x:
            pivots[x.bit_length()] = x
    words = sorted(span(basis))[1:]
    require(len(pivots) == 14 and len(set(words)) == 2047 and 0 not in words, "dimension")
    for w in words:
        z = 0
        for bit in bits(w):
            z ^= cols[bit.bit_length()-1]
        require(z == 0 and len(relations(w)) > 2 << slots(w, 5).count(0), "local gate")
    require(certify(exe, basis, anchor) == "UNSAT", "anchor")
    classes = line_classes(words)
    for rep in classes:
        require(certify(exe, [rep]) == "SAT", "I7 failing line")
    print("I7 line classes with checked assignments", len(classes), "cover", sum(classes.values()),
          "lines", sorted(classes.values()), flush=True)
    k = info["minimal_K_star"]
    pool = [w for w in words if w.bit_count() == 7]
    pairs = list(itertools.combinations(pool, 2))
    u, v = map(lambda x: int(x, 16), k["basis_hex"])
    require(len(pool) == 23 and pairs[53] == (u, v), "pair search")
    require(certify(exe, [u, v], k) == "UNSAT", "K*")
    for data in k["proper_subspaces"]:
        require(certify(exe, [int(x, 16) for x in data["words_hex"]], data) == "SAT", "proper")
    print("K* proof verified", k["proof_count"], "equations")
    stats = Counter()
    for item in info["fresh_kernels"]["samples"]:
        ws = [int(x, 16) for x in item["basis_hex"]]
        label = certify(exe, ws, item)
        require(label == item["status"], "sample")
        if len(ws) != 2:
            continue
        t = triple(*(parity_mask(z, 5) for z in span(ws)[1:]), 5)
        predicted = "SAT" if t[0] == t[2] else "UNSAT"
        stats[predicted, label] += 1
        if label != predicted:
            print(item["id"], item["basis_hex"], t, "predicted", predicted, "actual", label)
    print("five-bit plane transfer (predicted, verified)", stats)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scratch", required=True, type=Path)
    opt = parser.parse_args()
    fs = subprocess.check_output(["findmnt", "-n", "-o", "FSTYPE", "-T", opt.scratch], text=True)
    require(fs.strip() not in ("tmpfs", "ramfs", "devtmpfs", ""), "disk scratch required")
    root = Path(tempfile.mkdtemp(prefix="plane-replay-", dir=opt.scratch))
    os.environ.update(TMPDIR=str(root), TMP=str(root), TEMP=str(root))
    check_five(root)
    check_four(root)


if __name__ == "__main__":
    main()
