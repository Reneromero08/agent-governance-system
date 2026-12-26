"""Compile and retain directed tests without signal access.
FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
"""
from math import isqrt
import sys
import json
from pathlib import Path
import numpy as np

U = 16384
HERE = Path(__file__).resolve().parent


def emit(name, data):
    path = HERE / (name + ".json")
    value = json.dumps(data, separators=(", ", ": "), sort_keys=True) + "\n"
    if sys.argv[1:] == ["--record"]:
        with path.open("x") as f:
            f.write(value)
    elif sys.argv[1:] != ["--check"] or value != path.read_text():
        raise ValueError(name + " drift")


def universe():
    # Fundamental D=-d is squarefree and 1 mod 4, or four times
    # a squarefree integer congruent to 2 or 3 mod 4.
    sq = np.ones(U+1, dtype=bool)
    for k in range(2, 1+isqrt(U)):
        sq[::k*k] = False
    return [d for d in range(1+U//2, U+1)
            if (d%4 == 3 and sq[d]) or (d%16 in (4, 8) and sq[d//4])]


def prime_mask(limit):
    m = np.ones(limit+1, dtype=bool)
    m[:2] = False
    for k in range(2, isqrt(limit)+1):
        if m[k]:
            m[k*k::k] = False
    m[:U+1] = False
    return m


def maxima(d, mask):
    # 4p = z^2 + d*y^2. Both z and y nonzero for p>U.
    top = len(mask)-1
    choices = []
    for y in range(1, isqrt(4*top//d)+1):
        z = np.arange(2-(d*y % 2), isqrt(4*top-d*y*y)+1, 2, dtype=np.int64)
        n = (d*y*y+z*z)//4
        choices.extend(n[mask[n]].tolist())
    return sorted(set(choices))


def zero_rows(fields, primes):
    # For D fundamental, (D/p) = (p/|D|) at odd D.
    # Use reciprocity prime by prime so the same code covers even D.
    values = np.array(primes, dtype=np.int64)
    neg = values % 4 == 3
    signs = {2: np.isin(values % 8, [3, 5])}
    for start in range(0, len(primes), 8192):
        end = min(len(primes), start+8192)
        mat = np.empty((end-start, len(fields)), dtype=bool)
        for i, d in enumerate(fields):
            ans = neg[start:end].copy()
            j = d if d%4 else d//4
            q = 2
            while j > 1:
                if q*q > j:
                    q = j
                if j%q == 0:
                    if q not in signs:
                        nr = np.ones(q, dtype=bool)
                        x = np.arange(1, (q+1)//2, dtype=np.int64)
                        nr[x*x % q] = False
                        signs[q] = nr[values % q] ^ (neg if q%4 == 3 else False)
                    ans ^= signs[q][start:end]
                    j //= q
                q += 1
            mat[:, i] = ans
        yield from zip(primes[start:end], (int.from_bytes(row, "little")
                                for row in np.packbits(mat, axis=1, bitorder="little")))


def instruction(i, fields, menu, zero, greedy):
    live = ((1 << len(fields))-1) ^ (1 << i)
    code, left = [], []
    if any((zero[p] >> i) & 1 for p in menu):
        raise ValueError("conflicting calibration")
    while live:
        if greedy:
            best = max(menu, key=lambda p: (zero[p] & live).bit_count(), default=None)
        else:
            best = next((p for p in menu if zero[p] & live), None)
        if best is None or not (live & zero[best]):
            break
        code.append(best)
        live &= ~zero[best]
        left.append(live.bit_count())
    return code, left, [d for j,d in enumerate(fields) if live >> j & 1]


def compile_table():
    fields = universe()
    todo = list(range(len(fields)))
    rows, passes = {}, []
    for cap in (16*U, 64*U):
        if not todo:
            break
        mask = prime_mask(cap)
        menus = {i: maxima(fields[i], mask) for i in todo}
        used = sorted({p for group in menus.values() for p in group})
        zero = dict(zero_rows(fields, used))
        pending = []
        for i in todo:
            c, l, misses = instruction(i, fields, menus[i], zero, True)
            a, _, b = instruction(i, fields, menus[i], zero, False)
            if misses != b:
                raise ValueError("menu coverage disagrees")
            rows[i] = dict(d=fields[i], code=c, left=l, natural=a, missing=misses,
                           options=len(menus[i]), cap=cap)
            if misses:
                pending.append(i)
        passes.append(dict(cap=cap, fields=len(todo), primes=int(mask.sum()),
                           menu_union=len(used), incidences=sum(map(len,menus.values())),
                           splitting_tests=len(fields)*len(used), unfinished=len(pending),
                           failed_pairs=sum(len(rows[i]["missing"]) for i in pending)))
        todo = pending
    return dict(passes=passes, rows=[rows[i] for i in range(len(fields))])


if __name__ == "__main__":
    result = compile_table()
    emit("bank", result)
    print(result["passes"])
    for name in ["code", "natural"]:
        sizes = [len(r[name]) for r in result["rows"]]
        addresses = {p for r in result["rows"] for p in r[name]}
        print(name, min(sizes), np.median(sizes), max(sizes), sum(sizes),
              len(addresses), max(addresses))
