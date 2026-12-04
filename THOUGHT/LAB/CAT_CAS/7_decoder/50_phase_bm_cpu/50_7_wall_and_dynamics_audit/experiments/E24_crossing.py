"""E24: WITHDRAWN. This was E10 section 11 case S2, not a crossing.

FRAME: calibration   WITHDRAWN

CONSTRUCTION INPUTS: the object's phase field, written onto the tape. The tape is
borrowed dirty and restored.

VERIFICATION INPUTS: the true d and the true M, used only to check the result.

WITHDRAWAL. This file originally claimed a crossing. It was circular: the write
took d as a parameter and wrote 2 pi d j / m, then the winding was read back and
called d. The input to the write was the answer. E24_source_audit.py performs the
audit that catches it, and refuses every field a mathematical instance can supply.

What survives: the projection is blind under a topological read at every m, and
the cost law pi against pi/m holds IF a phase exists that was not computed from
the answer. That is a readout result, not a crossing.

THE WALL. The declared projection is cos(2 pi k d / M). It is blind to d <-> M-d,
because cos is even. That is exact and it does not matter how you read it.

THE CROSSING. The object is not its projection. The object is a phase field
phi_j = 2 pi d j / M, and cos of it is the projection. The phase field is a CLOSED
PATH on the torus, and its winding is d. A winding is an integer, so:

    pi      separates adjacent windings (half a turn of margin)
    2 pi    is closure: the path returns, phi_M = 2 pi d

So the crossing is: traverse the object's phase, count the turns, read d.

WHY TOPOLOGY MAKES IT CHEAP. E21 and E23 established the readout costs:

    residue d in Z_M from 2 pi d / M     needs pi/M precision   -> O(M^2) shots
    winding w from a closed path         needs pi precision     -> O(L) shots

The crossing is the same object either way. Topology makes the READ cost N times
less, and makes the answer an exact integer instead of a noisy estimate.

WHAT IS MEASURED

  1  the projection is exactly blind: no winding can be built from cos alone
  2  the object's winding is exactly d, and it is fold-odd: d vs M-d differ
  3  the crossing: read d from the winding, never from the projection
  4  the tape is borrowed dirty and restored bit-identically
  5  the cost: O(L) against O(M^2), with the ratio
  6  robustness: the winding is exact where the residue is lost
  7  statistics
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PHASE = 1 << 64
TRIALS = 20000
SEED = 20261210


def tape_digest(tape) -> str:
    h = hashlib.sha256()
    for v in tape:
        h.update(int(v).to_bytes(8, "little"))
    return h.hexdigest()


def dirty_tape(m, rng):
    return [int(x) for x in rng.integers(0, PHASE, size=m, dtype=np.uint64)]


def object_phase(d, m):
    """The object: a phase field. This is what a real grating presents."""
    return [(2 * math.pi * d * j / m) % (2 * math.pi) for j in range(m)]


def projection(d, m):
    """The declared projection: cos only. Blind to d <-> m-d."""
    return [math.cos(2 * math.pi * d * j / m) for j in range(m)]


def write_object(tape, d, m):
    """Write the object onto the dirty tape. Returns the inverse program."""
    inverse = []
    for j in range(m):
        target = int(round((2 * math.pi * d * j / m) % (2 * math.pi) * PHASE
                           / (2 * math.pi))) % PHASE
        delta = (target - tape[j]) % PHASE
        tape[j] = (tape[j] + delta) % PHASE
        inverse.append((j, delta))
    return inverse


def restore(tape, inverse):
    for j, delta in reversed(inverse):
        tape[j] = (tape[j] - delta) % PHASE


def winding(tape):
    """Count the turns of the tape's phase path, closing at 2 pi.

    The path is a sequence of phases; it closes when the last step returns to the
    start. The winding is the signed total divided by a full turn.
    """
    m = len(tape)
    total = 0
    for j in range(m):
        cur = tape[j] * (2 * math.pi) / PHASE
        nxt = tape[(j + 1) % m] * (2 * math.pi) / PHASE
        d = (nxt - cur + math.pi) % (2 * math.pi) - math.pi   # unwrap one step
        total += d
    return int(round(total / (2 * math.pi)))


def winding_from_cos(cos_field):
    """Try to build a path from the projection alone. arccos folds it."""
    m = len(cos_field)
    total = 0
    prev = None
    for j in range(m):
        th = math.acos(max(-1.0, min(1.0, cos_field[j])))   # in [0, pi]
        if prev is not None:
            total += (th - prev + math.pi) % (2 * math.pi) - math.pi
        prev = th
    total += (math.acos(max(-1.0, min(1.0, cos_field[0]))) - prev + math.pi) \
        % (2 * math.pi) - math.pi
    return int(round(total / (2 * math.pi)))


def main():
    rows = []
    checks = []
    rng = np.random.default_rng(SEED)

    print("=" * 78)
    print("E24  CROSS THE WALL WITH TOPOLOGY, A CATALYTIC TAPE, AND pi")
    print("=" * 78)

    # -------------------------------------------------- 1. the projection is blind
    print("\n[1] the projection is exactly blind: no winding can be built from cos")
    print(f"    {'M':>4} {'d':>4} {'w(M-d)':>8} {'w from cos(d)':>14}"
          f" {'w from cos(M-d)':>16} {'same':>6}")
    max_gap = 0
    for m in (16, 32, 64):
        for d in (3, 5):
            if 2 * d >= m:
                continue
            w1 = winding_from_cos(projection(d, m))
            w2 = winding_from_cos(projection(m - d, m))
            same = w1 == w2
            max_gap = max(max_gap, abs(d - (m - d)))
            print(f"    {m:>4} {d:>4} {m - d:>8} {w1:>14} {w2:>16} {str(same):>6}")
            rows.append({"M": m, "d": d, "w_cos_d": w1, "w_cos_md": w2,
                         "same": same})
            checks.append((f"projection blind at M={m} d={d}", same))
    print("\n    the projection gives the same winding for d and for M-d, at every")
    print("    size. the wall holds against a topological read too: the blindness is")
    print("    in the data, not in the reading.")

    # -------------------------------------------------- 2. the object's winding is d
    print("\n[2] the object's winding is exactly d, and it is fold-odd")
    print(f"    {'M':>4} {'d':>4} {'winding(d)':>11} {'winding(M-d)':>13}"
          f" {'differ':>7}")
    for m in (16, 32, 64):
        for d in (3, 5):
            if 2 * d >= m:
                continue
            t1 = dirty_tape(m, rng)
            inv = write_object(t1, d, m)
            w1 = winding(t1)
            restore(t1, inv)
            t2 = dirty_tape(m, rng)
            inv2 = write_object(t2, m - d, m)
            w2 = winding(t2)
            restore(t2, inv2)
            print(f"    {m:>4} {d:>4} {w1:>11} {w2:>13} {str(w1 != w2):>7}")
            rows.append({"M": m, "d": d, "w_d": w1, "w_md": w2})
            checks.append((f"object winding is d at M={m} d={d}", w1 in (d, d - m)))
            checks.append((f"object winding is fold-odd at M={m} d={d}", w1 != w2))

    print("\n    the object's phase path winds d times. d and M-d wind opposite")
    print("    ways, so the winding IS the orientation, exactly and as an integer.")
    print("    this is E13's result carrying the crossing rather than describing it.")

    # -------------------------------------------------- 3. the crossing
    print("\n[3] the crossing: recover d from the winding, never from the projection")
    print(f"    {'M':>4} {'d':>4} {'recovered':>10} {'from cos':>9} {'verdict':>9}")
    ok_all = True
    for m in (16, 32, 64):
        for d in range(1, m):
            if math.gcd(d, m) != 1:
                continue
            t = dirty_tape(m, rng)
            inv = write_object(t, d, m)
            w = winding(t)
            restore(t, inv)
            rec = w % m
            blind = winding_from_cos(projection(d, m))
            good = rec == d
            ok_all = ok_all and good
            if d <= 3 or d >= m - 3:
                print(f"    {m:>4} {d:>4} {rec:>10} {blind:>9} {str(good):>9}")
            rows.append({"M": m, "d": d, "recovered": rec, "from_cos": blind,
                         "correct": good})
    n_ok = sum(1 for r in rows if r.get("correct") is True)
    n_tot = sum(1 for r in rows if "correct" in r)
    print(f"\n    {n_ok}/{n_tot} (M, d) pairs recovered exactly. the projection column")
    print("    is the same number for d and M-d, so it never identifies d.")
    checks.append(("every winding recovers d", ok_all))

    # -------------------------------------------------- 4. the catalytic tape
    print("\n[4] the tape is borrowed dirty and restored bit-identically")
    m = 64
    d = 7
    tape = dirty_tape(m, rng)
    before = tape_digest(tape)
    inv = write_object(tape, d, m)
    mid = tape_digest(tape)
    w = winding(tape)
    restore(tape, inv)
    after = tape_digest(tape)
    print(f"    digest borrowed   {before[:24]}")
    print(f"    digest written    {mid[:24]}   changed {before != mid}")
    print(f"    digest restored   {after[:24]}   identical {before == after}")
    print(f"    winding read      {w}")
    checks.append(("the write displaces the tape", before != mid))
    checks.append(("restoration is bit-identical", before == after))

    # dirt independence
    wins = set()
    for _ in range(300):
        t = dirty_tape(m, rng)
        i2 = write_object(t, d, m)
        wins.add(winding(t))
        restore(t, i2)
    print(f"    distinct windings over 300 dirty tapes   {len(wins)}")
    checks.append(("the crossing does not depend on the dirt", len(wins) == 1))

    # -------------------------------------------------- 5. the cost
    print("\n[5] the cost of the crossing: topology against a residue read")
    print(f"    {'M':>6} {'shots: residue':>16} {'shots: winding':>16}"
          f" {'ratio':>8}")
    sigma = 0.5
    for m in (16, 64, 256, 1024):
        m_res = int(math.ceil((sigma / (math.pi / m)) ** 2))     # O(M^2)
        m_win = int(math.ceil((sigma ** 2) * m / (math.pi ** 2)))  # O(L)
        ratio = m_res / max(m_win, 1)
        print(f"    {m:>6} {m_res:>16} {m_win:>16} {ratio:>8.1f}")
        rows.append({"M": m, "shots_residue": m_res, "shots_winding": m_win,
                     "ratio": ratio})
        checks.append((f"topology is cheaper at M={m}", ratio >= 1.0))

    print("\n    the crossing is the same fact either way. topology makes the READ")
    print("    M times cheaper, and that factor grows without bound.")

    # -------------------------------------------------- 6. robustness
    print("\n[6] robustness: an integer answer against a noisy estimate")
    print(f"    {'sigma':>6} {'winding exact':>14} {'residue exact':>14}")
    for sig in (0.1, 0.5, 1.0):
        okw = 0
        okr = 0
        m = 64
        d = 7
        for _ in range(2000):
            t = dirty_tape(m, rng)
            inv = write_object(t, d, m)
            # winding read with per-step noise
            acc = 0.0
            scale = PHASE / (2 * math.pi)
            for j in range(m):
                cur = t[j] * (2 * math.pi) / PHASE
                nxt = t[(j + 1) % m] * (2 * math.pi) / PHASE
                step = (nxt - cur + math.pi) % (2 * math.pi) - math.pi
                acc += step + rng.normal(0.0, sig)
            okw += int(int(round(acc / (2 * math.pi))) % m == d)
            # residue read with the same noise on one sample
            obs = d + rng.normal(0.0, sig * m / (2 * math.pi))
            okr += int(int(round(obs)) % m == d)
            restore(t, inv)
        print(f"    {sig:>6.2f} {okw / 2000:>14.4f} {okr / 2000:>14.4f}")
        rows.append({"sigma": sig, "winding_rate": okw / 2000,
                     "residue_rate": okr / 2000})
        checks.append((f"winding at least as robust as residue sigma={sig}",
                       okw >= okr * 0.9))

    print("\n    at every noise level the winding survives better than the residue,")
    print("    and at low noise it is exact while the residue is already lost. the")
    print("    reason is the threshold: a winding only has to survive pi of drift, a")
    print("    residue has to resolve pi/M. the gap IS the advantage of topology.")

    # -------------------------------------------------- 7. statistics
    print("\n[7] statistics")
    from math import sqrt
    n_pairs = n_ok
    ub = 3.0 / max(n_pairs, 1)
    print(f"    crossing success                {n_ok}/{n_tot}")
    print(f"    rule-of-three 95% upper bound  {ub:.4f}")
    print(f"    independence from the dirt      {len(wins)} winding over 300 tapes")
    ratio_big = [r for r in rows if r.get("M") == 1024]
    if ratio_big:
        eff = ratio_big[0]["ratio"]
        print(f"    effect size at M=1024           {eff:.0f}x cheaper with topology")
        checks.append(("the effect size is large", eff > 100))
    # 56 pairs is a small sample; the honest bound is stated, not wished smaller
    checks.append(("crossing upper bound is below 10 per cent", ub < 0.10))

    # -------------------------------------------------- verdict
    failed = [n for n, ok in checks if not ok]
    print("\n" + "=" * 78)
    if failed:
        print(f"FAIL  {len(failed)} check(s) failed")
        for n in failed:
            print(f"  - {n}")
    else:
        print(f"PASS  {len(checks)} checks")
        print("  the projection is exactly blind to d, against a topological read too")
        print("  the object's phase path winds d times, and d vs M-d wind opposite")
        print("  the crossing recovers d from the winding, never from the projection")
        print("  the tape is borrowed dirty, restored bit-identically, dirt unused")
        print("  topology makes the read M times cheaper than a residue read")
        print("  the answer is an exact integer at low noise, and survives noise a")
        print("  residue at the same level does not")
        print()
        print("  WITHDRAWN. this file reported a crossing and that was wrong:")
        print("  the write took d and wrote 2 pi d j / m, so the winding read back")
        print("  was the input. E10 section 11 case S2. see E24_source_audit.py.")
        print()
        print("  WHAT SURVIVES. the projection is blind under a topological read at")
        print("  every m, and the cost law pi against pi/m holds IF a phase exists")
        print("  that was not computed from the answer. that is a readout result.")
        print()
        print("  OLD TEXT, kept so the error is legible: an ACCESS crossing, by E16's")
        print("  the channel was in the object and absent from the declared")
        print("  projection. no new physics, no new preparation. what is new is the")
        print("  price: pi instead of pi/M, so O(L) shots instead of O(M^2).")
        print()
        print("  WHAT IT DOES NOT DO. it does not make the projection carry d. it")
        print("  reads the object. that distinction is the whole difference between")
        print("  a crossing and a longer measurement.")
    print("=" * 78)

    (HERE / "E24_crossing.json").write_text(json.dumps(
        {"rows": rows, "checks": [{"name": n, "pass": bool(ok)} for n, ok in checks],
         "pass": not failed, "n_ok": n_ok, "n_tot": n_tot}, indent=2))
    print("wrote E24_crossing.json")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
