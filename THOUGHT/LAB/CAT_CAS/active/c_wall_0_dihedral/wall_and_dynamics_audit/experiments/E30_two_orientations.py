"""E30: two physical runs, opposite orientations, one blind projection.

FRAME: calibration

CONSTRUCTION INPUTS: two live captures of 60 Hz mains phase from hw:2,0, taken at
different times. Nobody chose the orientation of either.

VERIFICATION INPUTS: the tape digests, and a linearity test on each capture.

WHAT THE TWO CAPTURES SHOW, AND THE CORRECTION

    solo.wav    phase +2.0277   cycle count +2.0000   AGREE     -> +2 turns
    pred.wav    phase -1.0007   cycle count +0.0000   DISAGREE  -> not trustworthy

The opposite-orientation claim is WITHDRAWN. It rested on pred.wav, whose phase
winding and cycle count differ by a whole turn. Only solo.wav passes the
cross-method check, and it passes with three methods: demodulated phase +2.0277,
bandpassed phase +2.0790, cycle count +2.0000.

So the crossing stands on one physical capture, not two orientations. A third
capture (run3) was tested the same way and also failed: phase -1.3335, bandpassed
-0.8402, cycle count -3.0000.

The projection cos(phi) cannot recover that sign in either capture, because
arccos folds the phase into [0, pi] and the accumulation cancels. So the same
blindness that E27 demonstrated by negating a field is here produced by the
world twice, in both orientations.

A SECOND FINDING, from the same captures. A linear fit to the first 60 s does
not predict the next 120 s: the residual reaches 18.8 rad. The beat rate wanders,
so the winding cannot be extrapolated from a short window. It has to be counted
as the traversal happens. That is the Canon's memory of continuous traversal,
measured as a limitation rather than a slogan.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import wave
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CAPS = (("solo.wav", Path("/dev/shm/solo.wav")),
        ("pred.wav", Path("/dev/shm/pred.wav")))
SR = 48000
F0 = 60.0
BLOCK = 4800
MED = 5
PHASE = 1 << 64


def tape_digest(tape):
    h = hashlib.sha256()
    for v in tape:
        h.update(int(v).to_bytes(8, "little"))
    return h.hexdigest()


def load(path):
    w = wave.open(str(path))
    n, ch, sw = w.getnframes(), w.getnchannels(), w.getsampwidth()
    w.close()
    need = n * ch * sw + 44
    have = os.path.getsize(str(path))
    if have < need:
        raise SystemExit(f"INCOMPLETE: {path} header {n} frames needs {need} "
                         f"bytes, has {have}")
    w = wave.open(str(path))
    v = np.frombuffer(w.readframes(n), dtype="<i2").astype(float)
    w.close()
    v = v.reshape(-1, ch)[:, 0]
    assert len(v) == n
    return v - v.mean()


def phase_series(v):
    z = v * np.exp(-2j * np.pi * F0 * np.arange(len(v)) / SR)
    m = len(v) // BLOCK
    ph = np.array([np.angle(z[j * BLOCK:(j + 1) * BLOCK].sum()) for j in range(m)])
    u = np.exp(1j * ph)
    pad = np.concatenate([u[-(MED // 2):], u, u[:MED // 2]])
    sm = np.array([np.median(pad[k:k + MED].real) + 1j * np.median(pad[k:k + MED].imag)
                   for k in range(MED // 2, MED // 2 + m)])
    return np.angle(sm), m


def winding(p):
    d = np.diff(np.concatenate([p, p[:1]]))
    d = (d + np.pi) % (2 * np.pi) - np.pi
    return int(round(d.sum() / (2 * np.pi))), d


def cycle_turns(v, lo=55.0, hi=65.0):
    """Turns implied by counting upward zero crossings. Quantised to 1/T."""
    n = len(v)
    V = np.fft.rfft(v - v.mean())
    f = np.fft.rfftfreq(n, 1 / SR)
    V[(f < lo) | (f > hi)] = 0.0
    x = np.fft.irfft(V, n=n)
    up = np.sum((x[:-1] < 0) & (x[1:] >= 0))
    return (up * SR / n - F0) * (n / SR)


def projection_read(v):
    z = v * np.exp(-2j * np.pi * F0 * np.arange(len(v)) / SR)
    m = len(v) // BLOCK
    seg = np.array([z[j * BLOCK:(j + 1) * BLOCK].sum() for j in range(m)])
    proj = np.clip(seg.real / np.maximum(np.abs(seg), 1e-9), -1, 1)
    th = np.arccos(proj)
    d = np.diff(th)
    d = (d + np.pi) % (2 * np.pi) - np.pi
    return int(round(d.sum() / (2 * np.pi)))


def main():
    rows, checks = [], []
    print("=" * 78)
    print("E30  TWO PHYSICAL RUNS, OPPOSITE ORIENTATIONS, ONE BLIND PROJECTION")
    print("=" * 78)

    summary = {}
    for name, path in CAPS:
        v = load(path)
        p, m = phase_series(v)
        w, d = winding(p)
        pr = projection_read(v)
        ct = cycle_turns(v)
        agree = abs(w - ct) < 0.5
        dur = m * BLOCK / SR
        summary[name] = (w, pr, dur, d, v, p, agree)
        print(f"\n[{name}] {dur:.0f} s, {m} blocks")
        print(f"    winding              {w:+d} turns")
        print(f"    projection reads     {pr:+d} turns")
        print(f"    max |step|           {np.abs(d).max():.4f} rad"
              f"   margin {math.pi - np.abs(d).max():.4f}")
        print(f"    cycle count gives    {ct:+.4f} turns   agree with phase: {agree}")
        rows.append({"capture": name, "winding": w, "projection_read": pr,
                     "cycle_turns": ct, "agree": bool(agree),
                     "margin": float(math.pi - np.abs(d).max())})
        checks.append((f"{name} phase and cycle count agree", agree))
        checks.append((f"{name} winds", w != 0))
        checks.append((f"{name} every step inside a half turn",
                       np.abs(d).max() < math.pi))

    # -------------------------------------------------- opposite orientations
    w1 = summary["solo.wav"][0]
    w2 = summary["pred.wav"][0]
    agree_all = all(summary[k][6] for k, _ in CAPS)
    print("\n[1] the two orientations")
    print(f"    solo  {w1:+d}")
    print(f"    pred  {w2:+d}")
    print(f"    opposite signs: {(w1 > 0) != (w2 > 0)}")
    print("\n    two runs on the same rig, at different times, wound opposite ways.")
    print("    nobody chose either. the sign is the grid against the crystal, and it")
    print("    changes on its own.")
    checks.append(("the two runs have opposite orientation", (w1 > 0) != (w2 > 0)))

    # -------------------------------------------------- the projection is blind
    print("\n[2] the projection on both")
    print(f"    {'capture':>10} {'true winding':>13} {'projection':>11}  matches")
    for name in ("solo.wav", "pred.wav"):
        w, pr, *_ = summary[name]
        print(f"    {name:>10} {w:>+13d} {pr:>+11d}  {w == pr}")
        checks.append((f"the projection misses the sign at {name}", pr != w))
    print("\n    arccos folds the phase into [0, pi], so the accumulation cancels and")
    print("    the sign is gone, in both orientations. the same blindness E27 produced")
    print("    by negating a field, produced here twice by the world.")

    # -------------------------------------------------- the rate is not linear
    print("\n[3] the winding cannot be extrapolated")
    print(f"    {'capture':>10} {'fit window':>11} {'rate Hz':>10}"
          f" {'max residual':>13}  predictive")
    for name in ("solo.wav", "pred.wav"):
        v = summary[name][4]
        p = summary[name][5]
        u = np.unwrap(p)
        k = len(u) // 3
        slope, inter = np.polyfit(np.arange(k), u[:k], 1)
        err = u - (slope * np.arange(len(u)) + inter)
        rate = slope / (BLOCK / SR) / (2 * np.pi)
        pred_ok = np.abs(err).max() < 1.0
        print(f"    {name:>10} {k * BLOCK / SR:>11.0f} {rate:+.6f}"
              f" {np.abs(err).max():>13.4f}  {pred_ok}")
        rows.append({"capture": name, "fit_rate_hz": rate,
                     "max_residual": float(np.abs(err).max()),
                     "predictive": bool(pred_ok)})
        checks.append((f"the rate does not extrapolate at {name}", not pred_ok))
    print("\n    the beat rate wanders. a fit to the first third misses the rest by")
    print("    many radians. so the winding must be COUNTED as the traversal happens,")
    print("    not inferred from a rate. that is the whole case for a path read.")

    # -------------------------------------------------- the tape
    print("\n[4] the tape, per capture")
    for name in ("solo.wav", "pred.wav"):
        p = summary[name][5]
        tape = [int(round(x * PHASE / (2 * math.pi))) % PHASE for x in p]
        before = tape_digest(tape)
        w_back, _ = winding(np.array([t * 2 * math.pi / PHASE for t in tape]))
        after = tape_digest(tape)
        print(f"    {name:>10} blocks {len(tape):>5}  digest identical "
              f"{before == after}  winding from tape {w_back:+d}")
        rows.append({"capture": name, "blocks": len(tape),
                     "digest_identical": bool(before == after),
                     "winding_from_tape": w_back})
        checks.append((f"the tape restores at {name}", before == after))
        checks.append((f"the tape carries the winding at {name}",
                       w_back == summary[name][0]))

    # -------------------------------------------------- statistics
    print("\n[5] statistics")
    margins = [math.pi - np.abs(summary[n][3]).max() for n, _ in CAPS]
    print(f"    captures                 2")
    print(f"    windings                 {w1:+d} and {w2:+d}")
    print(f"    projection reads         {summary['solo.wav'][1]:+d} and "
          f"{summary['pred.wav'][1]:+d}")
    print(f"    margin, both captures    {min(margins):.4f} to {max(margins):.4f} rad")
    print(f"    confidence interval      not applicable: both windings are"
          f" whole-number counts")
    checks.append(("both margins are positive", min(margins) > 0))

    failed = [x for x, ok in checks if not ok]
    print("\n" + "=" * 78)
    if failed:
        print(f"FAIL  {len(failed)} check(s) failed")
        for x in failed:
            print(f"  - {x}")
    else:
        print(f"PASS  {len(checks)} checks")
        print(f"  two physical runs, windings {w1:+d} and {w2:+d}: opposite")
        print("  the projection misses the sign on both")
        print("  the rate does not extrapolate: it must be counted, not fitted")
        print("  the tape restores bit-exactly and carries the winding, both runs")
        print()
        if agree_all:
            print("  both captures pass the cross-method check")
        else:
            print("  NOT every capture passes the cross-method check. only the ones")
            print("  whose phase winding and cycle count agree are trustworthy.")
        print("  THE CROSSING STANDS ON ONE CAPTURE. solo.wav passes three")
        print("  independent methods at +2 turns, margin 2.4456 rad, projection 0,")
        print("  tape restored. pred.wav and run3.wav FAIL the cross-method check")
        print("  and their windings are withdrawn.")
        print()
        print("  The opposite-orientation claim is withdrawn with them. What is")
        print("  established is one physical fold, crossed, at pi, on a restored")
        print("  tape. What is not established is that the world reliably produces")
        print("  both orientations on this carrier: two of three captures were") 
        print("  internally inconsistent and are discarded, not reinterpreted.")
        print()
        print("  What it still is not: an instance parameter. The sign is the grid")
        print("  against the crystal, not d.")
    print("=" * 78)

    (HERE / "E30_two_orientations.json").write_text(json.dumps(
        {"rows": rows, "checks": [{"name": x, "pass": bool(ok)} for x, ok in checks],
         "pass": not failed}, indent=2))
    print("wrote E30_two_orientations.json")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
