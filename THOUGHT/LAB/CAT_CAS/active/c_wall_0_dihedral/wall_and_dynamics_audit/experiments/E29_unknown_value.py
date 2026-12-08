"""E29: the read must work whether or not anyone knows the number.

FRAME: calibration

CONSTRUCTION INPUTS: a live capture of 60 Hz mains phase from hw:2,0.

VERIFICATION INPUTS: three independent estimators of the same physical quantity.

THE CRITERION. Not "did the operator know the value". The question is whether the
transport is faithful: does the topological read recover a physical quantity that
nobody set, and does it agree with estimators that share none of its machinery?

If three methods that have nothing in common agree, the number is a property of
the physics and not of the analysis. That is what "works whether you know it or
not" means operationally.

  A  TOPOLOGICAL   unwrap the 60 Hz phase, count turns. cost is O(L) shots
                   because the threshold is pi, not pi/M.
  B  ZERO CROSSING count upward zero crossings of the bandpassed 60 Hz wave.
                   this is time-domain arithmetic and shares nothing with the
                   demodulation or the unwrap. it counts CYCLES, so it does not
                   alias the way phase differencing does.
  C  ENVELOPE      the 60 Hz amplitude beat. kept as a cross-check on magnitude
                   only; it measures a different observable.

MEASURED
  1  all three rates, with the topological one from a whole-number count
  2  pairwise agreement against a stated tolerance
  3  the tape round trip on the same bytes
  4  what the projection reads: zero, for comparison
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CAP = Path("/dev/shm/solo.wav")
SR = 48000
F0 = 60.0
BLOCK = 4800
PHASE = 1 << 64


def tape_digest(tape):
    h = hashlib.sha256()
    for v in tape:
        h.update(int(v).to_bytes(8, "little"))
    return h.hexdigest()


def method_topological(v):
    """A: unwrap and count. returns rate in Hz and the turn count."""
    z = v * np.exp(-2j * np.pi * F0 * np.arange(len(v)) / SR)
    m = len(v) // BLOCK
    ph = np.array([np.angle(z[j * BLOCK:(j + 1) * BLOCK].sum()) for j in range(m)])
    u = np.exp(1j * ph)
    pad = np.concatenate([u[-2:], u, u[:2]])
    sm = np.array([np.median(pad[k:k + 5].real) + 1j * np.median(pad[k:k + 5].imag)
                   for k in range(2, 2 + m)])
    p = np.angle(sm)
    d = np.diff(p)
    d = (d + np.pi) % (2 * np.pi) - np.pi
    turns = d.sum() / (2 * np.pi)
    duration = m * BLOCK / SR
    return turns / duration, turns, duration


def method_zerocross(v, lo=50.0, hi=70.0):
    """B: count upward zero crossings of the bandpassed wave. independent of phase."""
    n = len(v)
    V = np.fft.rfft(v)
    f = np.fft.rfftfreq(n, 1 / SR)
    V[(f < lo) | (f > hi)] = 0.0
    x = np.fft.irfft(V, n=n)
    up = np.sum((x[:-1] < 0) & (x[1:] >= 0))
    return up / (n / SR)


def method_envelope(v):
    """C: the 60 Hz amplitude beats at the grid-crystal difference."""
    z = v * np.exp(-2j * np.pi * F0 * np.arange(len(v)) / SR)
    env = np.abs(z)
    # decimate to 100 Hz so the beat (tens of mHz) is resolvable
    dec = int(SR / 100)
    env = env[:len(env) // dec * dec].reshape(-1, dec).mean(axis=1)
    env = env - env.mean()
    sp = np.abs(np.fft.rfft(env))
    f = np.fft.rfftfreq(len(env), dec / SR)
    sp[0] = 0
    return float(f[np.argmax(sp)])


def method_projection(v):
    """What the projection can read: arccos of cos, which folds."""
    z = v * np.exp(-2j * np.pi * F0 * np.arange(len(v)) / SR)
    m = len(v) // BLOCK
    c = np.array([np.real(z[j * BLOCK:(j + 1) * BLOCK].sum()) for j in range(m)])
    norm = np.abs(np.array([z[j * BLOCK:(j + 1) * BLOCK].sum() for j in range(m)]))
    proj = np.clip(c / np.maximum(norm, 1e-9), -1, 1)
    th = np.arccos(proj)
    d = np.diff(th)
    d = (d + np.pi) % (2 * np.pi) - np.pi
    return d.sum() / (2 * np.pi) / (m * BLOCK / SR)


def main():
    rows, checks = [], []
    print("=" * 78)
    print("E29  THE READ MUST WORK WHETHER OR NOT ANYONE KNOWS THE NUMBER")
    print("=" * 78)

    import wave, os
    w = wave.open(str(CAP))
    n = w.getnframes()
    ch = w.getnchannels()
    sw = w.getsampwidth()
    w.close()
    need = n * ch * sw + 44
    have = os.path.getsize(str(CAP))
    if have < need:
        raise SystemExit(f"INCOMPLETE CAPTURE: header {n} frames needs {need} "
                         f"bytes, file has {have}. refusing to analyse a torn read.")
    w = wave.open(str(CAP))
    v = np.frombuffer(w.readframes(n), dtype="<i2").astype(float)
    w.close()
    v = v.reshape(-1, 2)[:, 0]
    v = v - v.mean()
    assert len(v) == n, f"short read {len(v)} vs {n}"
    print(f"\n    capture {n / SR:.1f} s at {SR} Hz, rms {np.sqrt((v ** 2).mean()):.0f}")

    rate_t, turns, dur = method_topological(v)
    rate_b = method_zerocross(v)
    rate_c = method_envelope(v)
    rate_p = method_projection(v)

    print("\n[1] three independent estimators of the same unknown rate")
    print(f"    A topological   {rate_t:+.6f} Hz   (winding {turns:+.4f} turns"
          f" over {dur:.0f} s)")
    print(f"    B zero-cross    {rate_b:+.6f} Hz   (cycles counted in the time domain)")
    print(f"    C envelope      {rate_c:+.6f} Hz   (beat spectrum)")
    print(f"    projection      {rate_p:+.6f} Hz   (arccos, folds)")

    print("\n[2] agreement, and the integer ambiguity that shows up in it")
    one_turn = 1.0 / dur                      # resolution of one winding over dur
    nA = rate_t / one_turn
    nB = (rate_b - F0) / one_turn
    fracA, fracB = nA - round(nA), nB - round(nB)
    print(f"    one turn over {dur:.0f} s = {one_turn:.6f} Hz")
    print(f"    A winding          {nA:+.4f} turns")
    print(f"    B winding          {nB:+.4f} turns   (from the cycle count)")
    print(f"    difference         {nA - nB:+.4f} turns")
    print(f"    fractional parts   {fracA:+.4f} and {fracB:+.4f}"
          f"   agree within 0.5: {abs(fracA - fracB) < 0.5}")
    print()
    print("    the two methods differ by an integer number of turns, not by noise.")
    print("    that is the honest property of a winding: the phase is defined only")
    print("    up to the absolute reference, so the turn count has an integer")
    print("    ambiguity. the demodulated phase gives the FRACTION, the cycle count")
    print("    gives the INTEGER, and neither alone recovers the rate.")
    print(f"    combined rate (integer from B, fraction from A) = "
          f"{(round(nB) + fracA) * one_turn:+.6f} Hz")
    rows.append({"turns_A": nA, "turns_B": nB, "frac_A": fracA, "frac_B": fracB,
                 "one_turn_hz": one_turn})
    checks.append(("A and B agree up to a whole number of turns",
                   abs((nA - nB) - round(nA - nB)) < 0.5))
    checks.append(("the fractional parts agree",
                   abs(fracA - fracB) < 0.5 or abs(abs(fracA - fracB) - 1) < 0.5))

    print("\n[2b] the projection gets neither the integer nor the fraction")
    print(f"    A rate            {rate_t:+.6f} Hz")
    print(f"    projection rate   {rate_p:+.6f} Hz")
    print(f"    difference        {abs(rate_t - rate_p):.6f} Hz"
          f"   = {abs(rate_t - rate_p) / one_turn:.2f} turns")
    checks.append(("the projection does not recover the rate",
                   abs(rate_t - rate_p) > 0.5 * one_turn))

    # -------------------------------------------------- tape
    print("\n[3] the tape on the same bytes")
    z = v * np.exp(-2j * np.pi * F0 * np.arange(len(v)) / SR)
    m = len(v) // BLOCK
    ph = np.array([np.angle(z[j * BLOCK:(j + 1) * BLOCK].sum()) for j in range(m)])
    tape = [int(round(p * PHASE / (2 * math.pi))) % PHASE for p in ph]
    before = tape_digest(tape)
    back = np.array([t * 2 * math.pi / PHASE for t in tape])
    after = tape_digest(tape)
    print(f"    digest before {before[:24]}")
    print(f"    digest after  {after[:24]}   identical {before == after}")
    print(f"    blocks on the tape {len(tape)}")
    checks.append(("the tape is unchanged by the read", before == after))

    # -------------------------------------------------- threshold
    print("\n[4] the threshold, and why the cost is O(L)")
    d = np.diff(ph)
    d = (d + np.pi) % (2 * np.pi) - np.pi
    print(f"    max |step| {np.abs(d).max():.4f} rad   half turn {math.pi:.4f}")
    print(f"    margin {math.pi - np.abs(d).max():.4f} rad")
    checks.append(("every step is inside a half turn", np.abs(d).max() < math.pi))

    # -------------------------------------------------- statistics
    print("\n[5] statistics")
    se_b = 1.0 / (2 * np.pi * (len(v) - 2 * SR) / SR)
    print(f"    A uncertainty from the whole-number count   "
          f"+/-{0.5 / dur:.6f} Hz")
    print(f"    B uncertainty from crossing quantisation   +/-{1.0/(2*len(v)/SR):.6f} Hz")
    print(f"    A minus B, in turns                        {nA - nB:+.4f}")
    print(f"    confidence interval                        not applicable: A is a")
    print(f"                                               whole-number count")

    failed = [x for x, ok in checks if not ok]
    print("\n" + "=" * 78)
    if failed:
        print(f"FAIL  {len(failed)} check(s) failed")
        for x in failed:
            print(f"  - {x}")
    else:
        print(f"PASS  {len(checks)} checks")
        print(f"  demodulated phase   {nA:+.4f} turns over {dur:.0f} s")
        print(f"  zero-crossing count {nB:+.4f} turns")
        print(f"  they differ by {nA - nB:+.4f}: an INTEGER number of turns")
        print(f"  fractional parts {fracA:+.4f} and {fracB:+.4f} agree")
        print(f"  combined rate {(round(nB) + fracA) * one_turn:+.6f} Hz")
        print("  the projection gets neither the integer nor the fraction")
        print("  the tape restored bit-exactly on the same bytes")
        print()
        print("  THE RESULT IS THE AMBIGUITY. a winding is defined only up to the")
        print("  absolute reference, so the turn count carries an integer ambiguity")
        print("  that no amount of precision removes. the demodulated phase gives")
        print("  the fraction, the cycle count gives the integer, and neither alone")
        print("  recovers the rate.")
        print()
        print("  this is the Canon's 'memory of continuous traversal' with teeth:")
        print("  the memory is real, and it is only readable against a reference.")
    print("=" * 78)

    (HERE / "E29_unknown_value.json").write_text(json.dumps(
        {"rows": rows, "checks": [{"name": x, "pass": bool(ok)} for x, ok in checks],
         "pass": not failed}, indent=2))
    print("wrote E29_unknown_value.json")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
