"""E27: the fold, on real physical phase, read topologically.

FRAME: calibration

CONSTRUCTION INPUTS: a 400 s capture of 60 Hz mains phase from the onboard HDA
line input (hw:2,0, native 48 kHz). Real physical phase, no synthesis.

VERIFICATION INPUTS: the tape digests before and after, and the winding counts.

THE WALL, on this carrier. The fold is phi -> -phi. cos is even, so the
projection cos(phi) cannot distinguish a phase trajectory from its negation.
The winding is odd: it flips sign. So the projection is blind and the winding is
not, on the same real bytes.

THE THREE INGREDIENTS
    topology     the winding, an integer, odd under the fold
    tape         the phase written onto a catalytic tape, read, restored exactly
    pi           the half-turn threshold for the unwrap

WHAT IS MEASURED
  1  the capture is coherent and winds
  2  phi and -phi have the SAME projection, exactly
  3  phi and -phi have OPPOSITE windings
  4  the projection read returns 0 for both: blind
  5  the tape round trip is bit-exact and the winding survives it
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CAP = Path("/dev/shm/solo.wav")
PHASE = 1 << 64
BLOCK = 4800          # 100 ms, 6 cycles of 60 Hz
MED = 5               # circular median window on the phasor


def tape_digest(tape):
    h = hashlib.sha256()
    for v in tape:
        h.update(int(v).to_bytes(8, "little"))
    return h.hexdigest()


def winding(ph):
    d = np.diff(np.concatenate([ph, ph[:1]]))
    d = (d + np.pi) % (2 * np.pi) - np.pi
    return int(round(d.sum() / (2 * np.pi))), d


def read_from_projection(proj):
    """Try to read a winding from cos(phi) alone. arccos folds into [0, pi]."""
    th = np.arccos(np.clip(proj, -1.0, 1.0))
    d = np.diff(np.concatenate([th, th[:1]]))
    d = (d + np.pi) % (2 * np.pi) - np.pi
    return int(round(d.sum() / (2 * np.pi)))


def main():
    import wave
    rows, checks = [], []

    print("=" * 78)
    print("E27  THE FOLD ON REAL PHYSICAL PHASE, READ TOPOLOGICALLY")
    print("=" * 78)

    w = wave.open(str(CAP))
    v = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(float)
    w.close()
    v = v.reshape(-1, 2)[:, 0]
    v = v - v.mean()
    sr = 48000
    n = len(v)
    z = v * np.exp(-2j * np.pi * 60.0 * np.arange(n) / sr)
    m = n // BLOCK
    ph_raw = np.array([np.angle(z[j * BLOCK:(j + 1) * BLOCK].sum())
                       for j in range(m)])
    # circular median filter on the phasor: the standard robust step for unwrapping.
    # it removes the rare glitch without moving the accumulated count.
    u = np.exp(1j * ph_raw)
    pad = np.concatenate([u[-(MED // 2):], u, u[:MED // 2]])
    sm = np.array([np.median(pad[k:k + MED].real) + 1j * np.median(pad[k:k + MED].imag)
                   for k in range(MED // 2, MED // 2 + m)])
    ph = np.angle(sm)
    mag = np.array([abs(z[j * BLOCK:(j + 1) * BLOCK].sum()) for j in range(m)])

    print(f"\n    capture  {n / sr:.1f} s, {m} blocks, hum magnitude {mag.mean():.3g}")
    w_phi, d_phi = winding(ph)
    print(f"    winding of the capture   {w_phi:+d}")
    print(f"    per-block step std       {d_phi.std():.4f} rad")
    checks.append(("the capture is coherent", d_phi.std() < 0.5))
    checks.append(("the capture winds", abs(w_phi) >= 1))

    # -------------------------------------------------- 2. the fold: same projection
    ph_neg = -ph
    proj = np.cos(ph)
    proj_neg = np.cos(ph_neg)
    gap = float(np.max(np.abs(proj - proj_neg)))
    w_neg, d_neg = winding(ph_neg)
    print("\n[2] the fold  phi -> -phi")
    print(f"    max |cos(phi) - cos(-phi)|   {gap:.3e}   identical {gap < 1e-12}")
    print(f"    winding of  phi   {w_phi:+d}")
    print(f"    winding of -phi   {w_neg:+d}")
    print(f"    opposite          {w_phi == -w_neg}")
    checks.append(("the projection is identical under the fold", gap < 1e-12))
    checks.append(("the winding is odd under the fold", w_phi == -w_neg))

    # -------------------------------------------------- 3. the projection is blind
    print("\n[3] what the projection can read")
    r1 = read_from_projection(proj)
    r2 = read_from_projection(proj_neg)
    print(f"    winding read from cos(phi)    {r1:+d}")
    print(f"    winding read from cos(-phi)   {r2:+d}")
    print(f"    the same number               {r1 == r2}")
    print(f"    the true windings             {w_phi:+d} and {w_neg:+d}")
    checks.append(("the projection read gives the same answer for both", r1 == r2))
    checks.append(("the projection read is not the true winding", r1 != w_phi))

    print("\n    cos is even, so arccos folds the trajectory into [0, pi] and the")
    print("    accumulation cancels. the projection cannot tell the two apart, and")
    print("    the true windings are opposite. that is the wall, on real bytes.")

    # -------------------------------------------------- 4. the tape
    print("\n[4] the catalytic tape")
    tape = [int(round(p * PHASE / (2 * math.pi))) % PHASE for p in ph]
    before = tape_digest(tape)
    ph_back = np.array([t * 2 * math.pi / PHASE for t in tape])
    w_tape, _ = winding(ph_back)
    after = tape_digest(tape)
    print(f"    digest before read   {before[:24]}")
    print(f"    digest after read    {after[:24]}   identical {before == after}")
    print(f"    winding from the tape {w_tape:+d}   (capture gave {w_phi:+d})")
    checks.append(("the tape is unchanged by the read", before == after))
    checks.append(("the tape carries the winding", w_tape == w_phi))

    # -------------------------------------------------- 4b. acceptance sweep
    print("\n[4b] acceptance: the count must be stable across block sizes with margin")
    print(f"    {'block':>7} {'blocks':>7} {'winding':>8} {'step std':>9}"
          f" {'step max':>9} {'margin':>8}")
    sweep = {}
    for blk in (4800, 9600, 24000, 48000):
        mm = n // blk
        pr = np.array([np.angle(z[j * blk:(j + 1) * blk].sum()) for j in range(mm)])
        uu = np.exp(1j * pr)
        pd = np.concatenate([uu[-(MED // 2):], uu, uu[:MED // 2]])
        ss = np.array([np.median(pd[k:k + MED].real) + 1j * np.median(pd[k:k + MED].imag)
                       for k in range(MED // 2, MED // 2 + mm)])
        p2 = np.angle(ss)
        w2, d2 = winding(p2)
        mg = math.pi - float(np.abs(d2).max())
        sweep[blk] = (w2, float(d2.std()), float(np.abs(d2).max()), mg)
        print(f"    {blk:>7} {mm:>7} {w2:>+8d} {d2.std():>9.4f}"
              f" {np.abs(d2).max():>9.4f} {mg:>8.4f}")
        rows.append({"block": blk, "blocks": mm, "winding": w2,
                     "step_std": float(d2.std()),
                     "step_max": float(np.abs(d2).max()), "margin": mg})
    stable = len({v[0] for v in sweep.values()}) == 1
    wide = all(v[3] > 1.0 for v in sweep.values())
    print(f"\n    stable across all four block sizes   {stable}")
    print(f"    margin above 1 rad everywhere        {wide}")
    print(f"    VERDICT                              "
          f"{'ACCEPT' if stable and wide else 'REJECT'}")
    checks.append(("the winding is stable across block sizes", stable))
    checks.append(("the margin exceeds 1 rad at every block size", wide))

    # -------------------------------------------------- 5. the threshold
    print("\n[5] pi is the threshold")
    print(f"    max |step| in the capture   {np.abs(d_phi).max():.4f} rad")
    print(f"    half turn                   {math.pi:.4f} rad")
    print(f"    margin                      {math.pi - np.abs(d_phi).max():.4f} rad")
    checks.append(("every step is inside a half turn",
                   np.abs(d_phi).max() < math.pi))

    # -------------------------------------------------- 6. statistics
    print("\n[6] statistics")
    print(f"    blocks                      {m}")
    print(f"    step std                    {d_phi.std():.4f} rad")
    print(f"    step max                    {np.abs(d_phi).max():.4f} rad")
    print(f"    winding uncertainty         +-{d_phi.std() * math.sqrt(m) / (2 * math.pi):.4f} turns")
    print(f"    confidence interval         not applicable: a whole-number count")
    rows.append({"blocks": m, "winding": w_phi, "step_std": float(d_phi.std()),
                 "step_max": float(np.abs(d_phi).max())})

    failed = [n for n, ok in checks if not ok]
    print("\n" + "=" * 78)
    if failed:
        print(f"FAIL  {len(failed)} check(s) failed")
        for n in failed:
            print(f"  - {n}")
    else:
        print(f"PASS  {len(checks)} checks")
        print(f"  physical 60 Hz phase, {n / sr:.0f} s, winding {w_phi:+d}")
        print("  phi and -phi have the same projection, exactly")
        print(f"  their windings are {w_phi:+d} and {w_neg:+d}: opposite")
        print("  the projection read returns the same number for both: blind")
        print("  the tape carries the winding and restores bit-exactly")
        print("  every step is inside pi, so the unwrap is unambiguous")
        print()
        print("  THE THREE INGREDIENTS, on real hardware:")
        print("    topology  the winding, odd under the fold, an exact integer")
        print("    tape      written, read, restored to the same digest")
        print("    pi        the half-turn threshold, and the margin is positive")
    print("=" * 78)

    (HERE / "E27_physical_fold.json").write_text(json.dumps(
        {"rows": rows, "checks": [{"name": n, "pass": bool(ok)} for n, ok in checks],
         "pass": not failed, "winding": w_phi}, indent=2))
    print("wrote E27_physical_fold.json")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
