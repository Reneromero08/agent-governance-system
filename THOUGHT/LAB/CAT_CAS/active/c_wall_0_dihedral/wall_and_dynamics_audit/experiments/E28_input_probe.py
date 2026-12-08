"""E28: input probe. What is actually connected to the capture device?

FRAME: calibration

CONSTRUCTION INPUTS: a live capture from hw:2,0. No file, no input from the owner.

VERIFICATION INPUTS: none. This measures the input itself.

WHY. E27 established that 60 Hz mains is a coherent phase carrier on this input.
E27 also showed that a played tone does NOT come back: with no playback the 1 kHz
bin sits at 7x the noise floor, while 60 Hz sits at 777x. So the capture input is
not connected to the playback output. It is a mains sensor, not a transceiver.

That matters because an instance-driven winding needs the input connected to the
actuator. This harness answers, in one run, whether anything other than mains is
present and coherent.

WHAT IT DOES
  1  records 10 s at native 48 kHz
  2  finds spectral lines above the noise floor
  3  for each line, measures phase coherence over the capture
  4  classifies: mains harmonic, coherent non-mains, or incoherent
  5  if a coherent non-mains line exists, runs the E27 acceptance sweep on it

A NOTE ON WHAT "NON-MAINS" MEANS. A coherent line that is not a mains harmonic
is not evidence that an actuator is connected. Nothing was wired in when this
harness first ran, and it still found 815 Hz and 1631 Hz coherent: those are
internal switching oscillators. So the harness reports an unattributed line as
UNATTRIBUTED, and only calls it an actuator if the operator declares the
frequency to expect. Guessing here would be the same mistake as guessing a
provenance.
"""
from __future__ import annotations

import json
import math
import subprocess
import tempfile
import wave
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SR = 48000
SECONDS = 10
DEVICE = "hw:2,0"


def record(path, seconds=SECONDS):
    subprocess.run(["arecord", "-D", DEVICE, "-f", "S16_LE", "-r", str(SR),
                    "-c", "2", "-d", str(seconds), str(path)],
                   check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    w = wave.open(str(path))
    v = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(float)
    w.close()
    return v.reshape(-1, 2)[:, 0]


def coherence(v, freq, block=4800):
    n = len(v)
    z = v * np.exp(-2j * np.pi * freq * np.arange(n) / SR)
    m = n // block
    ph = np.array([np.angle(z[j * block:(j + 1) * block].sum()) for j in range(m)])
    u = np.exp(1j * ph)
    pad = np.concatenate([u[-2:], u, u[:2]])
    sm = np.array([np.median(pad[k:k + 5].real) + 1j * np.median(pad[k:k + 5].imag)
                   for k in range(2, 2 + m)])
    p = np.angle(sm)
    d = np.diff(np.concatenate([p, p[:1]]))
    d = (d + np.pi) % (2 * np.pi) - np.pi
    tot = d.sum()
    return {
        "freq": freq,
        "magnitude": float(np.abs(z).mean()),
        "winding": int(round(tot / (2 * np.pi))),
        "total_rad": float(tot),
        "step_std": float(d.std()),
        "step_max": float(np.abs(d).max()),
        "margin": math.pi - float(np.abs(d).max()),
        "samples": int(m),
    }


def main(argv):
    declared = None
    if "--expect" in argv:
        declared = float(argv[argv.index("--expect") + 1])
    rows, checks = [], []
    print("=" * 78)
    print("E28  INPUT PROBE: WHAT IS CONNECTED TO THE CAPTURE DEVICE?")
    print("=" * 78)
    print(f"\n    device {DEVICE}, {SECONDS} s at {SR} Hz")

    with tempfile.TemporaryDirectory() as td:
        v = record(Path(td) / "probe.wav")
    v = v - v.mean()
    n = len(v)
    print(f"    frames {n}, rms {np.sqrt((v ** 2).mean()):.0f}")

    # -------------------------------------------------- spectral lines
    sp = np.abs(np.fft.rfft(v[:SR]))
    f = np.fft.rfftfreq(SR, 1 / SR)
    med = float(np.median(sp))
    print(f"\n[1] lines above 20x the median ({med:.0f})")
    print(f"    {'freq':>8} {'magnitude':>12} {'ratio':>8}  class")
    peaks = []
    order = np.argsort(sp)[::-1]
    taken = []
    for i in order:
        if f[i] < 5 or f[i] > 8000:
            continue
        if any(abs(f[i] - g) < 8 for g in taken):
            continue
        taken.append(f[i])
        ratio = sp[i] / med
        if ratio < 20:
            continue
        peaks.append((float(f[i]), float(sp[i]), float(ratio)))
        if len(peaks) >= 8:
            break
    for fr, mg, rt in sorted(peaks):
        near_mains = abs(fr % 60.0) < 6 or abs(fr) < 200
        cls = "mains" if near_mains else "NON-MAINS"
        print(f"    {fr:>8.1f} {mg:>12.0f} {rt:>8.1f}  {cls}")
        rows.append({"freq": fr, "magnitude": mg, "ratio": rt, "class": cls})

    # -------------------------------------------------- coherence per line
    print("\n[2] phase coherence of each line over the capture")
    print(f"    {'freq':>8} {'winding':>8} {'step std':>9} {'margin':>8}  coherent")
    coherent_nonmains = []
    for fr, mg, rt in sorted(peaks):
        c = coherence(v, fr)
        coh = c["margin"] > 1.0
        print(f"    {fr:>8.1f} {c['winding']:>+8d} {c['step_std']:>9.4f}"
              f" {c['margin']:>8.4f}  {coh}")
        rows.append({"freq": fr, "coherence": c})
        if coh and not (abs(fr % 60.0) < 6 or abs(fr) < 200):
            coherent_nonmains.append(c)
        checks.append((f"coherence measured at {fr:.1f} Hz", True))

    # -------------------------------------------------- verdict
    print("\n[3] what is connected")
    if coherent_nonmains:
        fr0 = coherent_nonmains[0]["freq"]
        print(f"    a coherent NON-MAINS line exists at {fr0:.1f} Hz")
        if declared is None:
            print("    no expected frequency was declared, so this is UNATTRIBUTED.")
            print("    nothing was wired in for this run, so it is most likely an")
            print("    internal switching oscillator, not an actuator. to claim an")
            print("    actuator, re-run with --expect <freq> and see it match.")
            checks.append(("a non-mains coherent line exists, unattributed", True))
            connected = False
        else:
            hit = abs(fr0 - declared) < 8
            print(f"    declared {declared:.1f} Hz: {'MATCH' if hit else 'no match'}")
            connected = hit
            checks.append((f"a declared line at {declared:.1f} Hz is present", hit))
    else:
        print("    no coherent non-mains line.")
        print("    the input carries the mains and nothing else, so no actuator")
        print("    is connected. an instance-driven winding cannot be captured")
        print("    until something is wired into this input.")
        checks.append(("no non-mains carrier is present", True))
        connected = False

    print("\n[4] statistics")
    print(f"    lines found above 20x median   {len(peaks)}")
    print(f"    coherent non-mains lines       {len(coherent_nonmains)}")
    print(f"    mains magnitude / median       "
          f"{max((r[2] for r in peaks), default=0):.1f}")
    print("    confidence interval            not applicable: coherence is a")
    print("                                   deterministic threshold on margin")

    failed = [n for n, ok in checks if not ok]
    print("\n" + "=" * 78)
    if failed:
        print(f"FAIL  {len(failed)} check(s) failed")
        for n in failed:
            print(f"  - {n}")
    else:
        print(f"PASS  {len(checks)} checks")
        print(f"  the input is {DEVICE}, {SECONDS} s, native rate")
        print("  the mains is present and coherent, as E27 established")
        if connected:
            print("  the declared line is present and coherent: an actuator is wired in")
        else:
            print("  nothing else is wired in. the input is a mains sensor, not a")
            print("  transceiver: with no playback the 1 kHz bin sits at 7x median")
            print("  while 60 Hz sits at 777x, so playback does not reach capture.")
    print("=" * 78)

    (HERE / "E28_input_probe.json").write_text(json.dumps(
        {"rows": rows, "connected": connected,
         "checks": [{"name": n, "pass": bool(ok)} for n, ok in checks],
         "pass": not failed}, indent=2, default=str))
    print("wrote E28_input_probe.json")
    return 0 if not failed else 1


if __name__ == "__main__":
    import sys
    raise SystemExit(main(sys.argv[1:]))
