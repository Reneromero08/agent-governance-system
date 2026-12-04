"""E40: the readout chain on real devices. QEMU guest -> EVO4 DAC -> HDA ADC.

FRAME: calibration

CONSTRUCTION INPUTS: the four WAVs generated inside a QEMU guest built from the host
kernel, a private initramfs, and a virtio ext4 image. oscgen.c is the guest program.

VERIFICATION INPUTS: the digital WAV and the analog capture of the same cell, the two
winding estimators, and the 1 kHz tone-to-band ratio.

THIS IS NOT THE HARDWARE CELL. The phase dynamics is computed by the guest CPU, so the
cell is class (a) of the no-go: it tests the analog readout, not a physical oscillator
network. The EVO4 is the DAC and the HDA line-in is the ADC. The physical substrate
remains goals/HARDWARE_CELL_SPEC.md.

Run:  python3 E40_qemu_evo.py --dir /tmp/opencode/qemu_join
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import wave

SR = 48000
F0 = 1000.0
B = 4800
CELLS = ("fm", "null", "defect", "random")


def load(path: Path, dtype: str):
    w = wave.open(str(path))
    n, ch = w.getnframes(), w.getnchannels()
    raw = w.readframes(n)
    w.close()
    return np.frombuffer(raw, dtype=dtype).astype(float).reshape(-1, ch)


def block_phasors(a, channel):
    t = np.arange(len(a)) / SR
    z = a[:, channel] * np.exp(-2j * np.pi * F0 * t)
    m = len(z) // B
    return np.array([z[j * B:(j + 1) * B].sum() for j in range(m)])


def winding(psi):
    u = np.unwrap(psi)
    est_a = float((u[-1] - u[0]) / (2 * np.pi))
    s, c = np.sin(psi), np.cos(psi)
    est_c = 0
    for j in range(1, len(psi)):
        if s[j - 1] < 0 <= s[j] and c[j] > 0:
            est_c += 1
        elif s[j - 1] >= 0 > s[j] and c[j] > 0:
            est_c -= 1
    return est_a, est_c


def digital(path: Path):
    a = load(path, "<i4")
    psi = np.angle(block_phasors(a, 0)) - np.angle(block_phasors(a, 1))
    est_a, est_c = winding(psi)
    return est_a, est_c, len(psi) * B / SR


def analog(path: Path):
    a = load(path, "<i2")
    z0, z1 = block_phasors(a, 0), block_phasors(a, 1)
    mag = np.abs(z0) + np.abs(z1)
    idx = np.flatnonzero(mag > 0.15 * mag.max())
    lo, hi = int(idx[0]), int(idx[-1]) + 1
    psi = np.angle(z0[lo:hi]) - np.angle(z1[lo:hi])
    est_a, est_c = winding(psi)
    dur = (hi - lo) * B / SR
    mono = a[:, 0] - a[:, 0].mean()
    spec = np.abs(np.fft.rfft(mono))
    freq = np.fft.rfftfreq(len(mono), 1 / SR)
    i = int(np.argmax(np.where((freq > 990) & (freq < 1010), spec, 0)))
    med = float(np.median(spec[(freq > 500) & (freq < 1500)]))
    return est_a, est_c, dur, float(spec[i] / max(med, 1.0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="/tmp/opencode/qemu_join")
    args = ap.parse_args()
    root = Path(args.dir)

    print("=" * 78)
    print("E40  QEMU GUEST -> EVO4 DAC -> HDA ADC")
    print("=" * 78)
    rows, checks = [], []
    print(f"\n{'cell':>8} {'digital rate':>13} {'analog rate':>12} {'d rate':>9}"
          f" {'A':>7} {'C':>3} {'|A-C|':>6} {'1kHz':>7}")
    for cell in CELLS:
        dig_a, dig_c, dig_t = digital(root / f"osc_{cell}.wav")
        ana_a, ana_c, ana_t, ratio = analog(root / f"cap_{cell}.wav")
        dr = dig_a / dig_t
        ar = ana_a / ana_t
        print(f"{cell:>8} {dr:>+13.4f} {ar:>+12.4f} {ar - dr:>+9.4f}"
              f" {ana_a:>+7.2f} {ana_c:>3d} {abs(ana_a - ana_c):>6.3f} {ratio:>7.1f}")
        rows.append({"cell": cell, "digital_rate": dr, "analog_rate": ar,
                     "delta_rate": ar - dr, "analog_a": ana_a,
                     "analog_c": ana_c, "agreement": abs(ana_a - ana_c),
                     "duration": ana_t, "tone_ratio": ratio,
                     "digital_a": dig_a, "digital_c": dig_c})
        checks.append((f"{cell}: digital estimators agree",
                       abs(dig_a - dig_c) < 0.5))
        checks.append((f"{cell}: analog estimators agree",
                       abs(ana_a - ana_c) < 0.5))
        checks.append((f"{cell}: analog tone ratio > 100", ratio > 100))
        checks.append((f"{cell}: analog rate within 0.01 of digital",
                       abs(ar - dr) < 0.01))

    order_d = [r["digital_rate"] for r in rows]
    order_a = [r["analog_rate"] for r in rows]
    d_ok = order_d[1] > order_d[0] > max(order_d[2], order_d[3])
    a_ok = order_a[1] > order_a[0] > max(order_a[2], order_a[3])
    print(f"\nordering null > fm > defect/random: digital {d_ok}  analog {a_ok}")
    checks.append(("the instance ordering survives the analog path", d_ok and a_ok))

    failed = [name for name, ok in checks if not ok]
    print("\n" + "=" * 78)
    if failed:
        print(f"FAIL  {len(failed)} check(s) failed")
        for name in failed:
            print(f"  - {name}")
    else:
        print(f"PASS  {len(checks)} checks")
        print("  the readout chain is validated on real devices.")
        print("  NOT the hardware cell: the dynamics is computed by the guest CPU, so")
        print("  this is class (a). the physical carrier remains unspecified on this bench.")
    print("=" * 78)

    out = {"rows": rows, "checks": [{"name": n, "pass": bool(ok)}
                                    for n, ok in checks], "pass": not failed}
    (Path(__file__).resolve().parent / "E40_qemu_evo.json").write_text(
        json.dumps(out, indent=2))
    print("wrote E40_qemu_evo.json")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
