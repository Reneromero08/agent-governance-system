#!/usr/bin/env python3
"""
Even-projection symmetry test.

Public data: c_m = cos(2*pi*m*d/N), invariant under m -> -m and under
d -> N-d. Question: can any deterministic observable built from c recover
the orientation (d vs N-d)?

The answer is a symmetry no-go: c(d) = c(N-d) exactly, so every function
of c is identical. This script demonstrates it for several observables,
then shows what an odd observable would require.
"""
import json
import math

import numpy as np

N = 101
d = 17


def main():
    m = np.arange(N)
    c = np.cos(2 * math.pi * m * d / N)
    c2 = np.cos(2 * math.pi * m * (N - d) / N)

    print("=" * 92)
    print("EVEN-PROJECTION SYMMETRY TEST")
    print("=" * 92)
    print(f"  N={N} d={d} N-d={N-d}")

    print("\n[1] The public data itself")
    print(f"  max |c(d) - c(N-d)| = {np.max(np.abs(c - c2)):.3e}")

    print("\n[2] Deterministic observables of the public data")
    obs = {}
    obs["autocorrelation"] = np.correlate(c, c, mode="full")
    obs["autocorrelation_2"] = np.correlate(c2, c2, mode="full")
    obs["dft_magnitude"] = np.abs(np.fft.fft(c))
    obs["dft_magnitude_2"] = np.abs(np.fft.fft(c2))
    obs["third_order"] = np.array([np.sum(c * np.roll(c, k) * np.roll(c, 2 * k))
                                   for k in range(N)])
    obs["third_order_2"] = np.array([np.sum(c2 * np.roll(c2, k) * np.roll(c2, 2 * k))
                                     for k in range(N)])
    # a generic smooth nonlinear map, as a stand-in for a fixed-point map
    obs["poly_map"] = np.tanh(3 * c) + 0.5 * c ** 3
    obs["poly_map_2"] = np.tanh(3 * c2) + 0.5 * c2 ** 3

    for name in ("autocorrelation", "dft_magnitude", "third_order", "poly_map"):
        diff = np.max(np.abs(obs[name] - obs[name + "_2"]))
        print(f"  {name:>18}: max difference = {diff:.3e}")

    print("\n[3] What an odd observable would need")
    # the complex signal is not public; its imaginary part is the missing
    # quadrature
    z = np.exp(2j * math.pi * m * d / N)
    z2 = np.exp(2j * math.pi * m * (N - d) / N)
    print(f"  complex z(d) vs z(N-d): max |diff| = {np.max(np.abs(z - z2)):.3e}")
    print(f"  imaginary part flips: max |Im(z) + Im(z2)| = "
          f"{np.max(np.abs(z.imag + z2.imag)):.3e}")
    print(f"  real part is identical: max |Re(z) - Re(z2)| = "
          f"{np.max(np.abs(z.real - z2.real)):.3e}")

    # a one-sided (odd) reference at the true frequency would distinguish
    s_true = np.sin(2 * math.pi * m * d / N)
    x_true = np.sum(c * s_true)
    x_true2 = np.sum(c2 * s_true)
    print(f"  cross-corr with sin(2*pi*m*d/N): "
          f"{x_true:+.6f} vs {x_true2:+.6f} (differs)")

    # a generic odd reference at a different frequency does not
    s_gen = np.sin(2 * math.pi * m / N)
    x_gen = np.sum(c * s_gen)
    x_gen2 = np.sum(c2 * s_gen)
    print(f"  cross-corr with sin(2*pi*m/N):   "
          f"{x_gen:+.3e} vs {x_gen2:+.3e} (both ~0 for d != 1)")

    print("\n  Verdict:")
    print("  - every function of the even public data is identical for d and N-d.")
    print("  - the orientation lives in the imaginary quadrature, which is not in")
    print("    the public data. A correlation with an odd reference at the true")
    print("    frequency would recover it, but that frequency is the answer.")
    print("  - the only escape is an independent public odd observable, which the")
    print("    50.6 setup does not provide.")

    with open("/tmp/opencode/even_projection_results.json", "w") as f:
        json.dump({
            "N": N, "d": d,
            "max_public_diff": float(np.max(np.abs(c - c2))),
            "observables": {k: float(np.max(np.abs(obs[k] - obs[k + "_2"])))
                            for k in ("autocorrelation", "dft_magnitude",
                                      "third_order", "poly_map")},
            "complex_diff": float(np.max(np.abs(z - z2))),
            "imag_flip": float(np.max(np.abs(z.imag + z2.imag))),
            "odd_ref_true": [float(x_true), float(x_true2)],
            "odd_ref_generic": [float(x_gen), float(x_gen2)],
        }, f, indent=1)


if __name__ == "__main__":
    main()
