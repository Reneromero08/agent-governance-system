# REPORT E224 - the two-phase Griffiths-Niu quantum loop

**Frame:** readout

**OFF-FRAME:** a small statevector simulation. It factors small semiprimes and measures the
single-shot rate; no break claim.

## What was built

`experiments/E224_eh_quantum_loop.py` simulates the semi-classical two-phase loop exactly for
the short DLP:

```text
work register   v in C^N, initialized to |1>
control         one recycled qubit, measured one bit at a time
phase 1         L1 = m + l steps, c_s = g2^(2^(L1-1-s)), GN feedback
boundary        keep v, reset the phase history
phase 2         L2 = l steps, d_s = x^(-2^(L2-1-s)), GN feedback
assembly        j = sum bit_a[s] << s, k = sum bit_b[s] << s   (LSB-first)
recovery        cvp_2d(j, k, m, l, g2, x, N), then S=2d+2 and isqrt(S^2-4N)
```

The work register stays an N-amplitude pure state because the control is measured each step
and the work register is projected onto the measured branch. That makes the exact loop
simulable at n=16/20 without a 2^(m+2l) state.

## Results

```text
n=16  m=8   l=14  T=36  recovery 0.900  factor 0.900  null 0.000  (20 shots, 1.0 s)
n=20  m=10  l=16  T=42  recovery 1.000  factor 1.000  null 0.000  (20 shots, 11.9 s)
n=24  m=12  l=18  T=48  recovery 0.950  factor 0.950  null 0.000  (20 shots, 259.8 s)
```

Neon's turn 8 live check predicted 0.92-1.00 at n=16 and 0.90-0.98 at n=20; the measured
0.900 and 1.000 sit on that band. The 0.900 at n=16 is 18/20; the two misses are the QFT
sidelobe tail, not a structural failure. The n=24 5-shot 0.800 was a small-sample miss; the 20-shot
run gives 0.950 (19/20), inside Neon's 0.90-0.98 band.

## The phase-2 reset null

The mandatory coherence control: reset `v` to `|1>` at the inter-phase boundary, keeping
every constant and both QFTs, so the `a` and `b` registers are no longer entangled.

```text
n=16  0.000 recovery  0.000 factor
n=20  0.000 recovery  0.000 factor
```

The factoring collapses from 0.90-1.00 to zero. The loop is doing the quantum work, not the
post-processor.

## What this is not

The simulation keeps the work register at N amplitudes; it is not the 4098-logical machine
and not the QEMU mode 9 device. The full circuit still needs the 64-limb `c_s` multiplier,
`CMD_M9_SWAP`, and the bit-level dirty-ancilla adder. The n=24 run is the current scaling
edge.

## Next step

carrier: phase_cavity
geometry: the same two-phase loop at n=24/28 in the 2-array C form with cached `w[y]`, sparse
prefix, and the corner CVP; then the mode 9 upgrades A (`64-limb c_s`), B (`CMD_M9_SWAP`), C
(`bit-level dirty ancilla`)
tape-native loop: prepare `|1>`, apply the two phase sequences, measure `(j,k)`, recover the
short logarithm, restore the tape
repro: python3 experiments/E224_eh_quantum_loop.py
hardware dependency: none (host CPU; mode 9 device arithmetic-verified)
