# REPORT E221 - the adelic product-formula pilot at 48 bits

**Frame:** readout

**OFF-FRAME:** a yield measurement. No break, no order route, no jackpot.

## What ran

```text
N             215541170296787 = 14975711 * 14392717   (48 bits)
E48 QS        factor 14392717 in 5.65 s, 34 relations
factor base   d = 2262 primes, B = 19997
l-adic set    S = 24 small primes
lattice       2287 rows, LLL 71.56 s
short rows    8, every fac = 0, z_bits = 48
adelic yield  0 / 8
checks        4 / 4 (QS factor, rows computed, yield measured, no-jackpot clause)
json          experiments/E221_adelic.json
```

The pilot answers a narrower question than the adelic claim: what do the first eight
LLL rows of the current construction yield? They yield nothing, and the classical QS
factors the same N in 5.65 s while the LLL alone costs 71.56 s.

## Why this is not a falsification

The v1 lattice is not the Neon `L_adelic`. Three defects:

1. No identity coefficient block. The reduced rows are generator combinations, but the
   exponent vector of a row is not extractable, so the row cannot be turned into a
   relation candidate without solving for its coefficients.
2. No modular wrap rows. The l-adic coordinates were added as plain integers, not modulo
   `s - 1`. A congruence needs the `(s - 1)` multiples in the lattice; without them the
   short rows do not enforce `prod l_i^e_i = N (mod s)`.
3. No target row with the correct sign. The construction needs the public `N` as a target
   with `-dlog(N)`, so a short vector with last coordinate `+1` means
   `prod l_i^e_i = N (mod s)` and `z` divisible by every `s` in `S`.

So the 0/8 measures the old wrapper, not the idea. The honest status of the adelic claim
is **untested**.

## Cost datum

At 48 bits, plain QS is 5.65 s. The 2287-row LLL is 71.56 s. Any adelic route has to beat
the QS wall, not just produce relations, and the wall at 48 bits is already small. The
useful comparison is yield per second at 64-80 bits, where QS is 3.6 s at 64 and 126 s at
80 (E136).

## Next

```text
E221 v2   identity coefficient block + modular (s-1) wrap rows + signed N target
          plain Schnorr CVP null at matched dimension
          E48 QS at 32/40/48 bits as the baseline
          size ladder 24/32/48 bits, then 64/72/80
```

The falsifier is now specified in `goals/PREREG_E221_ADELIC.md`. If the adelic/plain
yield ratio stays at or below 1, the re-encoding is falsified at that size and the line
returns to the 2-array tape.

## v2 result (deterministic, seed 22100)

The v2 lattice has the identity coefficient block, the modular `(s-1)` wrap rows, and the
signed `N` target. `S = (3,5,7,11)` is excluded from the exponent base so the `l`-adic
unit is defined, and stays in the smoothness base. `C = 2^20`, `W = 2^12`, `K = 2^20`.

```text
size  arm      smooth/cand   per cand   congruence
24b   plain       25/60       0.417        -
24b   adelic      43/109      0.394      0.899
32b   plain        0/10       0.000        -
32b   adelic       4/22       0.182      1.000
40b   plain        0/10       0.000        -
40b   adelic       0/10       0.000      1.000
total plain       25/80       0.312
total adelic      47/141      0.333
plain + post-filter (z divisible by all four)   0
```

The total ratio is 1.88, but the candidate ratio is 1.76. At 24 bits, where the counts are
large enough to compare, the adelic per-candidate yield is *below* plain (0.394 vs 0.417)
and the adelic `z` is larger (median 25 bits vs 14). The constraint is satisfied, and the
price is paid in log balance. The 32-bit 4/22 vs 0/10 is suggestive but the plain arm
produced only one candidate per trial; it is not a matched null.

The one real effect: plain candidates almost never satisfy all four congruences
(probability ~1/1155), so the plain+post-filter arm is empty. The lattice does buy
congruent candidates at 1.76x the candidate count. It does not yet buy smoother candidates.

**Verdict:** the v2 form is not falsified at `d = 2304`, but it shows no per-candidate
smoothness advantage at `d = 32..64`. The 1.88x total is a candidate-count effect. The next
test must use a matched plain null (BKZ plus enumeration at the same candidate count) and
`d = 512..1024`, where the candidate count can actually scale.

## E220 label correction

The E220 case called "84q" is `N = 201306109` (28 bits) with `t = 56` phase qubits; the
legacy label is `3n`, not 84 qubits. The 2-array factored it 6/6 with gcd 16381. The 90q
case is `N = 1073217479` (30 bits), `t = 60`, still running.

## v3 result: matched candidate counts (deterministic, seed 22130)

v2 compared different candidate counts. v3 fixes that: both arms generate candidates by the
same rule, the `t=1` target row plus the 90 shortest `t=0` rows with signs, and the larger
arm is subsampled to the smaller arm's count. Every trial has 120 candidates per arm.

```text
size   arm      smooth/cand   per cand   LLL time   t=1 rows per reduction
24b/256 plain     427/720      0.593      0.5 s      1
24b/256 adelic    384/720      0.533      0.6 s     20
32b/512 plain      51/480      0.106      8 s        1
32b/512 adelic    176/480      0.367     10 s       58
total  plain      478/1200     0.398
total  adelic     560/1200     0.467
```

The 32b/512 lead did not survive a `C/W` sweep, which is the variable Neon identified as
the confound. At low `C/W` the plain arm is starved; at high `C/W` it is not.

```text
C/W    matched n   plain/cand   adelic/cand
2^7      240         0.075        0.371
2^11     240         0.125        0.304
2^15     240         0.113        0.188
2^19     240         0.042        0.125
2^23     240         0.300        0.142
```

At `C/W=2^23` plain wins 2.1x. The high-SNR quantity is the median cofactor after dividing
out the forced modulus `M_S = 1155`:

```text
C/W=2^7   seed 21  plain med_cof 32   adelic 27
C/W=2^7   seed 22  plain med_cof 37   adelic 25
C/W=2^23  seed 21  plain med_cof 24   adelic 30
C/W=2^23  seed 22  plain med_cof 30   adelic 32
```

Best plain is 24 bits, best adelic 25. The adelic arm never beats tuned plain, and the kill
criterion (adelic must beat plain by at least 5 bits to justify `d=2048`) is not close.

## Why the line is closed: adelic conservation of volume

Gemini 4 Neon's turn 6 argument, which the `med_cof` data matches: forcing
`M_S = prod s` to divide `z` restricts the exponent lattice to `L_S` of index
`Phi_S = prod (s-1)`, so `det(L_Arch intersect L_S) = Phi_S * det(L_Arch)`. Each finite
prime buys `log2(s)` bits of divisibility at a determinant cost of `log2(s-1)`. The maximum
net gain over plain Archimedean CVP is

```text
log2(M_S / Phi_S) = sum_s log2(s/(s-1)) <= log2(e^gamma ln B) = O(log log B)
```

which is 1.27 bits for `S=(3,5,7,11)` and under 4 bits even for every prime below 10^4,
while excluding `S` from the exponent base costs about 4 bits. The measured tuned
`med_cof` confirms the direction: adelic is 1 to 8 bits worse, not better.

**Verdict: the `L_adelic` Schnorr-CVP re-encoding is closed.** Candidate count scales with
`d` (188 `t=1` rows at `d=1024` vs 1), but that is a constant-factor generation effect, not
a `poly(log N)` route, and the per-candidate quality is worse once `C/W` is tuned. The
`d=2048` run is cancelled as a route; a 40b/`d=1024` confirmation was already in flight and
will be recorded as confirmation only.

### 40b/1024 confirmation (default `C/W=2^8`)

```text
32b/1024, 3 trials, 120 matched per arm:  plain 0.075   adelic 0.474
40b/1024, 2 trials, 120 matched per arm:  plain 4/120 and 3/120
                                          adelic 9/120 and 4/120
totals over 600 matched candidates:       plain 49/600 = 0.082
                                          adelic 204/600 = 0.340
```

The adelic arm is above plain at 40 bits, but this is the same `C/W=2^8` regime where the
plain arm is starved. The tuned `C/W=2^23` measurement gives plain `med_cof` 24-30 against
adelic 30-32, and the volume ceiling is 1.27 bits. The 40b/1024 row therefore confirms the
low-`C/W` artifact, not a scaling route. It does not reopen the line.

The timing probe stands as the one reusable datum:

```text
d=256   LLL 0.55/0.79 s   t=1 rows 1 / 20
d=512   LLL 8.35/10.28 s  t=1 rows 1 / 58
d=1024  LLL 105/135 s     t=1 rows 1 / 188
```

## Next step

carrier: phase_cavity
geometry: `qemu_phase_tape` Mode 9, the `2n+2` reversible dirty-ancilla modular multiplier
at `n=2048` (4098 logical), the Ekera-Hastad `t=1.5n` feed-forward controller, and a Stim
surface-code error budget
tape-native loop: borrow the dirty ancilla register, windowed modular multiply, uncompute
to the SHA-256 checkpoint, emit one syndrome stream, restore the tape
repro: python3 experiments/E222_qemu_mode9_ft_qpe.py
hardware dependency: none (QEMU device; host CPU)
