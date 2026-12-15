# The Wall: complete record

- **Date:** 2026-12-01; updated 2026-12-02 (E175)
- **Scope:** what was built, what was measured, what was withdrawn, and where it stands.
- **Evidence:** 206 experiments, 2840 checks, 2737 pass. One hundred three failures: E30's is
  deliberate (it fails its own cross-method check, and should); E35's two are a
  mis-specified validity gate, recorded and not rescored, then replaced by E36's
  pre-registered correction; E37's one is the shape check at `(128,96)`, the partial
  replication reported in 6e; E56's nine are the full RSA trace, which does not
  separate the exponent bits, recorded in 6u; E57's six are the Kocher total-time
  attack, which has no signal, recorded in 6v; E58's six are the conditional-subtraction
  Kocher, which also has no signal, recorded in 6w. E66b's tone-ratio metric is the one calibration
  failure in 6ae; E68's twelve are the CF-only denominator gap, recorded in 6ag. E74's one is the float QPE restore at N=8192 (1.16e-12 vs 1e-12), recorded in 6am. E75's four are the order-zoom recovery, the pow check, the work above the exact posterior, and the O(BQlogN) bound; the ACZ zoom passes, 6an. E77's seven are the two order recoveries, the two pow checks, the two factors, and the 65535 factor set; the tape is bit-exact, the order grid still aliases, 6ap. E100's one is the m=4 factoring-loop miss: the self-seeded WalkSAT found no factor at N=143=11*13, while pycosat validates the CNF and the tape restores 30/30, 6bj. E103's one is the division-encoding m=6 miss: the strengthened C search found no divisor at m=6..8, while pycosat validates the division CNF, 6bm. E105's one is the t=w control passing: the CF plus the multiple search also recovers these orders at t=w, so the t=2w precision prediction was too strong, 6bo. E107's two are the orbit-basis Kitaev recovery and pow/factor: the compressed state fits the tape and restores, but the E81 MSB-first no-feedback bit convention reads cosine signs, not phase bits, 6bq. E108's two are the full-state source order and pow/factor at w=17..20: the corrected LSB readout works on the eigenstate and the orbit compression, but the |1> superposition does not pin the phase, 6br. E110's two are the sine-bit eigenstate phase/map: the bits are fragile at the truncation boundary for non-dyadic r, and the |1> source also fails, 6bt. E111's three are the semiclassical QFT distribution validation, the w=21-22 order, and the pow/factor: the circuit matches only N=15, 6bu. E112's one is the second conditional constant: the QPE bits are independent, so the per-bit marginal is the target, 6bv. E153's three are the native half hidden and candidate hidden gates, plus the fixed 0.65 shuffle threshold, recorded in 6dh. E165's three are the below-null arithmetic address pattern, the no-floor-separation check, and the negative sign agreement, recorded in 6dt. E166's seven are the audio-tape read/restore failures, recorded in 6du. E167's six are the dual-reference tape read/restore failures, recorded in 6dv. E168a's five are the long-cell tape read/restore failures, recorded in 6dw. E168b's four are the time-reversed tape read failures, recorded in 6dx. E172's three are the depth-2 public-phase read/restore failures, recorded in 6ea. E173's one is the third-pair fold test, which the pair-difference readout cannot see, recorded in 6eb. E174's one is the marginal n=3 harmonic ladder, recorded in 6ec.
- **Correction (E116):** E111's three failures are two implementation bugs, not a
  circuit-family wall: the control qubit was not reset to |0> after each measurement,
  and the H after the reset had the wrong sign. E116 fixes both; the corrected
  circuit matches qpe_distribution from the coherent |1> source (no r) and recovers
  r>1e5 at w=21,22, 6by. E113's dyadic p0 and E114's rank obstruction were measured
  on the buggy circuit and are withdrawn as obstructions.
- **Read this first if you want the answer:** section 7.

---

## 1. What the wall is

A phase field `phi` is read through a projection. For the fold this record is about,
the projection is the cosine:

```text
the public data is   cos(phi)
the fold is          phi -> -phi
cos is even, so       cos(phi) = cos(-phi)
```

Two orientations of the same field are indistinguishable through the projection. That
is the wall. It is not a hardness assumption and it is not about effort. The sign of the
phase accumulation is **absent from the projection**, not merely hard to extract.

The quantity that survives the fold is the **winding**: how many whole turns the phase
traverses. A winding is odd under the fold. `+2` becomes `-2`.

So the question this record answers is:

> can the orientation be recovered from a physical phase field, at a cost that is not
> exponential, with the substrate restored exactly?

---

## 2. The instrument

```text
substrate    a catalytic tape. phases are integers mod 2^64, so restoration is exact
carrier      60 Hz mains, captured on hw:2,0 at native 48 kHz
read         the winding. an integer, obtained two independent ways
threshold    pi. half a turn. not pi/M
cost         O(L) shots, against O(N^2) for reading a residue
```

Three results fix the design.

**The read is two estimators, not one.** A phase unwrap and a zero-crossing count, which
share no arithmetic. A capture is accepted only if they agree to within half a turn.
Single-method windings were wrong five times in this record; the cross-check caught
every one.

**The threshold is `pi`, not `pi/M`.** Reading a residue `d` in `Z_M` from `2 pi d / M`
needs precision `pi/M`, so the cost grows as `M^2`. A winding only needs `pi`, because
adjacent windings are a whole turn apart. Measured: 1022x cheaper at `M = 1024`.

**A winding is only readable against a reference.** The phase is defined up to the
absolute reference, so the turn count carries an integer ambiguity that no precision
removes. The demodulated phase gives the fraction, the cycle count gives the integer.

---

## 3. The record, in order

### 3a. The wall's algebra, closed

| id | what it establishes | checks |
|---|---|---|
| E10 | `I(o;x) + H(x\|o) = H(x)` exactly. The wall is `H(x\|o)`, the carrier's conditional entropy. A 0.18% entropy difference gives a 100% readout difference, and exactly zero. | 73 |
| E11 | the budget is per-relation: additive over channels, not poolable. A blind channel stays exactly blind however good its neighbours are. | 20 |
| E12 | the orientation fold and the period-finding fold are the **same involution**: `gcd(a^j - 1, N) = gcd(a^(r-j) - 1, N)` over 634 pairs, 0 mismatches. | 54 |
| E13 | the wall rebuilt on `S^1`. `sigma: phi -> -phi`, fixed at `0` and `pi`, quotient `[0, pi]`. Winding is fold-odd. The bit model is the two-element shadow of the phase theorem. | 37 |
| E14 | the **catalytic condition**: restoration is free exactly when the loop commutes with the readout observable. Over 1681 gate configurations, no loop exceeds the carrier's content. | 31 |
| E15 | general alphabet (`I + H(x\|o) = log2 K`), general prior (`H(o)` caps the budget), and `n_eff = m(1-rho)/(1+rho)` under autocorrelation. | 19 |
| E16 | a working readout proves the wall was **access**, not representation. The odd channel is not a function of the public channel, by explicit collision. | 14 |
| E17 | each realization classified by **trace distance**: sampled grating `D = 0`; continuous grating `D = sqrt(5)/3` with overlap exactly `2/3`; `S^1` winding `D = 1`. | 53 |
| E18 | the projection is lossy, not the object. Integer lattice blind to `6e-15`; half lattice distinguishes at `1.000000`. **Not a crossing**, and labelled as such. | 13 |
| E19 | `.holo` objects compose, along an **equivariant link**. Inherited invariants compose over the plain product; relational ones need the link to commute with the fold. | 33 |
| E20 | the crossing is one bit: the sign separating `d` from `M-d`. The enumeration of phase sources has six rows; the missed row was the sieve. | 46 |
| E21 | correlated noise moves the wall the **wrong** way: AR(1) at `rho = 0.9` costs 19x more than iid. Only coherence removes the scaling. | 21 |
| E22 | the RSA bridge on real numbers. 11/11 objects recover a factor and its complement; 4/4 independent routes agree on the same unordered pair; `p = 0` against a permutation null. `p` and `q` used only in verification. | 48 |
| E23 | the catalytic tape with a topological read. Winding `O(L)`, residue `O(N^2)`. 5000 reuses, one answer, tape intact. A closed path restores as it goes. | 25 |

### 3b. Two withdrawals, then the physical route

| id | outcome | checks |
|---|---|---|
| E24 | **WITHDRAWN as S2.** The write took `d` and wrote `2 pi d j / m`, then read the winding back as `d`. The input to the write was the answer. | 31 |
| E24 audit | the writer refuses **every** field a mathematical instance can supply: object provenance `['d']`, public `['d','public']`. An AST walk shows no `d` in the solver; the refusal comes from provenance. | 19 |
| E25 | the acceptance certificate: 8 checks (bytes, pre-registration, capture, null, measurement, restoration, no-answer, independence). A **spec**, not a gate. | 8 |
| E26 | a real capture on a Phenom II X6, pre-registered before the bytes existed. The side channel is real (`eps 0.445`, `z 10`) and refused on independence. Winding 0 on every arm. | 9 |

### 3c. Finding a carrier, and finding the bug

| id | outcome | checks |
|---|---|---|
| survey | **corrected.** `plughw:2,0` residual `14.4176` rad (ALSA plug layer resamples); `hw:2,0` residual `0.1028` rad. Same signal, same card. | -- |
| E27 | a verified whole-number winding from physical phase: `+2` turns, stable across block sizes 4800/9600/24000/48000, margin `2.4456` rad, projection reads `0`, tape digest identical. | 11 |
| E28 | the capture input is a **mains sensor, not a transceiver**. With no playback the 1 kHz bin sits at 7x median while 60 Hz sits at 777x. Nothing is wired in. | 9 |
| E29 | a winding is only readable **against a reference**. Demodulated phase `+2.0277`, zero crossings `+1.0000`, differing by an integer number of turns. | 5 |
| E30 | **FAILS on purpose.** Claimed two physical orientations; `pred.wav` phase `-1.0007` versus cycle count `+0.0000`. Withdrawn. | 16 |
| E31 | five captures, three methods each. 3/5 accepted. 2 rejected with whole-turn disagreements. **Not transient.** | 4 |
| E32 | the failures are **contaminated captures**, not a defective read. When a capture is clean the estimators agree to `<0.01` turns; when it is not, every method fails. Interpolated FFT dropped (off by up to `0.98` turns). | 8 |
| E33 | **the contamination was CLIPPING.** `peak 32768 of 32767`, `67365` clipped samples in 5 s. Line Boost was at maximum. Fixed with `amixer -c 2 cset numid=28 0`. | 7 |
| E34 | the **source audit**, closed. A source is acceptable when the solver does not set its parameter. Provenance `{grid, crystal}` passes; `{solver, d}` and `{solver, rotor}` are refused. | 12 |
| E35 | the **join**, first cell. thrml block Gibbs has amplitude and no carrier; the Kuramoto cell separates instances but its validity gate rejects the analytic null. Formal horn `NO SIGNAL`, not rescored. | 12 |
| E36 | the **confirmatory join**, fresh seeds, one gate replaced on the null's evidence. Valid 9/9, horn `INSTANCE`. `S_ring(0.6) = 0.1910` vs `S_rand2reg(0.6) = 0.0882`, disjoint CIs. | 9 |
| E39 | **class 5 at small N.** QPE with a circuit built from `(N, a, t, w)`, no order parameter. Four pairs, 300 shots, `100%` recovery after the standard convergent-multiple step. L5 mechanism, not an advantage. | 8 |
| E38 | `fix2` softmin at `T = 6000`, 15 independent random inits. `0/15` solved, late mean `0.7957`, slope `-3.59e-6` per unit. Horn `FLOOR`: neither a witness nor re-symmetrization. | 3 |
| E37 | the coupling-point law at `(128,96)` and `(256,160)`. Endpoint effect replicates in both (`+0.667`, `+1.000`, Fisher `1.3e-3`, `1.1e-5`). Inverted-U shape replicates at `(256,160)` but not at `(128,96)`, where `h=4` and `h=16` give `0/24`. **Partially replicated.** | 48 |
| E40 | QEMU guest -> EVO4 DAC -> HDA ADC. Rates match the digital to `0.0074` turns/s; ordering survives; estimators agree 4/4. Validates the readout, not the carrier. | 17 |
| E41 | the commuting read of the class-5 carrier. `I(s/r; r) = 0.851` bits (CI `[0.547, 1.509]`), MAP `0.625`, against `log2(r)` and MAP `1.000` for QPE. It narrows `r` but cannot determine it; the measurement is forced for an exact read. **Consumptive, not catalytic.** | 6 |
| E42 | the order as a clock of frequency `1/r`. A commuting read needs `r^4` shots (`17,305,600` at `r=64`) against `13` QPE qubits; slope `3.796 +- 0.028`. `poly(N)`, not `poly(log N)`. | 4 |
| E43 | the QPE branch restores with fidelity `p_x`, at most `1/order`. The exact read is consumptive. | 8 |
| E44 | the lab's 20.x Moire/CRT scanner, run. `O(sqrt N)`, slope `0.329 +- 0.090`, 56-bit in `4.8 s`, 2048-bit ~`1e302 s`. Real, and not `poly(log N)`. | 7 |
| E45 | the arccos route. The even data plus the range prior contains `d`; precision cost `N^2.5` samples (slope `2.55 +- 0.20`), worse than the scanner's `sqrt N`. The wall is precision, not absolute absence, for this route. | 8 |
| E46 | the latent-lattice birthday collision. `slope 0.670 +- 0.102`, so `O(sqrt N)` or worse, not `N^(1/4)`. The collision is mod `N`; the `N^(1/4)` needs the unknown `p`. **No improvement.** | 7 |
| E47 | sparse winding at `n = 2^i`. Zero hits; one hit needs `K ~ sqrt(r_N)`, e.g. `216,754` samples at 40 bits against `K=79`. **The scanner with extra steps.** | 6 |
| E48 | the 21.2 sieve core (Dixon/QS). 64-bit in `9.6 s` against the scanner's `~773 s`; GNFS at 2048 bits `2^117`. **Subexponential, not `poly(log N)`.** | 6 |
| E49 | the 20.9 phase oracle. Autocorrelation needs `M > r_N`; 24-bit `M=16,384` vs `sqrt N=4,096`, 28+ bits `M>2^20`. **The scanner, worse.** | 4 |
| E50 | the 20.12 resonant shatter. Post-processes the scanner's `p`; `3.19x` the scan time; recovered a true gear in `6/8` trials, failed at 40/48 bits. **Not `poly(log N)`, and unreliable.** | 16 |
| E51 | structured attacks. Fermat close `3/3` at 0 steps; Wiener small `d` `3/3`; Coppersmith high bits `3/3`. Random RSA breaks none reliably; Fermat hit the 200k cap at 56 bits. **Conditional, not general.** | 15 |
| E52 | the quantum resource count. `4098` logical, `~6-20M` physical, `1.8e6x` E39's 11 qubits; classical sieve `2^117`. **The quantum route is `poly(log N)` and physically out of reach.** | 4 |
| E53 | side channel + Coppersmith. At E26's `eps=0.445`, `~3,400-3,900` queries break 40-56 bits and `~59,000` extrapolate to RSA-2048; `eps=0.5` fails. **A conditional `poly(log N)` break of a leaky implementation.** | 9 |
| E54 | the physical timing leak on the Ryzen. `eps 0.044/0.037/0.002` at 8 reps; `Q=41/42/35`; attack `2/2`, `2/2`, `1/2`; constant-time safe. **A physical conditional break, not general RSA.** | 9 |
| E55 | the catalytic side-channel accumulator. The E54 bits on the E23 tape; every bit restored; `Gamma` `77.3 -> 7,160.3`, growth `93x`; constant-time null fails. **The catalytic substrate and the leak are one loop.** | 18 |
| E56 | the full RSA decryption. Decryption correct; per-step trace does **not** separate the exponent bits (effect `0.123/-0.023/-0.054`); `d` wrong; factor fails. **A negative: the E54/E55 synthetic step is not the full implementation.** | 15 |
| E57 | the Kocher total-time attack. Mean gap `0.011/0.009/0.008`; bit errors `20/21/33`; `d` wrong; factor fails; null no factor. **No signal: the software modmul is too constant-time for this model.** | 12 |
| E58 | the conditional-subtraction modpow. Quotient-popcount Kocher at `Q=3000/20000`; bit errors `22-29`; `d` wrong; factor fails; null no factor. **No signal: the software timing route is exhausted.** | 12 |
| E60 | the real library test. OpenSSL 3.5.5; RSA-1024 decrypt correct (`71.1 +- 2.1 us`); `BN_mod_exp_mont_consttime` present; E59 local table true. **The library default is constant-time; the local break does not extend.** | 6 |
| E61 | the non-consttime OpenSSL stack spy. `found 0` for the window and consttime paths; the `BN_mod_exp` table is in the `BN_CTX` heap, not the stack. **The stack spy fails; no extension.** | 5 |
| E62 | the cross-process Flush+Reload. Separate victim/attacker processes; `d` via stdin, never in the shared mapping; bit errors `0.60/1.00/0.20` vs null `18.60/21.60/26.60`; factor 5/5; `d-free` 5/5. **The E59 table break is genuine across process boundaries.** | 21 |
| E63 | the adaptive cosine zoom on 50.14. 95-100% exact, n=8..16; median queries `248-573` (slope `1.246`); constant-size work; fixed-data MAP work ratio `0.5x-111.1x`; single-k fails; orientation not recovered. **The 50.14 fixed point is poly(log N) on a tunable cosine oracle.** | 32 |
| E63b | the construction-budget control. The construction's own `M ~ sqrt N` samples recover `d` 10/10 at n=8..14 under an O(N) MAP; work `0.8x-44.2x` the ACZ work. **The 50.14 wall is the estimator, not the data.** | 4 |
| E64 | the restarted ACZ. Four independent branches, pooled-likelihood selection; 200/200 exact at n=8..16; one first-run miss (n=12) recovered; zero selection errors; slope `1.007`; `30x` cheaper than the fixed MAP at n=16. **The catastrophic miss is removed; still conditional on the tunable oracle.** | 24 |
| E65 | the 20.x oracle-supply test. 20.5, 20.9, 20.11 all fail C1-C4 (no `(k,d)` callable, no per-query frequency, deterministic, mod-exp phase). **The ACZ oracle is not supplied; a reconfigurable source is a new requirement.** | 12 |
| E66 | the audio oracle, stereo setup. `aplay` rejects the 2-channel WAV on the 4-channel EVO4; no tone played. **SETUP_INVALID, checks excluded.** | 0 |
| E66b | the audio oracle, 4-channel. Phase fit `d=22.976` (true 23), `R^2=0.99999`, residual `0.048`; null `-0.006`; drift `0.011`; ACZ 23 in 3 queries; scan 23 in 32; tone ratio 5.3-8.2 fails the >50 metric. **The analog oracle and the adaptive recovery are physically demonstrated at N=64; PARTIAL.** | 9 |
| E67 | the analog ACZ at N=256. Phase fit `d=90.997` (true 91), `R^2=1.00000`, residual `0.0441`; null `0.213`; drift `0.0688`; ACZ 91 in 3 queries; scan 91 in 128; orientation 165 -> 91. **The analog oracle and the 42.7x adaptive advantage are physically demonstrated at N=256; the orientation bit is still not recovered.** | 11 |
| E154 | the analog cosine oracle at N=1024. Phase fit `d=367.000`, `R^2=1.00000`, residual `0.0102`; null `0.009`; drift `0.0013`; ACZ 367 in 3 queries; scan 367 in 256; orientation 657 -> 367; tone ratio 61-176. **The E40 chain scales to N=1024; the orientation bit is still not recovered.** | 11 |
| E155 | the analog cosine oracle at N=4096. Phase fit `d=1466.999`, `R^2=1.00000`, residual `0.0098`; null `-0.094`; drift `0.0022`; ACZ 1467 in 4 queries; scan 1467 in 256; orientation 2629 -> 1467; tone ratio 25-173. **The E40 chain scales to N=4096; the orientation bit is still not recovered.** | 11 |
| E156 | the compressed orbit QPE at 2048 bits. 2048-bit semiprime, p=q=1 mod 1024, public base order 64/256/1024; orbit state `M*r <= 2^21`; QPE recovers the order; factor nontrivial; tape restores; random-base null `lambda` 2038 bits. **A small-order public base is factored without the 2^2048 state; the random-base case is not.** | 24 |
| E157 | the blind control-size and phase-source sampling null. With `limit_denominator(M)`/`(K)`, control prefix fails for `M<r`, sample fails for `K<r`; both pass at `M,K>=r`; E156 `M=2r` passes; random-base null 2038 bits; small-order state cap 2^22. **The phase source is not compressible below the order; the random-base case needs ~2^2038.** | 19 |
| E158 | the fixed-budget random-base phase-source probe. E85 recursive state T=18/20/22 on a=2: blind recovery fails; E156 full orbit passes; Kitaev c/r control passes only with the phase supplied; lambda 2038 bits; fixed budget 2^22. **The 2^2048 phase source is not prepared by the fixed-budget public state.** | 12 |
| E159 | the native arithmetic phase-drive probe on the Phenom E151 channel. n=8; small a=15, large a=3, random null; preflight 2.2; R=0.9920/0.9904/0.9920; cstd 0.1265/0.1391/0.1264; mean offset -1.3727/-1.4327/-1.3949. **The channel follows the sender phase; the arithmetic target and the null are indistinguishable.** | 10 |
| E160 | the carrier-state arithmetic phase source. E85 state with the public value phase: small-order p_top=0.00716, random-phase null 1.5e-5/3.8e-6; random-base arithmetic 1.5e-5/3.9e-6, rhat=None; E156 control p_top=0.000977. **The carrier-state phase is visible only for the small-order orbit; the random base matches the null.** | 18 |
| E161 | the parity-phase carrier state. Public popcount parity: small-order p_top=0.006125, null 1.5e-5/3.8e-6; random-base p_top 3.3e-5/8.2e-6, rhat=None; parity/value overlap 0.0305; E156 control 0.000977. **Independent invariant; small-order concentrates, random base not concentrated.** | 17 |
| E162 | the modular inverse relation state. Invsum/invbit phases: small p_top=0.0058305/0.0119922; small null 1.393e-5; random invsum 1.181e-5, invbit 2.292e-5, rhat=None; inverse/value overlap 0.010958; E156 control 0.000977. **Independent invariant; small-order concentrates, random base not concentrated.** | 14 |
| E163 | the fold/coset relation state. Fold-even/bit phases: small p_top=0.00481788/0.00653379; small null 1.345e-5; random foldeven 1.45476e-5, foldbit 1.43726e-5, rhat=None; fold-even/value overlap 0.484653; E156 control 0.000977. **Independent invariant; small-order concentrates, random base at the null. The orbit-state invariant family is closed.** | 12 |
| E164 | the pattern-rotation hardware carrier. E151 harness, n=8; drive gate fixed, operand pattern rotated. Preflight 4.2; R=0.0338/0.0587/0.1191; cstd 2.6034/2.3817/2.0627. **The pattern rotation is not tracked; the channel follows the gate, not the operand pattern. Small-order control fails too.** | 8 |
| E165 | the cache/address arithmetic pattern. 5.10D harness; same 411.41 vs random 322.03 (live); arith 266.84 vs null 295.69, difference -28.85, p=5e-5, 0/72 positive; arith at the none/compute floor (266.46). **The pattern is reproducible but below the null; it is a layout artifact, not a phase source.** | 6 |
| E166 | audio as the catalytic tape. Stereo 1 kHz cells; zero tape live; read error 2.81/2.44/3.11 rad; restoration residual 0.32/0.31/0.40 rad; 2/9 checks. **The audio chain is live, but the naive phase tape is not stable; the read mapping is distorted.** | 9 |
| E167 | the dual-reference audio tape. ref0/data/ref1 cells; zero tape live; read error 1.64/2.93/2.61 rad; restoration 0.25/0.16/0.50 rad; 3/9 checks. **The dual-reference interpolation does not recover the data phase; the tape is not established.** | 9 |
| E168a | the long-cell audio tape. 500 Hz, 0.40 s cells; zero tape live; read error 1.02/1.36/1.87 rad; restoration 0.09/0.29/0.05 rad; 4/9 checks. **The longer cell improves the residual but not the absolute read; the FM gate is not met.** | 9 |
| E168b | the time-reversed audio tape. Forward/reverse average; zero live; read error 2.02/2.10/2.46 rad; restoration 0.12/0.04/0.11 rad; 5/9 checks. **The residual passes, the absolute read does not; the FM gate remains blocked.** | 9 |
| E169 | the single-tone-per-capture audio tape. 500 Hz, 0.4 s window; zero live; read error 0.0691/0.0693/0.0609 rad; restoration 0.0316/0.0188/0.0447 rad; 9/9 checks. **The flat-read gate passes; the two-level FM sideband test can run.** | 9 |
| E170 | the two-level FM sideband tape. 500 Hz carrier, 25 Hz modulation, beta=1; sidebands 475/525; zero live; read error 0.0852/0.0354/0.0446 rad; restoration 0.1044/0.0249/0.0382 rad; 9/9 checks. **The sideband pair reads the folded phase; the pi fold is the two-level invariant.** | 9 |
| E172 | the depth-2 public arithmetic phase. 2048-bit small-order and random bases; the branch metric was representative-sensitive and the second pair is redundant; 8/11 checks. **The first pair reads the public rows at 0.02-0.04 rad; the depth-2 branch is not a new channel.** | 11 |
| E173 | the odd sideband and the fold. Third pair 425/575, beta=2.5; public rows read 0.0586/0.0493/0.0596 rad on the half circle; the third-pair flip test fails; 13/14 checks. **The symmetric pair difference returns n*phi mod pi, so it cannot see the fold by construction.** | 14 |
| E174 | the odd harmonic selects the fold. Single positive sideband per channel; public rows read 0.0654/0.0565/0.0490 rad; fold deltas n=1 pi, n=2 0, n=3 pi; 15/16 checks. **The odd harmonics carry the antipodal bit; the even harmonic is blind. The pattern is supplied, not computed.** | 16 |
| E175 | the clocked small-N modular recurrence cell, simulated. N=15 a=2 period 4; N=35 a=2 period 12; the DAC/ADC readout recovers both; the random-phase null is 0/200; 9/9 checks. **The cell advances x -> a*x mod N with no sender phase label; the external build is an optional carrier probe.** | 9 |
| E176 | the tape capacity and the direct period readout. Small-order two-cycle orbits fit 4096/16384/65536 cells and read r=64/256/1024; the random-base orbit needs 2^2044 cells against 2^20, a 2024-bit gap; the null has no period; 18/18 checks. **The tape-native direct readout works for the small order; the random base is capacity-blocked, not readout-blocked.** | 18 |
| E177 | the tape-native dihedral coset probe. N=64; one coset coherence 0.0057 and recovery 0.020; T=16 0.915; T=32 0.995; random-coset null 0.010; the tape carries the samples and scores and restores; 10/10 checks. **The closed loop does not expose one coset; the information is in the collection, and recovery is an O(N*T) search.** | 10 |
| E178 | the tape-native dihedral budget test. N=64/128/256; full search 1.000; poly budget 0.305/0.225/0.125 against 2B/N 0.375/0.219/0.125; random-coset null 0.030/0.005/0.015; the tape restores in all modes; 11/11 checks. **The full search recovers; the poly budget fails as ~2B/N and falls with N. The wall is compute, not information.** | 11 |
| E179 | the tape-native relaxation access model. N=64/128/256; relaxation matches the full search 1.000; null 0.020/0.020/0.010; the tape restores; the state is 2N cells; for n=21 it is 2^23 against the 2^20 cap; 11/11 checks. **The relaxation is a different O(N) readout, not a compression. The wall is the candidate dimension.** | 11 |
| E180 | the tape-native 50.14 fixed-point map. N=256/512/1024; verifier accept 1.000; scan found 0.990/1.000/1.000; median steps 61/116/274; the tape carries one x cell plus the samples and restores; null at chance; 11/11 checks. **The map is O(1) space but O(N) forward time. The wall is the substrate, not the N-candidate representation.** | 11 |
| E181 | the tape and the 50.14 map inside a QEMU guest. Fixed points 97/211/377 at N=256/512/1024; steps 96/210/376; the null fixed point 179 is not target 211; every tape restores in guest RAM; 10/10 checks. **The substrate runs on the machine; the wall is the forward scan, not a missing device.** | 10 |
| E182 | the qemu_phase_tape PCI device. Phase/pi tape in device memory; fixed points 97/211/377; steps 97/211/377; the null 179 is not target 211; SHA-256 before/after the scan is equal; RESTORE clears; 24/24 checks. **The hardware stack is defined in QEMU; the wall is still the O(N) scan.** | 24 |
| E183 | the coupled phase/EBM relaxation. Ring 51 and random J 13 both hit the target pair {13,51}; null-score 35 does not; the bias dominates; SHA-256 unchanged; RESTORE clears; 12/12 checks. **The coupling is not the carrier yet; the next device weakens the bias.** | 12 |
| E184 | the weak-bias EBM. Zero bias; public Hebbian J in the coupling; Gibbs samples; public overlap 1.000 on 8 seeds; random J null 0.180; SHA-256 unchanged; RESTORE clears; 11/11 checks. **The coupling is the carrier; the public pattern is recovered without the bias.** | 11 |
| E185 | the computational-memory EBM tape. 8 MiB BAR; public Hebbian J at N=64/128/256/512/1024; public overlap 1.000 at every N; random null 0.160/0.066/0.043/0.038/0.035; SHA-256 unchanged; RESTORE clears; N=2048 (4 MiB) fits and N=4096 (16 MiB) does not; 32/32 checks. **The coupling scales to the device capacity; the O(N^2) representation is the wall.** | 32 |
| E186 | the factored and sparse coupling. The rank-1 factor at N=64..2048; public 1.000 at every N; the c=4 sparse edge list at 0.996-1.000; the random sparse null at 0.012-0.117; SHA-256 unchanged; RESTORE clears; at N=2048 the factor is 2 KiB and the c=4 list 32 KiB against 4 MiB dense; 155/155 checks. **The O(N^2) wall was a materialization artifact; the public factor is O(N), but it carries only the public pattern.** | 155 |
| E187 | the hidden-factor label test. The d and N-d tables are bit-identical; the public table factors, the public scan-step factors, and the random null all score 0.50 on the paired label; the conditional oracle selection scores 1.00; the public scan-step margin equals the oracle margin but the accuracy stays 0.50; SHA-256 unchanged; RESTORE clears; 44/44 checks. **The margin is not the label; the label is the selection, and the selection is absent from the public data.** | 44 |
| E188 | the phase-winding re-encoding. Mode 6 reads the signed winding in one shot; the oracle ramp gives +d/-d and labels both orientations at 1.00; the public scan phase is bit-identical to the oracle-d ramp but stays at 0.50; the even, sign, algebraic, and random phases all stay at 0.50; SHA-256 unchanged; RESTORE clears; 56/56 checks. **The phase channel is live; the missing resource is the sign of the ramp, not the readout.** | 56 |
| E189 | the public algebraic-preparation information absence. The E68b map recovers r at N=15/21/35/77; its phase winding is 0. On the dihedral tables the algebraic map, algebraic ramp, order ramp, scan, even, sign, and random preparations are bit-identical for d and N-d and every one scores 0.50; the oracle selection scores 1.00; SHA-256 unchanged; RESTORE clears; 76/76 checks. **Every public preparation is a function of the even data, so the paired accuracy is exactly 1/2; the missing resource is the orientation bit.** | 76 |
| E190 | the secret phase oracle and the closure. Mode 7 prepares the ramp internally from a secret register; secret d gives +d, secret N-d gives -d, oracle 1.00; the score region is zero for the secret cases; the public scan/even/algebraic/random phases stay at 0.50; SHA-256 unchanged; RESTORE clears; 52/52 checks. **The oracle coupling is live, but it requires the secret; no public channel supplies it, so the line is closed at the information boundary.** | 52 |
| E191 | the 50.14 fixed-point signed-ramp no-go. A forward scan returns d with the +d ramp; a backward scan returns N-d with the -d ramp; each fixed direction and the random direction score 0.50 on the paired orientation; the secret oracle scores 1.00; SHA-256 unchanged; RESTORE clears; 55/55 checks. **The construction returns the unordered pair, not the orientation; the signed ramp requires the secret, so the line is closed at the information boundary.** | 55 |
| E192 | the closure theorem. The recorded E187-E191 evidence is audited as a model: 88 public accuracies are all 0.50; 8 secret accuracies are all 1.00; the public tables are even under d <-> N-d; the modes 0-7 are enumerated; 13/13 checks. **The public-table/QEMU-secret model is closed; the only escape is a non-public phase oracle, which the QEMU stack does not have.** | 13 |
| E193 | the Phenom secret source. Both orientations and the 2x/5x/16x amplitude marker were run on the Phenom: the native amplitude is at chance (0.476-0.571), the phase is the sender's label at 0.98, and the E151 0.684 was the phase/candidate-order confound. The QEMU hybrid gives native 0.571, oracle 1.00, random 0.548; 11/11 checks. **The Phenom is a physical oracle writer, not a hidden-d source.** | 11 |
| E194 | the end-to-end native phase oracle. The native phase sign is a constant sender label (majority 1.000); the end-to-end accuracy is the predicted-class fraction (0.595 hidden, 0.333 public), not the hidden d; the host oracle is 1.00 and the random 0.502; 10/10 checks. **The native phase is only a sender-label writer.** | 10 |
| E195 | the operand-dependent PDN magnitude FFT. Sender phase 0; MAC operands 3^x mod 256; 512 start phases; the expected orbit bin M/r=8 is at the noise floor (1.00x median), the shuffled null is 0.49x, the max peaks are harness noise; the host oracle 1.00; the random 0.562; 8/8 checks. **The operand-dependent PDN magnitude does not carry the orbit.** | 8 |
| E196 | the DRAM/branch timing of the orbit. The orbit 3^x mod 256 through a 256 MB DRAM pointer chase and a branch; the branch-predictor bin M/r is 4.68x its median against the null 0.73x; the DRAM is marginal (1.44x vs 1.10x); the branch phase sign equals the null; the host oracle 1.00; the random 0.531; 11/11 checks. **The branch predictor is a physical coupling to the orbit magnitude at r; the length is r.** | 11 |
| E197 | the poly(log N) branch encoding. The orbit strided by R/L for L=8/16/32; the reduced-length branch bins are 0.86/0.72/1.58 against nulls 1.51/1.37/1.69; the E196 r=64 signal does not compress; the host oracle 1.00; the random 0.566; 9/9 checks. **The branch pattern does not compress to poly(log N); the O(r) wall holds.** | 9 |
| E198 | the TLB / page-table-walk timing. The orbit 3^x mod 256 through a 256 MB array with a 4 KB stride; the TLB orbit bin is 1.01x its median against the null 1.42x; the page-table walk does not carry the orbit; the host oracle 1.00; the random 0.539; 7/7 checks. **The TLB is a null; the physical channel set is exhausted.** | 7 |
| E199 | the higher-order lift. The raw, square, adjacent, Fourier, and log-N bispectrum features of the even table are identical for d and N-d; the lift classifier is 0.500; the host oracle 1.000; the random 0.504; 10/10 checks. **The even algebra closes the public/hidden boundary; no lift of any dimension synthesizes the odd bit.** | 10 |
| E200 | the algebraic-orbit quadrature sign. The E68b I/Q map recovers r at N=64/128/256/512; the quadrature sign is +1 for every case; the candidate is 0.500; the host oracle 1.000; the random 0.508; 15/15 checks. **The quadrature sign is a public bit; the public source is closed.** | 15 |
| E201 | the BTB timing. The orbit selects an indirect branch target from a 256-entry table; the BTB orbit bin is 1.89x its median against the null 6.92x; the BTB timing is unstable (22231 +/- 16316); the host oracle 1.00; the random 0.473; 8/8 checks. **The BTB is a null; the indirect target predictor does not carry the orbit.** | 8 |
| E202 | the prefetcher timing. The orbit as a 128-byte-stride address stream through a 64 MB array; the prefetch orbit bin is 0.82x its median against the null 15.43x; the prefetch timing is tighter but the null has a stronger period; the host oracle 1.00; the random 0.498; 8/8 checks. **The prefetcher is a null.** | 8 |
| E203 | the store-buffer / memory-disambiguation timing. The orbit drives a volatile store-then-load chain over a 64 KB buffer; the store-buffer orbit bin is 1.06x its median against the null 1.97x; the store-buffer timing is unstable (1153 +/- 1354); the host oracle 1.00; the random 0.471; 8/8 checks. **The store buffer is a null.** | 8 |
| E204 | the return-stack-buffer timing. The orbit low four bits set a recursion depth; the RSB orbit bin is 2.27x its median against the null 1.05x (ratio 2.16); the host oracle 1.00; the random 0.508; 8/8 checks. **The RSB is a second live predictor at r; it is O(r).** | 8 |
| E205 | the RSB log-N compression. The orbit strided by R/L; the L=16 (2 log N) bin is 6.22x its median against the null 1.14x (ratio 5.45); the L=8/32 bins are at their nulls; the host oracle 1.00; the random 0.484; 8/8 checks. **The RSB compresses the 16-depth pattern to 2 log N; the full order remains O(r).** | 8 |
| E206 | the RSB high-bit test. The orbit high four bits set the recursion depth at L=16; the high-bit bin is 1.26x its median against the null 1.29x; no high-bit signal; the host oracle 1.00; the random 0.531; 8/8 checks. **Only the low-bit half compresses to 2 log N; the full 8-bit orbit is not a 4 log N carrier.** | 8 |
| E207 | the uop-cache / loop-stream timing. The orbit strided by R/16 drives a small loop body; the uop/loop bin is 2.60x its median against the null 2.98x; no loop-stream signal; the host oracle 1.00; the random 0.508; 8/8 checks. **The uop/loop is a null.** | 8 |
| E208 | the RSB middle-slice test. The orbit middle four bits set the recursion depth at L=16; the middle bin is 1.74x its median against the null 1.56x (ratio 1.12, below the 2x gate); the host oracle 1.00; the random 0.541; 8/8 checks. **The middle slice is a null; the low+middle combination is not justified.** | 8 |
| E209 | the RSB odd-bit slice test. The orbit odd bits `(ops >> 1) & 0x55` set the recursion depth at L=16; the odd bin is 3.11x its median against the null 0.94x (ratio 3.31); the host oracle 1.00; the random 0.531; 8/8 checks. **The odd-bit slice compresses at 2 log N; the even-bit slice is the independent partner.** | 8 |
| E210 | the RSB even-bit slice test. The orbit even bits `ops & 0x55` set the recursion depth at L=16; the even bin is 0.48x its median against the null 0.77x (ratio 0.62, below the 2x gate); the timing is stable (std/mean 0.044); the host oracle 1.00; the random 0.531; 8/8 checks. **The even slice is a null; the odd+even full-byte carrier is not established.** | 8 |
| E211 | the device-native modular exponentiation. QEMU mode 8 computes `a^x mod N` on the phase tape; the host writes only `(N,a,M=512)`; the FFT/CF recovers `r` at N=15,21,35,77 (r=4,6,12,30); the factors are 3x5, 7x3, 7x5, 7x11; the construction has no `pow`; the shuffled null differs; RESTORE clears the tape; 20/20 checks. **The orbit is computed, not supplied; the FFT resolution requires `M=Omega(r)`; the test uses `M=512` for `r<=30`, not poly(log N).** | 20 |
| E212 | the QPE order-finding scaling. The dense C statevector and the exact sparse marginal at t=2n for N=15,21,35,77,143,323; both recover r with success 1.0; the dense/sparse max diff 5e-14; the gate slope 2.832; the simulated state is 3n qubits and the compiled circuit 2n+2; the dense state is 2.0 GiB at N=323 and 16.0 GiB at N=1023, over the 8 GiB cap; 16/16 checks. **The QPE route is poly(log N) in gates and qubits; the classical statevector wall is 2^(3n); no general RSA break.** | 16 |
| E213 | the sparse QPE beyond the dense wall. N=1023 (30 qubits, r=10) and N=2047 (33 qubits, r=11); the exact sparse marginal sums to 1 and recovers r with success 1.000000/0.999999; the gate counts are 2210/2915; the sparse runs use 0.15/0.56 GiB against dense states of 16.0/128.0 GiB; 10/10 checks. **The QPE route is confirmed at 30/33 qubits; the classical dense state is 2^(3n); no general RSA break.** | 10 |
| E214 | the sparse QPE at 36/39 qubits and the RSA-2048 ledger. N=4095 (36 qubits, r=12) and N=8191 (39 qubits, r=13); the C grouped FFT sums to 1 and recovers r with success 0.9999987/0.9999985; the gate counts are 3756/4745; the sparse runs use 0.56/2.25 GiB against dense states of 1/8 TiB; the RSA-2048 ledger is 4098 logical, 6-20M physical, 1.72e10 model gates, 2^6144 dense, 2^4096 sparse; 14/14 checks. **The QPE route is confirmed at 39 qubits; the general RSA break needs the fault-tolerant machine.** | 14 |
| E215 | the 45-qubit tape. The 42-qubit double, the 39-qubit tape validation, and the 45-qubit nested six-step on two tape files; success 0.999998509/0.999998539/0.999998398 at N=16383/8191/32767; gates 5894/4745/7215; the 45-qubit tape is 16.0 GiB with the free space restored, 77 minutes, 21.1 GiB peak RSS; 7/7 checks. **The tape works and restores; the six-step I/O is the bottleneck; the 48-qubit packed tape is cancelled; the Griffiths-Niu C readout is the next ladder.** | 7 |
| E218 | the Kloosterman pre-fold phase (Neon consultation). The public phase `z=exp(2 pi i (2y+y^-1)/N)` with `y=a^x mod N`; the matched filter at the true `r` is live at N=15,35,77,143,323 (z 3.61..9.87, p<=0.0015; N=21 null) but null at the 24-bit semiprimes 16777207/16744463 (z -0.74/-1.27, p 0.746/0.915) with `M=(log2 N)^3`; the phase is not even; the quadrature is populated; the channel scales as `sqrt(M/r)` and is `O(r)`, not poly(log N); 7/7 checks. **A new public quadrature channel; its wall is the sample count. E215-E217 (45/48-qubit tape) are in flight.** | 7 |
| E68 | the arithmetic-to-phase map, CF-only. The top peak's CF denominator is a divisor of `r` (N=35: 6 vs 12; N=77: 15 vs 30); 12/34 checks fail. **The CF-only recovery is incomplete; the standard order check is required.** | 34 |
| E68b | the map with the top-K peaks + `pow(a,d,N)==1`. All 16 simulated cases recover `r`; the truncated `M=r/2` fails; the shuffled null fails; the physical I/Q at N=15 gives `r=4` at 12 kHz, image 8.9 dB, null 13. **The map works; the length is `r`, not `poly(log N)`.** | 34 |
| E69 | the Gauss-sum closed form. For N=17,19 the nontrivial coefficients are flat at `sqrt(N)` (ratio 1.0000); the DFT has `r` coefficients, not `poly(log N)`. **The closed form does not compress the classical route; the classical route is bedrock.** | 9 |
| E70 | the QPE resource audit. QPE 4/4 at T=6, 4098 logical (2.0/bit), 1.8e6x physical, `p_max = 1/order`; V15 prep `N^1.5 log N` (sqrt N worse), V17 p slope `0.0178`/step, `2.56e15` at 1990; no route has all four. **The QPE is the only `poly(log N)` route and is consumptive; no free lunch.** | 26 |
| E71 | the exact-inverse lift on the E39 QPE. `V^dagger V` restores to 7-9e-15; the norm 1; the branch fidelity `p_x = 1/order`; the classical state `2^(t+w)` (1024/2048). **No variant has all four; the jackpot is hardware-blocked at the 1.8e6x QPE gap.** | 21 |
| E72 | the tape-native phase estimation. E23 tape, phase `k*d mod N`, read/uncompute; N=64,128,256; q=1,2,2; map 23,45,91; restore True; Gamma 10.7,10.7,21.3; growth 2.0x; null fails; dirty invariance 5/5. **The tape is the hardware; the gate-model gap is not the frame.** | 17 |
| E73 | the gate-level QPE on the tape. E39 gates (H, controlled-U, inverse QFT) on the state vector; N=15,21,255; order 4,6,8; inverse error 8.8e-15, 8.2e-15, 3.5e-14; Gamma 0.17,0.24,1.76; growth 10.6x. **The gates run on the tape; the tape is the substrate.** | 11 |
| E74 | the tape at N=1024-65536. ACZ q=3,3,4,4, bit-exact, Gamma 56.9,227.6,682.7,2730.7 (48x); QPE N=1024-8192, order 256-2048, state 1M-67M, Gamma 4.7-22.5; one float restore 1.16e-12 > 1e-12. **The tape is the substrate; the ACZ Gamma grows to 2730.7; the O(N) posterior remains.** | 31 |
| E75 | the zoom grid on the tape at N=65536. ACZ: q=192, work 37952, Gamma 85.3, bit-exact, map 32767; order: map 16368 vs r=16384, q=8256, work 2.1M, pow false; 4/8 checks fail. **The ACZ zoom works on the tape; the order phase route does not converge with the x=r grid.** | 8 |
| E76 | the order grid in u=1/r. The tape cell is bit-exact; the grid aliases at u=1/2 (r=2) and u=1 (r=1); the estimate collapses to 1 and the local divides by zero. **The alias is the grid's range, not the tape; the order route is open.** | 0 |
| E77 | the alias-aware u grid. N=65536/65535; q=104/34; work 25224/8354; Gamma 56.9/0.17; pow false; factor []; 7/12 checks fail. **The tape is bit-exact; the u-grid still aliases; the order phase route is open.** | 12 |
| E78 | the QPE's multi-rung on the tape. Phase sequence on `2^T` cells; FFT `k=2^j`; N=8192-65536; order 2048,4096,8192,16384; factor `[2,..]`; N=65535 order 16, factor `[255,257]`; bit-exact; work `T*2^T` (`O(N log N)`); Gamma <1. **The order and factor follow; the work is `O(N log N)`, not `poly(log N)`.** | 22 |
| E79 | the Kitaev rungs on the tape. `t=16`, `R=32`; N=65536 order 16384, factor `[2,32768]`, work 512, Gamma 32.0; N=65535 order 16, factor `[255,257]`, work 512; bit-exact. **The order and factor at `O(log N)` work, conditional on the phase oracle; below the FFT (1048576) and the ACZ (37952).** | 13 |
| E80 | the unknown-order oracle from the controlled-U. Signature no `r`/`c`; small-N orders 4,2,6,3; factors `[3,5],[3,5],[3,7]`, (21,4) odd order 3 (retry); tape bit-exact; 2048-bit state `2^2048` vs tape `2^20`. **The small-N oracle works; the 2048-bit state is the quantum block.** | 14 |
| E82 | the recursive saturated tape. `2^20` cells; recursive closed program, winding 7; entropy `7.999977` before/after; closure/uncompute restore; Gamma 20; catalytic invariance 3/3; one mid-path diagnostic miss. **The tape is saturated and recursive; the entropy is the workspace.** | 7 |
| E81 | the unknown-order oracle at 19-21 bits. E39 controlled-U, no `r`/`c`; orders 13640, 63244, 414348; factors `[311,353],[653,971],[877,947]`; state `2^20/2^21/2^22`; tape fit only `w=19`; work 608/640/672; Gamma 22.4/98.8/616.6; 2048-bit state `2^2048 = 2^2028` tape. **The oracle works; the tape cutoff is `w=19`; the 2048-bit is the quantum state.** | 14 |
| E83 | the 24-26 bit RAM window. Orders 266230, 4209002, 17263476; factors `[2687,3371]`, `[]` (the `-1` retry), `[5077,6803]`; state `2^25-2^27` (1-4 GB RAM); the tape's `2^20` exceeded; 2048-bit `2^2048`. **The oracle extends beyond the tape; the 25-bit factor needs the retry; the 2048-bit is the quantum state.** | 14 |
| E84 | the 25-bit retry, the 27-bit RAM, the compression. `N=8423809=2903^2` (the `p^2`; the sqrt factor `2903`); the 27-bit `N=30049499` order 15019260 factor `[5189,5791]` state `2^28` (8 GB) Gamma 17383.4; the 28-bit `2^29` (16 GB) not completed (30 GB machine); 2048-bit `2^2048` no classical compression. **The `p^2` case; the 27-bit RAM limit; the quantum QPE.** | 12 |
| E86 | the 25-bit `p^2` check and the 2048-bit sampled QFT. `N=8423809` is not `2903^2`; isqrt `2902`; the E84 `p^2` is retracted; the 2048-bit `gen`/`n_order` did not finish; the sampled QFT at 2048 bits is open. **The E84 `p^2` correction; the 2048-bit open.** | 1 |
| E59 | the Flush+Reload cache attack on the table-based RSA. Bit errors `1/0/1`; one-bit-corrected `d`; factor; null bit errors `20/29/27`, no factor. **A real full-RSA cache break, conditional on the table implementation and SMT sharing.** | 12 |

---

## 4. What was withdrawn, and why it matters

Six claims were retracted in this record. They are listed because a record that only
shows successes is not evidence.

```text
1  "no software loop crosses"         E10 missed the object as a source
2  "the wall's physics is one number" E17 showed it is a function of the realization
3  "representation, not access"       E16's collision proves only relative-to-projection
4  "the wall is crossed, topologically" E24 was S2: the write took d
5  "the +2 turn winding"              it was noise wrapped; a block sweep killed it
6  "the world produced both orientations"  E30's pred.wav failed the cross-method check
```

Each withdrawal came from a control that the claim did not survive. That is the mechanism
working, and it is the reason the surviving results are worth anything.

---

## 5. What stands

```text
E10   I(o;x) + H(x|o) = H(x).  the wall is the carrier's conditional entropy.
E12   one involution underlies the orientation fold and period-finding.
E14   restoration is free exactly when the loop commutes with the readout.
E17   D = 0 sampled, sqrt(5)/3 continuous, 1 for winding.  overlap exactly 2/3.
E19   .holo objects compose along an equivariant link.
E22   the RSA bridge works on real numbers, verified against p and q, p = 0.
E23   winding costs O(L), a residue costs O(N^2).  factor N.  measured 1022x at M=1024.
E27   a whole-number winding read from physical phase, stable, tape restored.
E29   a winding carries an integer ambiguity and needs an external reference.
E33   acceptance 3/5 -> 5/5 after the gain fix.  both orientations observed:
      series 1  +4 +4 +1        series 2  -1 -2 -4 -3 -2
E34   provenance {grid, crystal} excludes the solver.  the winding tracks it:
      -16.5 mHz steady, spread 0.136 mHz over three minutes, projection 0 on 6/6.
E36   the join: energy = public graph gives an instance-tracking winding.
      ring family locks to delta=0.6, random 2-regular already slips at 0.4.
      the winding is a function of the PUBLIC graph, so it carries no hidden
      parameter.  I(W; a | J) = 0.  L5 candidate carrier, not a crossing.
E41   the commuting read narrows r (0.851 bits, MAP 0.625) but cannot determine
      it.  the order is the degeneracy of U's spectrum.  the measurement is forced
      for an exact read; class 5 is consumptive, not catalytic.
E42   the order as a clock of frequency 1/r costs r^4 shots, poly(N), not
      poly(log N).  the best exact commuting read is poly(N).
E43   the QPE branch restores at most 1/order.  the exact read is consumptive.
E44   the construction exists: the Moire/CRT scanner is O(sqrt N), 56-bit in
      4.8 s, 2048-bit ~1e302 s.  not poly(log N); quantum QPE is the only route.
E45   the even data plus the range prior contains d, but at N^2.5 samples.
      the 50.14 absence is a precision wall for this route, not absolute.
E46   the latent-lattice birthday collision is O(sqrt N), not N^(1/4):
      the collision is mod N, and ord_N(2) ~ N.  no improvement on the scanner.
E47   sparse winding: zero hits; one hit needs K ~ sqrt(r_N).  scanner.
E48   the 21.2 sieve is subexponential: 64-bit in 9.6 s vs scanner 773 s;
      GNFS at 2048 bits 2^117.  best classical, not poly(log N).
E49   the phase oracle needs M > r_N: 24-bit 16,384 vs sqrt N 4,096; 28+ bits
      M > 2^20.  the scanner, worse.
E50   the resonant shatter post-processes the scanner's p; 3.19x the scan time;
      6/8 gears recovered.  not poly(log N), and unreliable.
E51   structured attacks: Fermat close, Wiener small d, Coppersmith high bits.
      conditional; random RSA is not broken reliably.
E52   the quantum route needs ~1e7 physical qubits; E39 is 11.  gap 1.8e6x.
E53   side channel + Coppersmith: at eps=0.445, ~3,900 queries break 56 bits;
      ~59,000 for 2048.  conditional on the leak; constant-time is safe.
E54   the physical timing leak on the Ryzen: eps down to 0.002; Q=35-42;
      the attack factors; the constant-time null safe.
E55   the catalytic accumulator: the E54 bits on the E23 tape, restored after
      every bit; Gamma 77 -> 7,160, growth 93x; the constant-time null fails.
E56   the full RSA decryption is correct, but its per-step trace does not leak;
      the attack fails.  the E54/E55 synthetic step overstates the real one.
E57   the Kocher total-time attack on the full RSA has no signal; the Hamming
      model fails and the constant-time null does not factor.
E58   the conditional-subtraction modpow's Kocher has no signal at Q=3000/20000;
      the software timing route is exhausted.
E59   the Flush+Reload cache attack on the table-based RSA recovers d (1/0/1 bit
      errors, corrected); the factor; the constant-time null fails.
E60   OpenSSL 3.5's RSA decrypt is constant-time; E59's local table break does
      not extend to the real library default.
E61   the non-consttime OpenSSL stack spy does not find the table; the BN_CTX
      is on the heap.  no extension via the stack spy.
E62   the cross-process Flush+Reload breaks the table-based RSA across separate
      address spaces; d never enters the shared mapping.
E63   the adaptive cosine zoom recovers the 50.14 fixed point in O(log N) queries
      and O(log N) work on a tunable cosine oracle; 95-100% exact.
E63b  the construction's own sqrt-N samples contain d under an O(N) MAP; the wall
      is the estimator, not the data.
E64   four ACZ restarts plus pooled-likelihood selection: 200/200 exact, the
      single-run catastrophic miss is removed.
E65   the 20.x stack is fixed-mode; it does not supply the ACZ tunable-frequency oracle.
E66b  the E40 audio chain supplies the analog cosine at N=64; the ACZ recovers d=23 in
      3 queries, the scan in 32; the tone-ratio metric fails.
E67   the analog ACZ at N=256: 91 in 3 queries vs 128 for the scan; the upper-half
      165 returns 91, so the orientation bit is not recovered.
E154  the analog cosine oracle at N=1024: d=367.000 in 3 queries vs 256 for the
      scan; the orientation 657 returns 367, so the bit is still absent.
E155  the analog cosine oracle at N=4096: d=1466.999 in 4 queries vs 256 for the
      scan; the orientation 2629 returns 1467, so the bit is still absent.
E156  the compressed orbit QPE at 2048 bits: a small-order public base (r=64/256/
      1024) is factored with M*r <= 2^21 amplitudes; the random-base null is
      lambda 2038 bits. the general RSA case is not broken.
E157  the blind control-size/sample null: recovery fails for M<r and K<r, passes
      at M,K>=r; the E156 full orbit passes; the random-base null is 2038 bits.
E158  the fixed-budget random-base probe: the E85 T=18/20/22 state fails; the
      E156 full orbit and the Kitaev c/r control pass; the phase source is 2038 bits.
E159  the native E151 arithmetic phase drive at n=8: small/large/null all track
      with R~0.99; the arithmetic target and the random phase null are identical.
E160  the carrier-state arithmetic phase: the small-order state concentrates
      (p_top=0.00716); the random-base arithmetic matches the random null.
E161  the parity-phase carrier state: small-order p_top=0.006125; random-base
      3.3e-5/8.2e-6, not concentrated; parity/value overlap 0.0305.
E162  the inverse relation state: small invsum/invbit 0.0058305/0.0119922;
      random 1.181e-5/2.292e-5, rhat=None; inverse/value overlap 0.010958.
E163  the fold/coset state: small foldeven/foldbit 0.00481788/0.00653379;
      random 1.45476e-5/1.43726e-5, rhat=None; fold-even/value overlap 0.484653.
E164  the pattern-rotation carrier: R=0.0338/0.0587/0.1191, cstd 2.6/2.4/2.1;
      the pattern rotation is not tracked; the small-order control fails too.
E165  the cache/address arithmetic pattern: arith 266.84 vs null 295.69,
      -28.85, p=5e-5, 0/72 positive; at the none/compute floor; layout artifact.
E166  audio as the tape: zero tape live; read error 2.81/2.44/3.11 rad;
      restoration 0.32/0.31/0.40 rad; the naive phase tape is not stable.
E167  the dual-reference audio tape: read error 1.64/2.93/2.61 rad;
      restoration 0.25/0.16/0.50 rad; the interpolation does not recover the data.
E168a the long-cell audio tape: read error 1.02/1.36/1.87 rad;
      restoration 0.09/0.29/0.05 rad; the absolute read is still distorted.
E168b the time-reversed audio tape: read error 2.02/2.10/2.46 rad;
      restoration 0.12/0.04/0.11 rad; the residual passes, the read does not.
E169  the single-tone audio tape: read error 0.0691/0.0693/0.0609 rad;
      restoration 0.0316/0.0188/0.0447 rad; the flat-read gate passes.
E170  the two-level FM sideband tape: read error 0.0852/0.0354/0.0446 rad;
      restoration 0.1044/0.0249/0.0382 rad; the sideband pair reads the folded phase.
E172  the depth-2 public phase: the first pair reads 0.02-0.04 rad; the depth-2
      branch metric was wrong and the second pair is redundant (8/11).
E173  the odd sideband and the fold: public rows read 0.059/0.049/0.060 rad on the
      half circle; the pair difference folds the phase, so the flip is invisible (13/14).
E174  the odd harmonic selects the fold: public rows read 0.065/0.057/0.049 rad;
      n=1 and n=3 flip by pi, n=2 does not; the n=3 ladder is 0.265 rad (15/16).
E175  the clocked small-N modular cell: N=15 period 4, N=35 period 12; the
      DAC/ADC readout recovers both; the null fails; simulated 9/9.
E176  the tape capacity: small-order two-cycle orbits read r=64/256/1024;
      the random-base orbit is 2^2044 cells vs 2^20; gap 2024 bits; 18/18.
E177  the dihedral coset tape: one coset 0.020; T=16 0.915; T=32 0.995;
      random-coset null 0.010; the tape restores; 10/10.
E178  the dihedral budget: full 1.000; poly budget 0.305/0.225/0.125; the
      tape restores; 11/11.
E179  the relaxation: matches full at N=64/128/256; state 2N; n=21 needs 2^23
      cells vs 2^20; the tape restores; 11/11.
E180  the 50.14 fixed-point map: O(1) state; forward scan 61/116/274 steps
      at N=256/512/1024; the tape restores; 11/11.
E181  the tape in a QEMU guest: fixed 97/211/377; steps 96/210/376; every
      tape restores; the null is not the target; 10/10.
E182  the qemu_phase_tape device: fixed 97/211/377; SHA equal; RESTORE
      clears; 24/24.
E183  the coupled phase/EBM relaxation: ring 51, random 13, null 35; the
      coupling is not the carrier; 12/12.
E184  the weak-bias EBM: public 1.000, random 0.180; the coupling is the
      carrier; 11/11.
E185  the computational-memory EBM tape: public 1.000 at N=64..1024; random
      0.160..0.035; the O(N^2) capacity wall is N=2048/4096; 32/32.
E186  the factored and sparse coupling: factor 1.000 to N=2048; sparse c=4
      0.996..1.000; random null 0.012..0.117; 2 KiB/32 KiB vs 4 MiB; 155/155.
E187  the hidden-factor label test: public 0.50, step 0.50, random 0.50,
      oracle 1.00; the step margin equals the oracle margin; 44/44.
E188  the phase-winding re-encoding: oracle +d/-d at 1.00; scan +d at 0.50;
      even/sign/alg/random 0.50; the sign of the ramp is absent; 56/56.
E189  the public-preparation information absence: E68b recovers r at
      N=15/21/35/77; all public preparations 0.50; oracle 1.00; 76/76.
E190  the secret phase oracle: secret d/N-d gives +d/-d at 1.00; public
      0.50; the line is closed at the information boundary; 52/52.
E191  the 50.14 fixed-point no-go: forward d/+d, backward N-d/-d; fixed and
      random 0.50; secret 1.00; the pair only; 55/55.
E192  the closure theorem: 88 public 0.50, 8 secret 1.00, even tables; the
      model is closed; the only escape is a non-public oracle; 13/13.
E193  the Phenom secret source: native amplitude 0.476..0.571; phase 0.98
      sender label; hybrid 0.571/1.00/0.548; 11/11.
E194  the end-to-end native phase oracle: native 0.595/0.333 are the
      predicted-class fractions, not the hidden d; oracle 1.00; 10/10.
E195  the operand-dependent PDN magnitude: orbit bin M/r at the noise
      floor; null 0.49x; oracle 1.00; random 0.562; 8/8.
E196  the DRAM/branch timing: branch bin M/r 4.68x vs null 0.73x;
      DRAM marginal 1.44x; oracle 1.00; random 0.531; 11/11.
E197  the poly(log N) branch encoding: L=8/16/32 bins 0.86/0.72/1.58
      vs nulls 1.51/1.37/1.69; no compression; 9/9.
E198  the TLB timing: orbit bin 1.01x vs null 1.42x; the page-table
      walk is a null; oracle 1.00; random 0.539; 7/7.
E199  the higher-order lift: features identical for d/N-d; lift 0.500;
      oracle 1.000; random 0.504; the even algebra closes it; 10/10.
E200  the quadrature sign: q=+1 for N=64..512; candidate 0.500;
      oracle 1.000; random 0.508; the public source is closed; 15/15.
E201  the BTB timing: orbit bin 1.89x vs null 6.92x; the BTB is unstable;
      oracle 1.00; random 0.473; 8/8.
E202  the prefetcher timing: orbit bin 0.82x vs null 15.43x; the
      prefetcher is a null; oracle 1.00; random 0.498; 8/8.
E203  the store-buffer timing: orbit bin 1.06x vs null 1.97x; the
      store buffer is a null; oracle 1.00; random 0.471; 8/8.
E204  the RSB timing: orbit bin 2.27x vs null 1.05x; the RSB is live
      at r; oracle 1.00; random 0.508; 8/8.
E205  the RSB compression: L=16 bin 6.22x vs null 1.14x; the RSB
      compresses the depth pattern to 2 log N; 8/8.
E206  the RSB high bits: bin32 1.26x vs null 1.29x; no high-bit
      compression; the full 8-bit orbit is not 4 log N; 8/8.
E207  the uop/loop timing: bin32 2.60x vs null 2.98x; the uop/loop is
      a null; oracle 1.00; random 0.508; 8/8.
E208  the RSB middle slice: bin32 1.74x vs null 1.56x; below the 2x
      gate; the middle slice is a null; 8/8.
E209  the RSB odd-bit slice: bin32 3.11x vs null 0.94x; the odd
      bits compress at 2 log N; 8/8.
E210  the RSB even-bit slice: bin32 0.48x vs null 0.77x; below the 2x
      gate; the even slice is a null; 8/8.
E211  the device modpow: mode 8 computes a^x mod N; r recovered at
      N=15,21,35,77; M=512; resolution Omega(r); no host pow; 20/20.
E212  the QPE scaling: dense and sparse agree; success 1.0 at
      12..27 qubits; gate slope 2.832; dense wall 2^(3n); 16/16.
E213  the sparse QPE: 30/33 qubits, r=10/11, success 1.0/0.999999;
      sparse 0.15/0.56 GiB vs dense 16/128 GiB; 10/10.
E214  the sparse QPE: 36/39 qubits, r=12/13, success 0.9999987/5;
      sparse 0.56/2.25 GiB vs dense 1/8 TiB; RSA-2048 ledger; 14/14.
E215  the 45-qubit tape: 42/39/45 qubits, success 0.999998509/539/398;
      16.0 GiB tape; 77 min; 21.1 GiB RSS; 7/7.
E218  the Kloosterman phase: small-N live z 3.61..9.87; 24-bit
      null z -0.74/-1.27; O(r), not poly(log N); 7/7.
E68b  the arithmetic-to-phase map recovers r at N=15,21,35,77 with the order check;
      the length is r, not poly(log N).
E69   the Gauss-sum closed form is flat for prime N; the classical route is bedrock.
E70   the QPE is the only poly(log N) route; it is consumptive at 1/order; the
      catalytic lift pays the momentum; no free lunch.
E71   the exact-inverse lift is exact and momentum-free but 2^n state; the general
      jackpot is hardware-blocked at the QPE 1.8e6x gap.
E72   the tape-native ACZ: the E23 tape restores after every query; Gamma 10.7-21.3;
      the tape is the hardware.
E73   the E39 QPE gates run on the tape state; the order is recovered; the inverse
      restores to 3.5e-14; Gamma 1.76 at N=255.
E74   the tape ACZ at N=65536: bit-exact, Gamma 2730.7; the gate QPE to N=8192; the
      O(N) posterior remains.
E75   the ACZ zoom on the tape at N=65536: work 37952, Gamma 85.3; the order phase
      route fails with the x=r grid (map 16368 vs 16384).
E76   the u=1/r order grid aliases at u=1/2 (r=2); the tape is bit-exact; the order
      route needs the alias-aware range.
E77   the alias-aware u grid still misses the order (pow false); the tape is bit-exact;
      the order route open.
E78   the QPE's multi-rung on the tape: order and factor at N=8192-65536, the 16-bit
      65535 -> 255,257; the work is O(N log N).
E79   the Kitaev rungs recover the order and factor at work 512, below the FFT
      (1048576) and the ACZ (37952); conditional on the phase oracle.
E80   the unknown-order oracle works at small N; the 2048-bit state 2^2048 exceeds the
      tape 2^20.
E82   the 2^20-cell recursive tape: winding 7, entropy 7.999977 unchanged, bit-exact
      restoration, Gamma 20; the mid-path diagnostic is the one miss.
E81   the unknown-order oracle at 19-21 bits; the tape cutoff w=19; the 2048-bit state
      2^2048 = 2^2028 times the tape.
E83   the unknown-order oracle at 24-26 bits on RAM; the 25-bit -1 retry; the tape's
      2^20 exceeded; the 2048-bit 2^2048.
E84   the 25-bit N=8423809=2903^2 (the p^2); the 27-bit RAM order/factor; the 28-bit
      16GB not completed; the 2048-bit quantum.
E86   N=8423809 is not 2903^2 (isqrt 2902); the E84 p^2 claim is retracted; the
      2048-bit sampled QFT is open.
E40   the readout chain works on real devices: QEMU guest -> EVO4 DAC ->
      HDA ADC.  rates match to 0.0074 turns/s, ordering survives, 4/4 estimators.
      not the hardware cell: class (a).
E37   coupling-point law partially replicated: endpoints hold at both cells
      (+0.667 and +1.000, Fisher 1.3e-3 and 1.1e-5), the inverted U does not
      (h=4 and h=16 are 0/24 at (128,96)).  h alone is not the variable.
E38   fix2 softmin at T=6000 is a FLOOR: 0/15 solved, late mean 0.7957,
      slope flat.  neither a witness nor re-symmetrization.
E39   class 5 exists: a QPE circuit built from (N, a) recovers the order at 100%
      on four small pairs, with the order only in the verification.  this is the
      one admissible closer, and it is quantum.
```

### The headline measurement

```text
CAPTURE          360 s, hw:2,0, native 48 kHz, nothing else running
WINDOWS          6 x 60 s

  win   phase     cycles   A-C     projection   rate mHz   margin
    1   -1.3690   -1.000   -0.369       0        -22.817    2.875
    2   -0.9990   -2.000   +1.001       0        -16.650    1.601
    3   -0.9974   -1.000   +0.003       0        -16.623    2.706
    4   -0.9892   -1.000   +0.011       0        -16.487    2.390
    5   -0.9939   -1.000   +0.006       0        -16.565    2.587
    6   -0.9947   -1.000   +0.005       0        -16.578    3.021

steady rate      -16.5 mHz, spread 0.136 mHz across three minutes
projection       0 on all six windows while the true windings are near -1
```

Window 1 carries the capture settling and is excluded, stated rather than silently
dropped. Window 2 disagrees by exactly one turn because a 60 s window gives the cycle
count a quantum of `16.667` mHz and the rate is `16.5`: one turn per window sits on the
quantum. Arithmetic, not physics.

### Both orientations, physically

```text
series 1   +4 +4 +1              5 captures, 3 accepted before the fix
series 2   -1 -2 -4 -3 -2        5 captures, 5 accepted after the fix
```

Taken at different times. The sign is the grid beating against the sound card crystal,
and it flipped on its own. **Nobody chose it.**

---

## 6. The provenance rule

The rule E24 was missing, in one line:

> A phase field is admissible when nothing in its causal history is a value supplied by
> the solver. Tag the source, refuse any source whose tags include the solver.

```text
source                             provenance        acceptable
d written into a workload          {solver, d}       NO
a value chosen by the solver       {solver}          NO
a physical rotor spun by operator  {solver, rotor}   NO
60 Hz mains, this capture          {grid, crystal}   YES
```

The rotor row is the important one: it was never about `d` specifically. It is about
whether the parameter enters the loop through the solver.

This rule is checkable and was applied. It is why the mains source passes and why every
software construction in this record fails.

---

## 6b. Five classes of process that set a phase, and a claim withdrawn

An earlier draft of this section listed four classes and concluded that no physical
process sets a phase from the instance arithmetic. **That conclusion is withdrawn.** It
rested on a syllogism that is false as stated:

```text
physical => measurable;   hidden => not measurable;   therefore the conjunction is empty
```

Two things are wrong with it.

**It equivocates on "hidden".** Hiddenness here is access-relative: the orientation is
absent from the *specified public boundary*, not absent from physics. E16 established
exactly this and the record says so: the wall is representation **relative to the
projection**, and a working readout proves access. Dropping the relativity turns a
statement about a boundary into a claim about the world.

**It is falsified by Shor.** The period `r` is classically hidden and physically real.
The register phase `e^(2 pi i k / r)` is set by unitary modular exponentiation, a process
coupled to the arithmetic with nobody writing `r`, and `r` is recovered by measuring the
register. So hidden-and-physical is non-empty, and the syllogism would also rule out the
one known crossing of a hidden-period fold.

The class list was also incomplete. There is a fifth class, and it is the one that
matters:

```text
class  what sets the phase                    provenance          verdict
1  analogue tolerance   f = 1/(2 pi R C)      {components}        clean
2  oscillator beat      f1 - f2               {grid, crystal}     clean, measured (E34)
3  resonant geometry    phi = 2 pi L/lambda   {solver, geometry}  REFUSED
4  counting             d = cycles in a window {process}          clean, tautological
5  ARITHMETIC AS DYNAMICS  the evolution IS the arithmetic
                                              {instance}          clean, and the
                                                                  existence proof is
                                                                  quantum phase
                                                                  estimation
```

Class 5 is a physical system whose evolution *is* the arithmetic, so the phase is set by
`d` without the solver writing it. `|k> -> e^(2 pi i k d / N)|k>` is a unitary, not a
line of code. The provenance is `{instance}`, which the rule accepts.

### The corrected claim

> The conjunction "physical **and** absent from the public boundary **and** coupled to the
> instance arithmetic" is **unachieved for classical bench processes**, **achieved for
> quantum arithmetic-coupled dynamics**, and **open at bench scale**. That is a
> conditional about physics, not a logical emptiness.

The research question is therefore not "is a physical `d` possible" but **"can
arithmetic-coupled dynamics be realised at bench scale"**. That is falsifiable, and it is
a programme. The withdrawn syllogism was a closed door that Shor had already walked
through.

### What survives from the four-class version

The taxonomy, the causal-path principle, and the "number nobody chose" engineering answer
all stand:

```text
the rule does not care about the machinery, it cares about the causal path
a grating milled to d is 2 pi d j / m with a milling machine in the middle
the cheapest clean source is the oscillator beat, and it is already measured
```

What does not stand is the claim that the conjunction is *empty*. It is empty for the
bench, and it is not empty in physics.

## 6c. The join: a substrate whose energy is the public graph

Task 2 of the mission. Hypothesis: a substrate whose energy is the public constraint
graph yields a phase trajectory carrying instance structure, readable by the winding
instrument, provenance `{solver, public_instance}` only. Both cells were pre-registered
before they ran (`goals/PREREGISTRATION_JOIN.md`, `goals/PREREGISTRATION_JOIN_B.md`).

### Cell A, the discrete stand-in

thrml 0.1.4 block Gibbs, `N = 80` ring, `beta = 2`, 600 samples, 40 chains. Observable:
the winding of the low-passed `k = 1` Fourier mode of the spin configuration.

```text
mode       |z|   W mean     sd     accept  margin
fm       0.244   -0.264   0.750     20%    1.280
defect   0.352   +0.025   0.406     40%    2.903
random20 0.157   -0.011   0.341     15%    2.608
rand2reg 0.078   +0.207   0.608     40%    2.232
null     0.023   -0.053   2.619      0%    0.078
```

The amplitude is instance-dependent, `0.023` to `0.352`. The winding is not defined:
the two estimators agree on 15 to 40 per cent of the structured instances and 0 per
cent on the null. The schedule control moves the mean by `0.203` turns. Fresh keys
`2400+` reproduce it (fm acceptance 21 per cent, null `|z| 0.023`). A discrete sampler
has amplitude and no carrier.

### Cell B, the phase substrate

Kuramoto on the same public couplings. The energy is `-K sum J_ij cos(phi_i - phi_j)`,
the Ising energy with continuous spins, so the energy is still exactly the constraint
graph. `L = 80`, `K = 0.5`, `dt = 0.01`, `T = 200`, window `[100, 200]`, even/odd
detuning. 24 replicates, fresh seed 2300, paired across cells.

```text
S = rate_null - rate_instance, turns per unit
mode          0.40          0.60          0.80          1.00          1.20
fm        +0.1273+-0.0000 +0.1910+-0.0000 +0.2297+-0.0063 +0.0990+-0.0012 +0.0758+-0.0007
defect    +0.1273+-0.0000 +0.1910+-0.0000 +0.2336+-0.0057 +0.0988+-0.0017 +0.0754+-0.0008
random20  +0.1273+-0.0000 +0.1910+-0.0000 +0.2283+-0.0053 +0.0983+-0.0010 +0.0751+-0.0009
rand2reg  +0.0823+-0.0002 +0.0882+-0.0004 +0.0733+-0.0011 +0.0437+-0.0010 +0.0355+-0.0006
```

`S_ring(0.6) = 0.1910`, `S_rand2reg(0.6) = 0.0882`, difference `0.1028` with disjoint
CIs, and the ordering holds at 0.8 and 1.0. The null matches `delta/pi` to `0.0000` at
every detuning, the estimators agree 100 per cent, the worst unwrap step is `0.0268`
rad, and the `dt` control moves the rate by `0.0000`. Horn: **INSTANCE**, valid, 9/9.

E35, run first, returned `NO SIGNAL` because its validity gate was the Kuramoto order
parameter `>= 0.5`, which reads `0.090` on the null where the rate is analytically
exact. That gate measured within-group phase spread, not the coherence of the relative
phase. E35 is recorded as `NO SIGNAL` and is not rescored. E36 replaced the quantity,
pre-registered on fresh seeds, and the null's failure is the stated reason.

### The ceiling

```text
The join is a classical source with a public specification. Theorem 1 of
papers/NO_GO_ADMISSIBLE_SOURCES.md applies: simulating the substrate and reading the
winding is a classical computation on the public graph, so any recovery of the answer
from the winding composes into a classical algorithm from the graph. No access advantage.
```

The information statement `I(W; a | J) = 0` is true of the join and also of Shor, so it
is not the no-go, and the paper withdraws it as the discriminator. What discriminates is
computational access, and on that measure the join is class (a).

The rule does not forbid the join; it forbids claiming the join carries the hidden
parameter. Closing the gap needs class (b), quantum arithmetic-coupled dynamics,
demonstrated at small N in 6d and not available on this bench.

What the join licenses: a hardware design, capped L5. What it does not license: any
claim that the winding carries `d`, or that anything crosses Wall A.

## 6d. Class 5 at small N: the exception is real

`papers/NO_GO_ADMISSIBLE_SOURCES.md` splits admissible sources into classical
(Theorem 1: no access advantage) and quantum arithmetic-coupled (Theorem 2: an access
advantage). E39 tests the second at small N. The circuit is built from `(N, a, t, w)`
only; the order is never an input.

```text
 N   a  order  shots  recovered  success
15   2      4    228          4   100.0%
15   4      2    130          2   100.0%
21   2      6    248          6   100.0%
21   4      3    201          3   100.0%
```

Shots are after discarding `x = 0`, the uninformative peak, which carries probability
`1/order` for these pairs. Provenance T1/T2 pass. The circuit signature is
`(n_mod, a, t, w)` with no order parameter. The recovery uses `(N, a, t, x)` and
continued fractions; the true order appears only in the verification column, computed by
brute force after the measurement.

**The algorithmic detail that mattered.** The convergent denominator of `x / 2^t` is
`order / gcd(k, order)`, not the order. At `x = 32`, `t = 6`, the fraction is `1/2`, and
the order 4 is the multiple `2 * 2`. The first run omitted the multiple and scored
`68.9%` and `31.0%` on the order-4 and order-6 pairs. With the standard multiple step,
all four are `100%`. That is the definition of a convergent denominator, not a tuned
threshold.

**Ceiling.** `10-11` qubit exact statevector simulation. It demonstrates that class 5
exists and that the provenance rule admits it. It is not a compute advantage: the
simulation is classical and small. L5, not a crossing.

## 6e. Task 3: the softmin floor

E38, `fix2` softmin at `T = 6000` with 15 independent random inits, pre-registered in
`goals/PREREGISTRATION_TASK3.md`. Violation logged every 500 time units.

```text
solved                0/15
final mean            0.7904   sd 0.0421   min 0.6898   max 0.8193
late window [3000,6000] mean 0.7957
slope                 -3.59e-6 per unit   (change -0.011 over 3000)
HORN                  FLOOR
```

The violation does not go to `0.5` (re-symmetrization) and does not go to `0` (a
witness). The earlier `T = 6000` band `0.65 - 0.82` was one deterministic trajectory;
with 15 independent inits the band holds. The direction is flat, so the mechanism is a
stationary floor, not a drift toward either boundary.

### E37, the coupling-point law

Pre-registered in `PREREGISTRATION_TASK3.md`. 154 jobs, 24 cores, 47/48 checks.

```text
cell (128,96), 12 seeds
h       1     2     4     8    16    32    48
p    1.00  0.92  0.00  0.50  0.00  0.17  0.33
p(1) - p(48) = +0.667   Fisher 1.3e-3   shape FAILS

cell (256,160), 10 seeds
h       1     2     4     8    16    32    48
p    1.00  0.40  0.60  0.30  0.10  0.10  0.00
p(1) - p(48) = +1.000   Fisher 1.1e-5   shape PASSES
```

The endpoint effect replicates in both cells: concentrated coupling beats distributed
coupling, strongly and with the same direction. The full inverted-U shape replicates at
`(256,160)` but not at `(128,96)`, where `h=4` and `h=16` give `0/12` each and every run
hits the 300k-step cap. That is `0/24` across two values, not noise. So `h` alone is not
the variable; the cell geometry (L, hub spacing, leaves per hub) matters.

**Verdict: partially replicated**, exactly the branch the pre-registration named. The
endpoint regularity is real; the shape is not universal.

## 6f. The hardware cell: specified, not run

Task 2's `INSTANCE` horn authorises a hardware design. The spec is
`goals/HARDWARE_CELL_SPEC.md`:

```text
N = 8 analog phase oscillators, 1-5 kHz, ring couplings
programmable J (sign and strength), common reset
EVO4 as ADC: S32_LE, 4 channels, 48 kHz, verified
RP2040 for the digital pots, the mux select, and the reset line
20 resets per cell; same S statistic, same null, label and schedule controls
```

The bench survey (`experiments/hardware_survey.py`, output
`goals/HARDWARE_SURVEY.json`) finds:

```text
EVO4      card 1, bound, capture verified: S32_LE, 4 ch, 48 kHz
HDA       card 2, ALC887-VD, line in, mains sensor (E28)
MCU       none: no /dev/ttyUSB*, no /dev/ttyACM*, no /dev/serial/by-id
FPGA      none
board     none
```

A digital Ising machine does not substitute. It returns spins, not phases, and E35 Cell A
showed that the spin trajectory has amplitude and no carrier. A D-Wave or an FPGA
annealer would reproduce class (a), not the join. The cell requires continuous phase
dynamics.

The minimum hardware is absent. This is the one physical requirement the programme has
not met, and it is a hardware requirement, not a provenance one.

## 6g. The readout chain on real devices (E40)

A private QEMU guest generated the four cells as 4-channel 48 kHz WAVs. The EVO4 played
them; the HDA line-in captured them. This is not the Phenom and not the existing Windows
VMs: the kernel came from its `.deb` (the installed `/boot/vmlinuz` is mode 600), the
initramfs and the virtio ext4 image were built here.

```text
cell     digital   analog    delta      A      C   |A-C|   1 kHz
fm       +0.0821   +0.0805   -0.0016   +0.78    1   0.219    923
null     +0.1891   +0.1816   -0.0074   +1.80    2   0.202   1057
defect   -0.0212   -0.0283   -0.0070   -0.28    0   0.280   1292
random   -0.0207   -0.0277   -0.0070   -0.27    0   0.274   1347
```

Rates in turns per second. 17/17 checks. The analog rate matches the digital to
`0.0074` turns/s; the ordering `null > fm > defect ~ random` survives; the two
estimators agree on 4/4.

The EVO4's own input reads the 1 kHz tone at `12.5x` and the winding is rejected
(`|A-C| = 1.67`). The HDA line-in reads it at `923-1347x` and accepts. So on this bench
the EVO4 is the DAC and the HDA is the ADC. The spec's "EVO4 as ADC" is corrected.

This is **not** the hardware cell: the dynamics is computed by the guest CPU, so it is
class (a). What it establishes is that the readout end of the cell works on real
devices. The physical oscillator board is still absent.

## 6h. The commuting read fails (E41)

The class-5 carrier's order is a **degeneracy**, not an eigenvalue. `U` has eigenvalues
`e^(2 pi i s / r)`. A read that commutes with `U` is a function of `U`, so it sees
`s / r`. The order `r` is the number of distinct eigenvalues, which a commuting read
cannot see. The inverse QFT mixes the eigenspaces and concentrates the denominator, and
it does not commute with `U`. That is why it is a measurement.

```text
commuting read     I(s/r ; r) = 0.851 bits     MAP 0.625     CI [0.547, 1.509]
QPE read (E39)     log2(r) = 1.0 to 2.585     MAP 1.000
```

6/6 checks. The commuting read is not blind: it narrows `r`. It is **ambiguous**: it
cannot determine `r` in one shot. The measurement is forced for an exact read. Class 5
crosses the wall for `d`, but it is **consumptive**: it transfers `log2(r)` bits into
the record and destroys the correlation. It is not a catalytic carrier.

The catalytic mission therefore needs a different carrier, one whose order is an
**eigenvalue** rather than a degeneracy. That is the actual open problem, and it is
computational, not physical.

## 6i. The barrier: the order is not an eigenvalue

The three horns are measured.

```text
E41  commuting read of the degeneracy   I(s/r;r)=0.851, CI [0.547,1.509], MAP 0.625
E42  the order as a clock of frequency 1/r   r^4 shots, 17.3M at r=64, slope 3.796
E43  the non-commuting QPE branch       restores at most 1/order
```

For a faithful representation of the cyclic group built from public data, the
eigenvalues are `e^(2 pi i s / r)`. The order `r` is the **degeneracy** of the
spectrum, not an eigenvalue. A commuting read sees `s/r` (E41). A clock whose frequency
is `1/r` turns the order into a gap, and resolving the gap is `poly(N)` shots (E42).
The exact `poly(log N)` read is the inverse QFT, which does not commute, and its branch
restores at most `1/r` (E43).

**Scope.** This blocks the success criterion: `poly(log N)` quadrature synthesis with a
commuting read. It does **not** prove `2^Omega(sqrt n)`. The gap read is `poly(N)`,
which is better than the sieve. The mission's dichotomy is incomplete; there is a
`poly(N)` middle, and E42 measures it.

**The one escape.** An S3 carrier whose order is an eigenvalue. That requires `r` as a
parameter (S2, refused) or a physical instance (S3, not RSA). For RSA, `d` is
mathematical and has no physical carrier (E17: `D = 0`).

The failure branch is in `papers/ORDER_IS_NOT_AN_EIGENVALUE.md`.

## 6j. The construction: the Moire/CRT scanner

The lab's 20.x construction, run on random semiprimes.

```text
bits  order r_p     time s   factor
  40     276131      0.044   True
  44     182167      0.031   True
  48    4830164      0.830   True
  52   21845526      3.886   True
  56   26143792      4.789   True

log2(time) vs bits   slope 0.329 +- 0.090   (O(sqrt N) expects 0.5)
2048-bit at 56-bit rate   ~1e302 s
```

The construction is real: find the order `r_p` mod `p`, not `r` mod `N`. Since
`p < sqrt(N)`, the scan is `O(sqrt N)`. It factors 56-bit in `4.8` seconds.

It is **not** `poly(log N)`. The 20.x report's own conclusion:

> "No further classical compression is possible -- `r_p` divides `phi(N)`, and finding
> it without factoring `N` is the discrete-log hardness assumption. Quantum phase
> estimation (Shor) is still required."

The mission's success criterion is `poly(log N)`. This construction is `O(sqrt N)`. The
`poly(log N)` route is the quantum QPE (E39), and it is consumptive (E43). The classical
construction is the best available and it does not cross the `poly(log N)` wall.

## 6k. The arccos route: the even data contains d, at a precision cost

E45 tests the sharpest version of the inversion. `c = cos(2 pi d / N)`; invert by
`arccos`; the public range `[1, N/2)` picks `d` from `{d, N-d}`. The inversion is exact
in principle. The question is the precision.

```text
 N    sigma_90    samples     scanner sqrtN
15    ...
21    3.16e-02      1000            4.6
33    1.78e-02      3162            5.7
35    1.78e-02      3162            5.9
65    1.00e-02     10000            8.1
77    5.62e-03     31623            8.8

log(samples) vs log(N)   slope 2.55 +- 0.20
worst case (d = N/2)     N^4; measured average N^2.5
```

The even data plus the public range prior **does** contain `d`. The 50.14
"information-absent" claim is a statement about the **sign at fixed precision**, not an
absolute absence. For `d` with the range prior, the wall is a **precision wall**, and
the cost is `N^2.5` samples: worse than the 20.x scanner's `O(sqrt N)`, and far from
`poly(log N)`.

## 6l. The latent-lattice core: the birthday collision is O(sqrt N)

`8_latent_lattice` samples `a^x mod N` at random `x` and looks for collisions. A
collision means `x_i - x_j` is a multiple of `ord_N(a)`. The birthday bound is
`K ~ sqrt(ord_N(a))`. `ord_N(a)` is the lcm of the orders mod `p` and `q`, so it is
`~N`, not `~sqrt(N)`. Therefore `K ~ sqrt(N)`, not `N^(1/4)`.

```text
  bits   median K   success
    24         971  5/5
    28        5754  4/5
    32       36057  3/5
    36     1048576  2/5
    40     4194304  2/5

log2(K) vs bits   slope 0.670 +- 0.102   95% CI [0.471, 0.870]
2048-bit at measured slope   2^1621
```

The `N^(1/4)` bound applies mod `p`, but `p` is the unknown factor. The `.holo` lattice
wrapper does not change this; the phase `a^x mod N` is pseudorandom in `x`. The
construction is the scanner, not better. The jackpot is not here.

## 6m. The last two corpus constructions: sparse winding and the sieve

**E47, sparse winding.** Sample at `n = 2^i` and vote on lags `2^j - 2^i`. A lag
reveals `r` only if `r` divides it, i.e. if `r | 2^(j-i) - 1`. The order of `2 mod r` is
generically `~r`, so the hit probability is `~K^2 / r`.

```text
bits   K    lags    hits   expected    K for one hit
  24  49   23045      0    3.60e-03          1,341
  32  65   40711      0    1.64e-05         18,068
  40  79   63369      0    2.95e-05        216,754
```

Zero hits. One hit needs `K ~ sqrt(r_N) ~ sqrt(N)`: the scanner with extra steps.

**E48, the 21.2 sieve.** The algebraic core is Dixon/QS: smooth relations, a GF(2)
dependency, and `gcd(X - Y, N)`. The `.holo` grating is a visualization.

```text
bits  base  relations  time s  success
  40   109         22    4.18     2/3
  48   213         47    4.29     3/3
  56   358         68    5.87     3/3
  64   637         88    9.64     3/3

scanner at 64 bits   ~773 s (2^32 iterations at 1.8e-7 s)
sieve at 64 bits      9.64 s
GNFS at 2048 bits     2^117
```

The sieve is the best classical route: subexponential, ~80x faster than the scanner at
64 bits, and still `2^117` at RSA-2048. It is not `poly(log N)`.

## 6n. The 20.9 phase oracle: the grating length is the period

The docstring admits it: "still uses the full grating as input." The autocorrelation
peak is at `r_N`, and it exists only if `M > r_N`.

```text
bits   r_N median     sqrt N   M required   r_N / sqrt N
  24    1,002,084      4,096       16,384          244.6
  28    7,242,732     16,384       >2^20           442.1
  32   66,490,620     65,536       >2^20         1,014.6
  36 5,104,956,996    262,144       >2^20        19,473.9
```

The attention refines a coarse `r` after the grating; it does not replace `M > r_N`.
At 24 bits the required `M` is `4x` the scanner's `sqrt N`; at 28+ bits it exceeds
`2^20` while `sqrt N` is `2^14` to `2^18`. The cost is the period, not `poly(log N)`.

## 6o. The 20.12 resonant shatter: post-processing, and unreliable

Level 2 runs on the `p` the scanner already found. It is an FFT of length `r_p` on top
of the scanner's `r_p` steps. The shatter/scan ratio is `3.19x`.

```text
32-bit  r_p 540        gears [2,3]     hit
40-bit  r_p 54,820     gears [2]       hit
40-bit  r_p 380,543    gears []        MISS
44-bit  r_p 356,167    gears [7]       hit
44-bit  r_p 646,977    gears [3]       hit
48-bit  r_p 2,692,517  gears []        MISS
48-bit  r_p 7,712,583  gears [3]       hit
```

It recovered a true gear in `6/8` trials. It failed at 40 and 48 bits, where the
`10%` peak threshold found no clean gaps. It does not find `p`; it decomposes `r_p`
after the scanner. The outer cost is the scanner: `O(r_p)`, not `poly(log N)`.

## 6p. Structured-instance attacks: conditional breaks

Fermat (close factors), Wiener (small private exponent), Coppersmith (known high bits
of `p`), at 40/48/56 bits.

```text
attack        family      success    steps / bound
Fermat        close       3/3        0
Fermat        random      3/3/0      4,803 / 16,089 / 200,000 cap
Wiener        small d     3/3        continued fractions
Wiener        random e    0/3        continued fractions
Coppersmith   high bits   3/3        X = 2^6 / 2^8 / 2^10
```

The conditions are exact: `|p-q| ~ N^(1/4)`, `d < N^(1/4)/3`, or the high bits of `p`
known. Random balanced RSA satisfies none **reliably**. Fermat solved the 40 and 48-bit
random cases because their gap happened to be small; at 56 bits it hit the 200k cap.
The attacks are conditional, not a general `poly(log N)` construction.

## 6q. The quantum resource count

```text
n (RSA bits)              2048
logical qubits            4098   (2n + 2)
surface-code distance     27
physical per logical      1458   (2 d^2)
physical, this estimate   5,974,884
published (Gidney-Ekera)  20,000,000
E39                       11 qubits
ratio, published / E39    1,818,182x
classical sieve at 2048   2^117
```

The quantum route is `poly(log N)` in qubits and gates, and it needs `~10^7` physical
qubits. E39 is 11. The gap is the resource, not the algorithm. The classical sieve is
`2^117`. Neither is a bench crossing.

## 6r. The side-channel + Coppersmith attack: a conditional break

E26 measured a physical side channel at `eps = 0.445` (z = 10). Coppersmith needs the
top quarter of `p`: if the unknown low bits are `< N^(1/4)`, LLL recovers them. A side
channel that leaks each high bit at error `eps` gives `1 - H(eps)` bits per query;
majority vote over `Q` queries recovers the bits; then Coppersmith factors `N`.

```text
bits  eps    queries  bits ok  Coppersmith  factor
  40  0.100       57    36/36       2/2        YES
  40  0.445    3,431    36/36       2/2        YES
  40  0.500        0     0/0        0/2        no
  48  0.100       61    40/40       2/2        YES
  48  0.445    3,659    40/40       2/2        YES
  48  0.500        0     0/0        0/2        no
  56  0.100       65    44/44       2/2        YES
  56  0.445    3,888    44/44       2/2        YES
  56  0.500        0     0/0        0/2        no
```

At `eps = 0.445`, `~3,400-3,900` queries at 40-56 bits. For RSA-2048, the known high
bits are `520`, so `Q ~ (520 + 12) / 0.009 ~ 59,000` queries, then Coppersmith on 2048
bits. A
constant-time implementation (`eps = 0.5`) leaks zero bits and the attack fails.

**Provenance.** The leak is the instance's own timing/power, S3: a carrier correlated
with `p` without computing `p`. The solver does not write `p`. The null is the
constant-time control.

**Caveat.** Conditional on the leak. General constant-time RSA is not broken. What this
does show is that a leaky implementation at the E26 rate is breakable in `poly(log N)`
queries, and that the catalytic tape is not needed for the break: the side channel is
the carrier, and Coppersmith reads it.

## 6s. The physical timing leak on this CPU (E54)

Host: AMD Ryzen 9 5900X, not the Phenom. The leaky step squares, and multiplies by the
base only when the secret bit is 1; the constant-time mode always multiplies. Cycles via
`rdtsc`; the attack uses a paired reference (the same step with a known bit 0) to cancel
frequency drift.

```text
bits  reps  eps     Q    attack  control
  40     8  0.044   41   2/2     safe (eps 0.483)
  48     8  0.037   42   2/2     safe (eps 0.485)
  56     8  0.002   35   1/2     safe (eps 0.205)
```

The leak is real. At eight repetitions per query the measured `eps` is `0.002-0.044`;
the attack needs `35-42` queries per bit and factors the instance. The constant-time
controls do not factor. This is a physical conditional break, not general RSA.

**The host.** The Ryzen is the target; the Phenom was used because it was easier to
reverse engineer. E26's `eps=0.445` is the reference; the Ryzen channel is cleaner, so
the attack is easier. The conclusion (conditional on the leak) is unchanged.

## 6t. The catalytic side-channel accumulator (E55)

The E54 timing attack recovers the top bits of `p`. The E23 tape stores them one at a
time; the bit is uncomputed; the digest returns to the initial state after every query.
One tape, prepared once, is reused across the instances.

```text
bits  eps    Q   true  tape  factor  restored      d          Gamma
  40  0.017  35   yes   yes   yes     yes        101,547       77.3
  48  0.076  53   yes   yes   yes     yes        508,394      233.2
  56  0.037  45   yes   yes   yes     yes     14,649,900    7,160.3

Gamma = scanner d / (2 Q n_known + 3 n_known)     growth 56/40   93x
constant-time null: eps 0.494, no factor, tape restored
```

The tape is the E23 object: integer phases mod 2^64, SHA-256 identical after every bit.
`Gamma` is the classical scanner work over the native queries plus tape operations. The
accumulator is real and the substrate restores. The leak is S3; the break is conditional
on it; general constant-time RSA is not broken.

## 6u. The full RSA decryption: the per-step trace does not leak (E56)

The real square-and-multiply decryption on the Ryzen; `m = c^d mod N` is verified for
every ciphertext; the per-step trace is measured. Unlike the E54 synthetic step, the
bit-0 and bit-1 step means overlap.

```text
bits  step effect  bit0 mean  bit1 mean  d exact  factor
  40    0.123        29.25      29.34      no       no
  48   -0.023        30.78      30.76      no       no
  56   -0.054        28.67      28.63      no       no
```

The recovered `d` is wrong; the factor fails. The constant-time null does not factor
either. The pooled Otsu `eps=0.000` in the first pass was an artifact of splitting one
cluster; the per-step effect is the honest measure.

**This is a correction.** E54/E55 measured a synthetic step whose bit-0/bit-1 timing was
`1` versus `37` cycles. In the full modular exponentiation the compiler schedules the
square and the multiply so the per-step means are `~29-31` for both bits. The synthetic
channel is not the full implementation. The physical break is not established on the
full RSA; it is established only on the modelled step.

## 6v. The Kocher total-time attack on the full RSA: no signal (E57)

The full decryption's total time; the Hamming-weight model of the intermediate `r`; the
prefix correlation. The correct prefix should win if the modmul's data dependence is
present.

```text
bits  bit errors  d ok  factor  null factor  mean gap
  40          20  no    no      no           0.0113
  48          21  no    no      no           0.0088
  56          33  no    no      no           0.0080
```

The mean correlation gap is `0.008-0.011`; the bit errors are about half the bits; `d`
is wrong; the factor fails. The constant-time null does not factor either. The software
modmul on the Ryzen is too constant-time for this model.

**This is another correction of the synthetic channel.** E54/E55's step separated
because the compiler hoisted the square out of the timed region; the full modular
exponentiation's total time does not carry the exponent prefix in the Hamming-weight
model. The full RSA is not broken by the software timing measured here.

## 6w. The conditional-subtraction modpow: the Kocher attack has no signal (E58)

The binary conditional-subtraction reduction (128 subtractions per modmul); the
quotient-popcount model; the total decryption time; `Q=3000` and `20000`.

```text
bits  Q       bit errors  d ok  factor  null factor  mean gap
  40    3000          23  no    no      no           0.0031
  48    3000          22  no    no      no           0.0025
  56    3000          27  no    no      no           0.0023
  40   20000          22  no    no      no           0.0019
  48   20000          23  no    no      no           0.0019
  56   20000          29  no    no      no           0.0013
```

The larger sample did not help; the bit errors are about half the exponent. The
conditional-subtraction implementation's total-time leak is not exploitable by this
Kocher model on the Ryzen. The constant-time null does not factor.

**The software timing route is exhausted.** `%` (E57) and conditional subtraction (E58)
both give no signal. The synthetic E54/E55 step remains a model. A real power or cache
side channel is the remaining option, and both require a different measurement.

## 6x. The Flush+Reload cache attack on the table-based RSA (E59)

The victim on CPU 0, the attacker on the SMT sibling CPU 12; the table `T0 = 1`,
`T1 = c`; the per-bit flush and probe.

```text
bits  bit errs  corrected d  factor  null bit errs  null factor
  40         1  yes          yes     20             no
  48         0  yes          yes     29             no
  56         1  yes          yes     27             no
```

The victim loads the selected table line; the attacker flushes both lines before the
step and times the reload after it; the hot line is the bit. The attack leaks all but
one exponent bit; the one-bit flip search recovers the exact `d`; `e*d - 1` factors `N`.
The constant-time select loads both lines, so both are hot and the null fails with
20-29 bit errors.

**This is a real full-RSA break** of the table-based implementation through the shared
SMT cache. It is conditional on the implementation using a table lookup and on the
attacker sharing the physical core; it is not general RSA.

## 6y. The real library: OpenSSL 3.5 is constant-time (E60)

The system OpenSSL 3.5.5; the RSA-1024 decrypt is correct (plen 16, ok 1); the average
`70.6 us`; the `BN_mod_exp_mont_consttime` symbol is present; the E59 local table break
is true.

E59 breaks a **local table-based** exponentiation by Flush+Reload on the table lines.
The real library's RSA decrypt uses the constant-time modular exponentiation, whose
table accesses are data-independent, and the table lives in a stack `powerbuf` the
attacker cannot address. The local break is conditional on a vulnerable implementation;
it does not extend to OpenSSL 3.5's default.

A vulnerable OpenSSL (1.0.2) or the non-consttime `BN_mod_exp` with a signal-based stack
spy would be needed. That is a different, version-specific attack, and it is not
implemented here.

## 6z. The non-consttime OpenSSL stack spy: the table is not on the stack (E61)

The OpenSSL 3.5.5's `BN_mod_exp` (window path) and `BN_mod_exp_mont_consttime`; the
signal handler runs on the victim every 30 us and scans `+/-256 KB` of its stack for
`base^2 mod N`.

```text
consttime=0: found 0
consttime=1: found 0
```

The `BN_mod_exp` table lives in the `BN_CTX` pool on the **heap**, not on the victim's
stack. The stack spy does not locate it; the non-consttime attack does not extend via
this spy. A heap scan or a shared `BN_CTX` would be needed; that is a different attack.

**This is a negative.** The local E59 break stands, and the OpenSSL non-consttime path
is not broken by the stack spy.

## 6aa. The cross-process Flush+Reload: the table break survives separate address spaces (E62)

E59 ran the victim and the attacker as threads, so the attacker shared the victim's
address space and could have read `d` directly. E62 separates them into two processes.
The victim reads `d` from stdin, never from argv and never into the shared mapping; the
attacker maps only the shared table lines and the `req`/`ack` words.

```text
bits  leak bit errors (mean +- CI95)  dec  factor  null bit errors  null factor  d-free  effect
  40  0.60 +- 0.43 (std 0.49)          5/5  5/5     18.60 +- 2.12   0/5          5/5     10.3
  48  1.00 +- 0.00 (std 0.00)          5/5  5/5     21.60 +- 0.89   0/5          5/5     28.6
  56  0.20 +- 0.35 (std 0.40)          5/5  5/5     26.60 +- 1.05   0/5          5/5     29.5
```

The attacker flushes both 64-byte table lines before each step, posts `req = s+1`, waits
for `ack = s+1`, then times the reload of both lines; the hot line is the bit. The
one-bit flip search recovers the exact `d` and `e*d - 1` factors `N`. The constant-time
select loads both lines, so both are hot and the null keeps 18.6-26.6 bit errors. The
shared 4096-byte mapping contains neither the 8-byte little-endian `d` nor its decimal
string in every rep.

**This is the same table-based RSA break as E59, now genuine across process boundaries.**
It is conditional on a table lookup and on the attacker sharing the physical core and a
mapped table line; it is not general RSA. The signal-handler/BN_CTX variant would run
inside the victim process, which is the same address space and therefore not a side
channel; it was not pursued as an attack.

## 6ab. The adaptive cosine zoom: the 50.14 fixed point in poly(log N), and the wall is the estimator (E63/E63b)

The construction: the 50.14 noisy cosine oracle `O(k)` returns `b = +1` with
`p = (1 + cos(2 pi k d / N))/2`, else `-1`; the range prior `d in [1, N/2)`; the public
fixed score with `M ~ sqrt N` random frequencies and the `x -> x+1` walk.

E63 keeps the even cosine oracle and chooses `k` from the current posterior. Stage 1 is
a 256-point zoom grid, 32 queries per scale, the 0.05%-99.95% interval; stage 2 is an
exact 81-candidate grid around the zoom estimate. Both stages are constant-size.

```text
 n  exact          q median  q mean +- CI95      work    fixed ok  fixed work  single k=1  ratio
 8  49/50  0.98      248     255.8 +-  14.4      59288   10/10        30480      1/10        0.5
10  50/50  1.00      310     320.1 +-  15.1      75510   10/10       153300      0/10        2.0
12  50/50  1.00      404     440.1 +-  50.8      99964   10/10       736920      1/10        7.4
14  19/20  0.95      499     558.1 +- 131.7     124419   10/10      3440220      0/10       27.7
16  10/10  1.00      573     558.6 +-  48.9     141613   10/10     15728160      0/10      111.1
```

The median query count grows with slope `1.246` in log-log vs `n`; the work is
`B*q1 + 81*q2`, constant per query. The fixed-data MAP at the same query budget also
succeeds, but its work is `(N/2)*T`; the ratio grows from `0.5` at n=8 to `111` at n=16.
The single-frequency `k=1` route fails at every n. The edge `d=N/2-1` recovers at every
n; the reflected secret `N-d` returns the lower `d`, so the orientation bit is not
recovered.

The construction-budget control (E63b, post-hoc but declared in the pre-registration):
with the construction's own `M = max(4*ceil(sqrt N), 48n)` random frequencies, the exact
MAP recovers `d` 10/10 at n=8..14; the work is `(N/2)*M`, `0.8x` to `44.2x` the ACZ work.

```text
 n   M   exact   work      ACZ work  ratio
 8  384  10/10    48768     59288    0.8
10  480  10/10   245280     75510    3.2
12  576  10/10  1179072     99964   11.8
14  672  10/10  5504352    124419   44.2
```

**The wall is the estimator.** The construction's own samples already contain `d`
exactly under an O(N) MAP; the forward walk is a threshold+scan estimator, not a channel
limit. The adaptive cosine zoom keeps the even channel and reduces the work to
poly(log N) on a tunable-frequency oracle.

**Withdrawal.** The earlier categorical statement that a scalar substrate "can provably
never read d" is withdrawn for the fixed-point instance; it stands only for the
orientation bit, which E63 does not recover. The quadrature is necessary for the
orientation bit, not for the fixed point.

**Ceiling.** E63 is a 95-100% algorithm, not 100%: at n=14 one trial lost `d`
catastrophically (error 386) when the 99.9% zoom interval excluded it. It is conditional
on a tunable-frequency cosine oracle; it does not construct the general order-finding
oracle and is not a general RSA break. This is a re-encoding of the fixed-point
instance, not a crossing of the orientation wall or the general order-finding barrier.

## 6ac. The restarted adaptive cosine zoom: the catastrophic miss is removed (E64)

E63's single zoom grid lost `d` on a wrong mode at n=14 (error 386, 1/20). E64 runs four
independent ACZ branches and selects the candidate with the highest likelihood on the
pooled queries.

```text
 n  exact          q median  q mean +- CI95      work    first-run  ratio30
 8  50/50  1.00      1056     1107.5 +-  75.4     260602   50/50       0.1
10  50/50  1.00      1308     1355.3 +-  58.6     324022   50/50       0.5
12  50/50  1.00      1659     1683.9 +-  64.4     415457   49/50       1.8
14  30/30  1.00      1880     2086.5 +- 181.5     473400   30/30       7.3
16  20/20  1.00      2087     2101.1 +-  94.2     524637   20/20      30.0
```

200/200 exact. The first-run control still has one miss (n=12, 49/50), which is the E63
failure mode; the pooled likelihood recovers the true `d` in every trial where it is
among the four candidates (zero selection errors). The median query count grows with
slope `1.007` in log-log vs `n`; the work is four times E63 and still `O(log N)`. The
ratio to the fixed 30n MAP grows to `30x` at n=16 (the construction-budget ratio at n=14
is `11.6x`; n=16 was not in E63b).

The edge `d=N/2-1` recovers; the reflected secret still returns the lower `d`. The
orientation bit is not recovered, and the oracle is still conditional on a
tunable-frequency cosine source. E64 removes the random failure, not the conditional.

## 6ad. The substrate supply test: the 20.x stack is fixed-mode, not the ACZ oracle (E65)

The ACZ oracle needs `O(k) -> b` with a secret `d`,
`P(b = +1) = (1 + cos(2 pi k d / N))/2`, a per-query frequency, fresh bits, and the
50.14 coset phase. E65 loads the three named tools and checks the interface they expose.

```text
tool                      C1 k,d  C2 k/query  C3 fresh  C4 coset  phase
20.5 phase lasing          no        no         no        no    exp(i 2 pi (a^x mod N)/N)
20.9 filter bank           no        no         no        no    fixed heads f_h = 2^h / 2^H
20.11 contained cavity     no        no         no        no    eigenbasis of the a^x mod N grating
```

20.5 is one deterministic FFT of the modular exponentiation grating; 20.9's heads are
fixed log-spaced; 20.11 is the covariance eigenbasis of the same fixed grating. None
exposes a callable with a chosen `k` and a secret `d`, a per-query frequency, or fresh
bits. The ACZ oracle is not supplied; a reconfigurable tunable-frequency source is a new
hardware requirement. The 20.11a file also imports the dead-pathed `holo_core`; its
grating builder was extracted from the source for this test.

**This is a negative for the substrate bridge, not for the algorithm.** E63/E64 stand as
algorithmic re-encodings conditional on the oracle; the current 20.x stack cannot supply
that oracle as written. The next substrate step is a reconfigurable phase source with a
calibrated single-bit readout, not another fixed grating.

## 6ae. The analog cosine oracle on the E40 chain: E66 setup invalid, E66b partial (E66/E66b)

E66 used a stereo WAV; the EVO4's `hw:1,0` is 4-channel and `aplay` rejected it
(`Channels count non available`). E66 played no tone and measured the HDA noise; it is
`SETUP_INVALID`, not a physics result, and its checks are excluded. E66b uses a
4-channel WAV (channels 0/1 the tone, 2/3 silent); the chain plays.

The usable-k phase fit (amplitude > 0.1 max; the 24 kHz point is excluded):

```text
d inferred  +22.976   (true 23)
R^2         0.99999
residual    0.0480 rad
null d      -0.006
drift       0.0110 rad
ACZ         23 in 3 queries
scan        23 in 32 queries
```

The tone ratio at k=1..8 is 5.3-8.2, below the pre-registered >50; the E40 ratio used a
different band and level. The phase fit, the null, the drift, the ACZ, and the scan all
pass; the ratio check is the one failure. E66b is a PARTIAL: the analog oracle and the
adaptive recovery are physically demonstrated at N=64; the tone-ratio metric needs
recalibration, and N=64 is a feasibility test, not the asymptotic advantage.

The ACZ's 3 queries vs the scan's 32 is a 10.7x query advantage at N=64. The orientation
bit is still not recovered (the lower-half prior), and the general RSA/order-finding
construction is still missing.

## 6af. The analog ACZ at N=256 and the orientation control (E67)

The E40 chain, 4-channel EVO4 -> HDA line-in; `N = 256`, `f_k = k * 187.5 Hz`,
`k = 1..128`; secret `d = 91`; orientation secret `d' = 165`.

```text
phase fit d   +90.997   (true 91)
R^2           1.00000
residual      0.0441 rad
null d        +0.213
drift         0.0688 rad
ACZ           91 in 3 queries
scan          91 in 128 queries
orientation   165 -> 91
```

The usable-k fit (126 of 128 k; the two excluded are below 0.1 of the maximum amplitude)
is exact. The ACZ uses 3 queries against the scan's 128, a 42.7x advantage. The
upper-half secret 165 returns 91, the lower reflection: the orientation bit is not
recovered, as the wall requires. The tone ratio 2.8-6.1 is reported but not a pass/fail;
the phase fit is the alive criterion, as pre-registered.

**This is the strongest physical result in the record:** the analog cosine oracle and the
adaptive recovery are physically demonstrated at N=256, with the reflected-secret control
confirming the orientation wall. It is still the 50.14 fixed-point model, not the general
order-finding/RSA construction.

## 6ag. The arithmetic-to-phase map: the CF-only gap and the order check (E68/E68b)

The map: `s_x = a^x mod N`; the I/Q grating `exp(i 2 pi s_x/N)`; the complex FFT peaks at
`j = M/r`; the continued fraction of `j/M` gives a divisor of `r`. E68's CF-only recovery
returned `6` for N=35 (r=12) and `15` for N=77 (r=30); the top peak's denominator is
`r/gcd(c,r)`, the standard Shor post-processing situation.

E68b tries the top K peaks' denominators and takes the first with `pow(a, d, N) == 1`:

```text
N   r   M = m r (m=1,2,4,8)   r recovered
15  4   all                   4
21  6   all                   6
35  12  all                   12
77  30  all                   30
```

The truncated `M = r/2` does not recover `r`; the shuffled null's CF denominator is not
`r`; the factors follow from `gcd(a^(r/2) +- 1, N)`.

The physical I/Q at N=15, a=2: the FFT peak at 12 kHz; `r=4`; the real-only FFT has the
negative peak (1.0); the I/Q image is 8.9 dB down (0.36 of the peak); the shuffled null's
CF denominator is 13 at 15 kHz. The quadrature reads the sign; the map works.

**The length is `r`, not `poly(log N)`.** `M = r` recovers; `M = r/2` does not. The
substrate is `O(r) = O(N)`, the E49 wall. The quadrature sign is available, but the
length is the binding constraint. The general `poly(log N)` order-finding construction is
not achieved.

## 6ah. The Gauss-sum closed form: the classical route is bedrock (E69)

The single-period DFT coefficient of the modular exponentiation sequence is a Gauss sum
`tau(chi_k)`. For N prime and `a` a primitive root, every nontrivial coefficient has the
same magnitude `sqrt(N)`:

```text
 N   a   r   |C| min   |C| max   max/min
17   3  16   4.1231    4.1231    1.0000
19   2  18   4.3589    4.3589    1.0000
15   2   4   1.0616    2.9788    2.8059
21   2   6   1.0994    4.1682    3.7913
35   2  12   1.0994    5.3811    4.8945
```

The DFT of a period-`r` sequence has `r` independent coefficients; the closed form has
`r` outputs, not `poly(log N)`. The repeated-grating peak at `M/r` is the repetition
(E68b: `M=r` recovers, `M=r/2` fails), not the single-period transform. There is no
k-local feature that reveals `r` with `O(log N)` outputs.

The classical enumeration, with the measured row for each:

```text
direct grating/FFT        O(r) = O(N)                    E68b
Moire/CRT scanner         O(sqrt N)                      E44
arccos/even inversion     N^2.5                          E45
lattice/birthday          O(sqrt N)                      E46
phase oracle/autocorr     M > r                          E49
Gauss-sum closed form     r coefficients, flat           E69
adaptive scalar ACZ       50.14 fixed point only         E63/E64/E67
side channels             implementation-conditional      E59/E62
catalytic QPE             cotangent momentum, forbidden  V15/V16/V17
quantum QPE               poly(log N), consumptive       E39/E43
```

**No classical row is `poly(log N)`.** The best classical route is `O(sqrt N)` (E44,
`2^{0.329 n}`); the direct grating is `O(N)`; the closed form is `r`-dimensional. The
only `poly(log N)` route is the quantum QPE, and it is consumptive (E39/E43). The
classical route is bedrock. The quantum route remains the open resource question, not a
classical re-encoding.

## 6ai. The QPE resource audit: the only poly(log N) route is consumptive (E70)

The audit reconciles E39/E52, E43, V15/V16/V17.

```text
route                 logical        physical        restore      momentum
QPE (E39/E52)         4098 @2048b    6-20M (1.8e6x)  1/order      none (unitary)
catalytic (V15/V17)   N^1.5 log N    n/a             q exact      exp 1.78e-2/step
classical (E44/E68b)  sqrtN / O(N)   n/a             n/a          n/a
```

The QPE: 4/4 at T=6; `p_max = 1/order` (0.250, 0.500, 0.167, 0.333); the logical count
is 2.0 per bit (4098 at 2048 bits); the physical overhead is 1.8e6x. The branch
restoration is at most 1/order: the read is consumptive. The catalytic: q restored to
1.67e-16; the p slope 0.0178 per step; 2.56e15 at 1990 steps; the prep is N^1.5 log N,
sqrt N worse than the classical, Gamma 0.00136. The classical: sqrt N or O(N).

No route has all four: poly(log N) logical, poly(log N) physical, exact restoration, no
exponential momentum. The QPE has the first two and no momentum, but the restoration is
1/order. The catalytic has the restoration but not the others. The classical has neither.
The jackpot is the quantum QPE, and its cost is the quantum hardware plus the
consumptive measurement, not a hidden classical resource. No free lunch.

## 6aj. The exact-inverse lift: exact and momentum-free but 2^n state; the jackpot is hardware-blocked (E71)

The E39 QPE at T=6, w=4/5. The full state `V|0>|1>`; the exact inverse `V^dagger`.

```text
 N   a  w  dim   inv_err   norm  p_branch  p_x    1/order
15   2  4  1024  8.77e-15  1.0000  0.2500  0.2500  0.2500
15   4  4  1024  7.63e-15  1.0000  0.5000  0.5000  0.5000
21   2  5  2048  8.22e-15  1.0000  0.1670  0.1670  0.1667
21   4  5  2048  7.42e-15  1.0000  0.3335  0.3335  0.3333
```

The exact inverse restores the full state to machine precision and conserves the norm
(the quadratic invariant): the exact-inverse lift has no exponential momentum. But the
classical state is `2^(t+w)` amplitudes, and the normalized branch restoration is
`p_x = 1/order`: the read is consumptive.

The four-property ledger:

```text
exact-inverse classical   poly logical T, poly physical F, exact restore T, no momentum T
QPE hardware              poly logical T, poly physical T, exact restore F, no momentum T
catalytic V17             poly logical F, poly physical F, exact restore T, no momentum F
variants with all four: []
```

No variant has all four. The exact-inverse lift trades the momentum for the `2^(t+w)`
state; the QPE hardware trades the restoration for the `1/order` measurement. The general
`poly(log N)` jackpot is hardware-blocked at the `1.8e6x` QPE physical gap. The classical
and catalytic variants are not the route; the quantum QPE is, and its cost is the
hardware.

## 6ak. The tape-native phase estimation: the tape is the hardware (E72)

The E23 catalytic tape (integer phases mod 2^64, dirty, SHA-256 restoration). The ACZ
query writes `k*d mod N` to the tape cell, reads it, and uncomputes it.

```text
 N    d   q  read  restore  map  Gamma
64   23   1  True  True     23   10.7
128  45   2  True  True     45   10.7
256  91   2  True  True     91   21.3
```

The tape restores after every query; the ACZ recovers `d`; Gamma = (N/2)/(3q) is
10.7-21.3 and grows 2.0x; the no-query null fails; the dirty tape does not change the
answer (5/5). The tape is the substrate; the gate-model qubit count and the 1.8e6x gap
are not the frame. The 6ai/6aj gate-model label is retired for the tape frame.

## 6al. The gate-level QPE on the tape (E73)

The E39 QPE gates (Hadamards, controlled-`U^{2^j}`, inverse QFT) on the tape state vector.

```text
 N   a  T  w  order  x*  map  inv_err    Gamma
15   2  6  4    4    0    4   8.77e-15   0.17
21   2  6  5    6    0    6   8.22e-15   0.24
255  2  8  8    8    0    8   3.48e-14   1.76
```

The gates recover the order at every case; the inverse restores the state to `3.5e-14`
or better; the norm is 1. Gamma = `(N/2)/(T^2+T)` is `0.17/0.24` at the small N and
`1.76` at N=255, growth `10.58x`. The float state's digest is not bit-identical at the
`1e-14` noise; the integer tape's bit-exact restoration is E23/E72. The tape is the
substrate; the gate-level QPE runs on it.

## 6am. The tape at N=65536: the ACZ Gamma 2730.7, bit-exact (E74)

The E23 tape; the ACZ and the gate-level QPE.

```text
ACZ   N=1024,4096,16384,65536; q=3,3,4,4; bit-exact; Gamma 56.9,227.6,682.7,2730.7
      (48x growth)
QPE   N=1024,2048,4096,8192; order 256,512,1024,2048; inv_err
      1.45e-13,2.91e-13,5.82e-13,1.16e-12; state 1M,4M,16M,67M; Gamma
      4.7,7.8,13.1,22.5 (4.8x)
```

The ACZ tape is bit-exact at every N; the Gamma grows `48x` to `2730.7` at N=65536. The
QPE recovers the order to N=8192; the float inverse error is `1.16e-12` at the 67M state,
marginally above the `1e-12` threshold (one failure). The ACZ's tape is 8 cells with the
`O(N)` posterior; the QPE's state is `O(N^2)`. The tape is the substrate; the `O(r)`
grating is avoided; the `O(N)` posterior remains; the total is not `poly(log N)`.

## 6an. The zoom grid on the tape at N=65536: the ACZ works, the order phase does not (E75)

The E23 tape; the E64 zoom grid (B=256, Q=32).

```text
ACZ zoom    q=192   work 37952   Gamma 85.3   bit-exact   map 32767
order zoom  q=8256  work 2.1M    Gamma 0.7    map 16368 vs r=16384; pow false
```

The ACZ zoom's work is below the `O(N)` exact posterior (`37952 < 262144`) and the Gamma
is `85.3`; the tape is bit-exact. The order zoom fails: the grid parameterizes the
candidate as `x = r`, so the phase `k/r` is nonlinear, the interval does not shrink (the
query count hits the budget), and the local `+-40` window misses `r = 16384`. The order
phase needs the `u = 1/r` variable, where the phase `k u` is linear and the ACZ grid
applies directly. The order route is open, not claimed.

## 6ao. The u=1/r grid on the tape: the ACZ zoom works, the order grid aliases (E75/E76)

E75: the ACZ zoom on the E23 tape at N=65536 is bit-exact with `q=192`, work `37952`,
Gamma `85.3`, below the `O(N)` exact posterior (`262144`).

E76: the order grid in `u=1/r` hit the harmonic alias. The initial `u` range includes
`u=1` (the `r=1`) and `u=1/2` (the `r=2`); the zoom estimate collapsed to `1`; the local
window at `u=1` had zero posterior weight and the run divided by zero. The order was not
recovered. This is not a tape failure: the tape cell is bit-exact; the alias is the grid's
range and interval selection.

The fix is the alias-aware `u` grid: the range `[1/N, 1/3)` (the `r>=3`), the 99.9%
interval on the *low* branch of the phase, and the entropy-greedy `k` (E63's rule), not
the largest `k`. The ACZ's `[0,N/2]` range avoids the `N-d` and `N/2-d` aliases for the
same reason. The order route is open, not claimed.

## 6ap. The alias-aware u grid still misses the order (E77)

The E23 tape; the `u=1/r` grid `[1/N,1/3)`; the low branch; the entropy-greedy `k`; the
pow verifier.

```text
 N      a   r       q    work   Gamma  factor  pow
65536   3   16384   104  25224  56.89  []      False
65535   2   16       34  8354   0.17   []      False
```

The tape is bit-exact and the work is low, but the map is not an order: `pow(a,r,N) != 1`
at both cases and the factor set is empty. The low branch and the pow verifier did not
remove the harmonic aliases. The order phase route is still open; the ACZ fixed-point
route (E75) is the one that works on the tape.

## 6aq. The QPE's multi-rung on the tape: the order and the factor; the work is O(N log N) (E78)

The phase sequence `a^x mod N` on the E23 tape's `2^T` cells; the FFT at the QPE rungs
`k = 2^j`.

```text
 N      a  T  cells    j      r      order  factor      restore  work      Gamma
8192    3 13   8192  1180   2048   2048   [2,4096]     True     106496    0.0192
16384   3 14  16384   508   4096   4096   [2,8192]     True     229376    0.0179
32768   3 15  32768 11068   8192   8192   [2,16384]    True     491520    0.0167
65536   3 16  65536  1276  16384  16384   [2,32768]    True    1048576    0.0156
65535   2 16  65536  4096     16     16   [255,257]    True    1048576    0.0000
```

The QPE's multi-rung on the tape recovers the order and a nontrivial factor at every
case, including the 16-bit semiprime `N=65535 = 255*257`; the tape is bit-exact. The work
is `T*2^T` (`O(N log N)`); the Gamma is below 1. The ACZ's `O(log N)` work (`37952`) is
the fixed-point route; the QPE's `O(N log N)` is the order route. The general
`poly(log N)` total is not reached.

## 6ar. The Kitaev rungs on the tape: the order and factor at O(log N) work (E79)

The `t=16` rungs; the phase `2^j c/r`; the bit; the `x`; the recover_order; the factor.

```text
 N      a  r       t   c     x     map    factor      restore  work  Gamma
65536   3  16384   16  1146  5196  16384  [2,32768]   True     512   32.00
65535   2  16      16  8     1     16     [255,257]   True     512   0.03
```

The `O(log N)` rungs recover the order and the factor on the bit-exact tape. The work
`t*R = 512` is far below E78's FFT (`1048576`) and E75's ACZ (`37952`). The Gamma at
N=65536 is `32.0`; the N=65535 is `0.03` (the order 16 is small). The oracle is
conditional: the tape's phase `c/r`; the `c`; the order. The general RSA's phase oracle
and the 2048-bit scale remain the open piece.

## 6as. The unknown-order oracle at small N; the 2048-bit state is 2^2048 (E80)

The E39 `qpe_distribution(n, a, T, w)` has no `r` and no `c`.

```text
 N   a  T   x   r  order  factor   tape   Gamma
15   2  6   0   4    4   [3,5]    True   0.22
15   4  6   0   2    2   [3,5]    True   0.11
21   2  6   0   6    6   [3,7]    True   0.33
21   4  6   0   3    3   []       True   0.17
```

The small-N unknown-order oracle recovers the orders `4,2,6,3`; the factors follow for the
even orders; `(21,4)` has the odd order `3`, the standard order-to-factor retry case, not
an oracle failure. The tape is bit-exact.

The 2048-bit unknown-order state is `2^2048` amplitudes; the tape's cells are `2^20`. The
state exceeds the tape. The general RSA's oracle is the quantum state, not the classical
tape. The 2048-bit scale is the block.

## 6at. The recursive saturated tape: 2^20 cells, the dirty entropy, the restoration (E82)

The E23 tape at `2^20` cells (8 MB); the recursive closed program (depth 20, winding 7);
the dirty byte entropy.

```text
cells 2^20; steps 2^20; winding 7; Gamma 20
entropy 7.999977 bits/byte before and after
closure restores True; uncompute restores True
catalytic invariance 3/3
mid-path diagnostic False (the first half closes on its own cells)
```

The tape is saturated at `2^20` cells; the recursive closed path restores bit-exactly; the
dirty entropy is unchanged; Gamma `20`; the invariance holds on three dirty tapes. The
mid-path diagnostic is the one miss: the first half's program closes on its own cells, so
the tape is not displaced at the midpoint. The entropy is the workspace, not the cost.

## 6au. The unknown-order oracle at 19-21 bits; the tape cutoff at w=19 (E81)

The E39 controlled-U (no `r`/`c`); the Kitaev rungs; the work register `2^w`; the state
`2^(w+1)`.

```text
bits  n        a  r       map     factor      state     tape fit  work  Gamma
19    109783   2  13640   13640   [311,353]   1048576   True      608   22.43
20    634063   2  63244   63244   [653,971]   2097152   False     640   98.82
21    830519   2  414348  414348  [877,947]   4194304   False     672   616.59
```

The unknown-order oracle works at 19-21 bits; the orders and the factors follow. The
state `2^(w+1)` fits the tape's `2^20` only at `w=19`; `w=20` needs `2^21` cells. The
2048-bit state is `2^2048`, `2^2028` times the tape. The tape route stops at `w=19`; the
general RSA's oracle is the quantum state.

## 6av. The 24-26 bit RAM window: the unknown-order oracle beyond the tape (E83)

The E39 controlled-U; the Kitaev rungs; the state `2^(w+1)` on RAM.

```text
bits  n         a  r        map      factor      state      RAM MB  work  Gamma
24    9057877   2  266230   266230   [2687,3371] 33554432   1024    768   346.7
25    8423809   2  4209002  4209002  []          67108864   2048    800   5261.3
26    34538831  2  17263476 17263476 [5077,6803] 134217728  4096    832   20749.4
```

The oracle recovers the orders at 24-26 bits; the factors follow at 24 and 26; the 25-bit
order is the `a^(r/2) = -1` case, the standard retry with another base. The state
`2^25-2^27` is 1-4 GB on RAM; the tape's `2^20` is exceeded. The 2048-bit state is
`2^2048`, `2^2028` times the tape. The classical window extends beyond `w=19`; the
2048-bit oracle is the quantum state.

## 6aw. The 25-bit prime square, the 27-bit RAM limit, the 2048-bit compression (E84)

The 25-bit `N=8423809 = 2903^2`. The order-finding's gcd gives `1` or `n`; the `p^2`
special case; the sqrt factor `2903`. The `a=3,5,7` retries do not change the `p^2`
structure.

The 27-bit `N=30049499`: the order `15019260`; the factor `[5189,5791]`; the state `2^28`
(8 GB); the work `864`; Gamma `17383.4`. The 28-bit state `2^29` (16 GB) was not
completed on the 30 GB machine (19 GB available; the psi plus the concatenate is 16 GB;
the timeout).

The 2048-bit state is `2^2048`; the r-coefficient representation is `~2^2048`; the
quantum QPE is 2048 qubits. No classical compression below `2^2048` was found. The
remaining route is the quantum QPE.

## 6ay. The 25-bit N is not a square; the E84 p^2 claim is retracted (E86)

The E84's `N=8423809` is not `2903^2`. The isqrt is `2902`; `2902^2 = 8421604`; the
`N = 8423809`; the difference `2205`. The E84's "`p^2`" claim is retracted; the 25-bit
factors `[]` are the `-1`/trivial cases, not the `p^2`. The standard Shor retry needs more
bases or the order's gcd.

The 2048-bit sampled QFT was not completed in E87/E89. E90 (6az) replaces the
construction and closes the conditional reconstruction at RSA-2048 scale; the
phase-oracle requirement is re-tested there.

## 6az. The RSA-2048-shaped sampled QFT: the conditional chain closes; the phase is the wall (E90)

E87 and E89 are withdrawn. Three defects, all exposed by the compiled run:

```text
1  the q loop bumped q by 2 until prime, so q was not 4r+1 and q-1 was not 4r; the
   "order" computed from the divisors of 4r was wrong (4097 bits, above 2^2048).
2  the Kitaev bits used k = 2^(T-1-j) and were assembled MSB-first, which reverses
   the binary expansion of c/r.
3  the convergent loop tried every multiple of every denominator up to N, an
   unbounded loop of order 2^2048.
```

The scale law was also wrong in the prereg. The continued-fraction lemma needs
`|x/2^T - c/r| < 1/(2r^2)`, so for an n-bit order, `T > 2 log2 r`; a 2048-bit order
needs `T = 4096`, not `T = 2048`.

E90 uses `p = 2R1+1`, `q = 2R2+1` (R1, R2 1023-bit primes), a base with `ord_p = R1`
(odd) and `ord_q = 2R2` (even), so `r = 2R1R2` is 2047 bits and `N = pq` is 2048 bits.
With `c` coprime to `r`, `x = floor(2^4096 c/r)`. The 24-thread C/GMP run:

```text
N 2048 bits; r 2047 bits; r < N; pow(a,r,N) = 1
T 4096; order recovered 1; match 1
control T=2048 fails 1 (the 2n law)
control orbit-MSB fails 1 (the orbit bit stream carries no order)
factor 1024 bits; cofactor 1024 bits; product == N; both prime
2^2048 materialized 0; total 3.0-6.0 s on 24 threads
```

The independent replay (`verify_e90.py`) passes 12/12: the product, primality, `r =
(p-1)(q-1)/2`, `pow(a,r,N)=1`, `x = floor(2^T c/r)`, the continued-fraction recovery,
the gcd factor, and both controls.

The controls are the point. The same phase at `T = 2048` does not recover the order,
confirming `T > 2 log2 r`. The classical MSB stream `[c 2^j mod N > N/2]`, computable
without `r`, does not recover the order either: the phase must be the eigenphase
`c/r`, not a bit stream read off the orbit.

The chain is closed conditionally at RSA-2048 scale: given the eigenphase, 4096
measurements and the continued fraction recover a 2047-bit order and a 1024-bit factor
in seconds, with `2^2048` never materialized. The missing input is the eigenphase. The
quantum QPE is the O(T) source; the classical tape would need the orbit superposition,
`r ~ 2^2048` amplitudes against `2^20` cells. The phase is the odd/quadrature bit of the
orbit, the same even/odd information the 50.14 projection cannot see. No break.

## 6ba. The orbit state entanglement: volume law, the exponent/work rank is r (E91)

E90's phase is the eigenphase of the orbit state
`|psi> = (1/sqrt Q) sum_j |j>|a^j mod N>`. The obvious classical compression is an
MPS / tensor network. E91 measures the exact Schmidt spectrum at n=10..16, choosing a
semiprime with a large `lcm(p-1,q-1)/N` and a maximal-order base:

```text
  n       N       r    r/N  log2 r   S_mid rank_mid   S_exp rank_exp
 10     899     420  0.467   8.714   4.998       32   8.714      420
 11    1739     828  0.476   9.693   4.998       32   9.693      828
 12    3953    1914  0.484  10.902   5.988       64  10.902     1914
 13    7169    3498  0.488  11.772   5.994       64  11.772     3498
 14   14803    7280  0.492  12.830   6.993      128  12.830     7280
 15   32639   16128  0.494  13.977   6.996      128  13.977    16128
 16   64507   32000  0.496  14.966   7.997      256  14.966    32000

slope log2 r vs n          1.0446
slope S_mid vs n           0.5000
```

The exponent/work cut has Schmidt rank `r ~ 2^(n-1)` and entropy `log2 r`; the middle
work cut has entropy `n/2` and rank `2^(n/2)`; the suffix cuts are volume-law (`S(m)=m`
within 0.1 bits for `2 <= m <= n-4`, then saturate at `log2 r`). 8/8 checks, 10/10
independent replay. The `n=16` curve goes from `S=1` at the one-bit cut to `S=14.966`
at the exponent/work cut, with rank `32000 = r`.

This rules out exact MPS compression below `r` at the exponent/work cut: the QFT on the
exponent register is local to one side and does not reduce the rank. It does not rule
out every classical algorithm; it closes the state-compression route. The phase source
moves to the n+1-qubit Kitaev path (`goals/PHASE_SOURCE_NPLUS1.md`): 2049 coherent
qubits at n=2048, 4096 measurements, O(n^3) gates, `2^2049` amplitudes against the
tape's `2^20`. No quantum hardware is present. No break.

## 6bb. The direct Gauss-sum route: the unit compression is factor-dependent (E92)

E91 closed state compression; E92 tests the direct additive Gauss sums
`G(k) = sum_{y in <a>} exp(2 pi i k y / N)` at n=10..14. The unit part has exactly
`d = phi(N)/r` values, the Gaussian periods `(mu(N) +- tau)/2` with `tau^2 = c`, the
conductor of the quadratic character with kernel `H`:

```text
  n      N      r   d  cond   |G|min   |G|max  unitvals     corr   supp nonunit
 10    899    420   2     q    2.828  420.000         2  -0.1713      0       3
 11   1739    828   2     q    3.464  828.000         2  -0.1555      0       3
 12   3953   1914   2     N   29.000 1914.000         2   0.9847   1914       2
 13   7571   3696   2     N   33.000 3696.000         2  -0.9882   3696       2
 14  14017   6890   2     p    5.196 6890.000         2  -0.0854     53       3
```

The dichotomy is the result. For conductor `N`, the values are computable from `N`
(Jacobi symbol and the quadratic Gauss sum sign), and the unit-only inverse recovers
`H`'s membership up to the known complement fixed by `N mod 4`: support `= r`,
`|corr| > 0.98`. But `r = |H| = phi(N)/2`, and `phi(N)` is not computable from `N`
without factoring. For conductor `p` or `q`, the values require the factor, and the
unit-only inverse fails (`|corr| < 0.2`, support `0` or `53`, not `r`). The non-unit
sums carry the factor information and need the orbit. No zeros: `min |G| > 0`, so no
short additive recurrence. Checks 7/7.

The direct Gauss-sum route does not bypass the factorization: it needs the factor, or
it gives a membership test whose group order is still `phi(N)/2`, or it needs the orbit
for the non-unit sums. No break.

## 6bc. The conductor-N membership test cannot recover phi(N) (E93)

E92's conductor-N case gives a poly(log N) membership test for `H = ker chi`, the Jacobi
kernel, with `|H| = phi(N)/2`. E93 tests the natural extension: count `H` to get
`phi(N)`, then factor `N` from `p+q = N+1-phi` and the discriminant.

```text
  n      N     p     q     phi      m_req  log2 m   slope      agree
 10    551    19    29     504      75900   16.21  -0.460        550
 11   1829    31    59    1740     836310   19.67  -0.523       1828
 12   3127    59    53    3016    2444532   21.22  -0.512       3126
 13   7493    59   127    7308   14036262   23.74  -0.520       7492
 14   8453   107    79    8268   17863302   24.09  -0.517       8452
```

The membership test is exact (`agree = N-1`). The sampling estimator
`phi_hat = 2 N count / m` has std `~ N/sqrt(m)` (slope `-0.46` to `-0.52`), so the
sample count for absolute error `< 1` is `~ N^2` (log2 slope `1.97`); at n=14 it is
already `1.8e7`, at n=2048 it is `2^4096`. Exact counting is `O(N) = O(2^n)`. The sum
identity `S_H = (r/2) N` for `N = 1 mod 4` holds but is circular because `r = |H|` is
the unknown. Checks 6/6.

The membership test gives a coset, not the group order. Recovering `phi(N)` from it is
exact counting, which is exponential. No break.

## 6bd. The Coppersmith/lattice route has no public input (E94)

E91, E92, and E93 closed the state, Gauss-sum, and membership routes. E94 calibrates the
last classical family, the Coppersmith partial-key lattice. With `p = p0 + x0`, `p0` the
top `h` bits and `x0` the low `k = m - h` bits (`m = n/2`), the lattice factors `N` when
`|x0| < N^(1/4)`, i.e. `h > n/4`:

```text
n=32 p=57587 (16 bits) threshold p_bits/2=8.0
  h= 6: factor m=3;  h= 8: FAIL;  h=10: factor m=3;  h*=10
n=40 p=667903 (20 bits) threshold p_bits/2=10.0
  h= 8: factor m=5;  h=10: FAIL;  h=12: factor m=3;  h*=12
n=48 p=15444031 (24 bits) threshold p_bits/2=12.0
  h=10: FAIL;  h=12: FAIL;  h=14: factor m=2;  h*=14

threshold h* = [10, 12, 14]; fit slope = 0.2500
```

The empirical threshold is `h* = n/4 + 2`, slope `0.25`. At n=2048, `p` is 1024 bits;
`h* ~ 514` known bits are required. The public data (`N`, `a`, the Jacobi symbol)
provides 0 bits of `p`. With 0 known bits, `X = p = 2^1024` while `N^(1/4) = 2^512`;
the gap is `2^512`, and the lattice bound fails by construction. Checks 6/6. No break.

## 6be. The elliptic-curve route is subexponential (E95)

E94 closed the lattice route. E95 calibrates the elliptic-curve method on the same
balanced semiprimes (`B1=10000`, `B2=100000`, `K` in `{10,50,200,800}`):

```text
b=40  Kmin 10   b=48  Kmin 10
b=56  Kmin 50   b=64  Kmin 50
```

The curve count grows with the factor size. The standard ECM complexity at
`p = 2^1024` is

```text
exp(sqrt(2 ln p ln ln p)) = 10^41.9 curve operations,
```

about `10^25` years at `10^9` curves/s. Checks 5/5. The factors are balanced primes with
no small structure; ECM is subexponential and cannot reach 1024-bit factors. No break.

## 6bf. The class-group 2-torsion is O(sqrt N) (E96)

E95 closed ECM. E96 tests the class-group route directly. For `D = -4N`, the ambiguous
`b=0` forms are `[a,0,N/a]` for `a | N`; the principal form is `[1,0,N]` and the
nontrivial 2-torsion is `[p,0,q]`, which reveals the factor. The scan:

```text
n=32 N=2703539651        form [47287,0,57173]        iters=47287      0.001s
n=40 N=558778960547      form [551107,0,1013921]     iters=551107     0.013s
n=48 N=213828553477717   form [12964823,0,16492979]  iters=12964823   0.303s
n=56 N=39020388123637733 form [159307649,0,244937317] iters=159307649 3.703s

slope log2(iterations) vs n = 0.4964
at n=2048: 2^1024 iterations, 5.70e+291 years at 1e9 iterations/s
```

The 2-torsion is found at `a = min(p,q) ~ 2^(n/2)`: `O(sqrt N)`, slope 0.5. The full
class group (all reduced forms) has `h ~ sqrt(N) L(1,chi)` elements, at least as
expensive. Checks 6/6. The class group and its 2-torsion factor `N`, but only in
`O(sqrt N)` time. No break.

## 6bg. The full class group is O(sqrt N); the Bruhat-Tits shortcut is closed (E97)

E96 only did the `b=0` shortcut. E97 enumerates the full reduced-form class group of
discriminant `-4N` with the correct congruence `B^2 = -N mod a`, using Tonelli-Shanks,
Hensel lifting, 2-adic lifting, and CRT, with primitivity and the reduction boundary
conditions. It matches brute force on `N=15..91` (10/10).

```text
n=24 N=8543669          h=4432     amb=4 first=2521      h/sqrtN=1.516  0.01s
n=28 N=173543827        h=4716     amb=2 first=11863     h/sqrtN=0.358  0.02s
n=32 N=3341715151       h=37150    amb=2 first=51767     h/sqrtN=0.643  0.23s
n=36 N=42259671257      h=173408   amb=4 first=184057    h/sqrtN=0.844  0.63s
n=40 N=559560203791     h=499674   amb=2 first=605191    h/sqrtN=0.668  3.22s
n=44 N=12951653572901   h=5304340  amb=4 first=3126533   h/sqrtN=1.474 16.97s
n=48 N=234404575025329  h=6921876  amb=4 first=14953747  h/sqrtN=0.452 36.42s

class-number slope log2(h) vs n (n>=32) = 0.5005
at n=2048: 2^1024 forms, 5.70e+291 years at 1e9 forms/s
```

`h(-4N) ~ sqrt(N) L(1,chi)`; `h/sqrt(N)` is O(1); the exponent is 0.5005. The 2-torsion
is 2 or 4; the `b=0` form `[p,0,q]` is an involution and reveals the factor at
`a=min(p,q) ~ 2^(n/2)`. Checks 6/6. The full class group and its 2-torsion factor `N`
only in `O(sqrt N)` time. No break.

## 6bh. The Jacobi-symbol lattice has a fourfold ambiguity (E98)

E97 closed the class group. E98 tests the Jacobi-symbol lattice formulation explicitly.
For `N=pq`, the public data is `chi_N(a) = chi_p(a) chi_q(a)`; the split is hidden. On
the tested bases (units 2..59) for N=15,21,33,35,65,77,91, the four character pairs
`(1,chi_N)`, `(chi_N,1)`, `(chi_p,chi_q)`, `(chi_q,chi_p)` all satisfy the product and
all have the same norm:

```text
N=15  bases 31  norm2 62   LLL [62,62,62,62]
N=21  bases 33  norm2 66   LLL [66,66,66,66]
N=33  bases 35  norm2 70   LLL [70,70,70,70]
N=35  bases 40  norm2 80   LLL [80,80,80,80]
N=65  bases 43  norm2 86   LLL [86,86,86,86]
N=77  bases 45  norm2 90   LLL [90,90,90,90]
N=91  bases 46  norm2 92   LLL [92,92,92,92]
```

The four pairs are distinct and equally consistent; LLL preserves the four-solution
rank and no shortest vector selects the true pair. The four conductors are `{1,N,p,q}`;
selecting the `p` or `q` conductor is factoring. Checks 6/6. The Jacobi-symbol lattice
cannot factor `N` in poly(log N) time. No break.

## 6bi. The self-seeded bootstrap is a tape-native local search (E99)

The infinity report's temporal bootstrap pre-seeds the SAT solution on the tape and
verifies it in `O(M)`. E99 removes the pre-seed: the assignment lives in a dirty tape
cell, every WalkSAT flip is a tape increment recorded in the program, and `uncompute`
restores the exact initial digest.

```text
n=16 M= 69 success=10/10 restore=10/10 median_flips=26  max=224 2^n/flips=2.52e+03 flips/M=0.38
n=20 M= 86 success=10/10 restore=10/10 median_flips=101 max=1351 2^n/flips=1.04e+04 flips/M=1.17
n=24 M=103 success=10/10 restore=10/10 median_flips=52  max=872 2^n/flips=3.23e+05 flips/M=0.50
n=28 M=120 success=10/10 restore=10/10 median_flips=71  max=526 2^n/flips=3.78e+06 flips/M=0.59
n=32 M=138 success=10/10 restore=10/10 median_flips=131 max=342 2^n/flips=3.28e+07 flips/M=0.95
```

The loop solves every instance, verifies every solution, and restores every tape
bit-exactly (50/50). The planted instances are easy: median flips 26-131, `flips/M`
0.4-1.2, ratio `2^n/flips` up to 3.3e7. This is an easy-instance calibration, not a
general SAT solver; the `O(M)` pre-seeded verify holds only because the solution is
already on the tape. Self-seeding is a local search; the flips are the search time.
Checks 6/6. No break.

## 6bj. The self-seeded factoring loop fails at m=4 (E100)

E99's self-seeded loop solved planted 3-SAT; E100 applies the same loop to the factoring
constraint `p*q=N`, with the bit-vector multiplier CNF and the tape-resident assignment.
`pycosat` validates every CNF; the tape restores 30/30; the self-seeded WalkSAT finds no
factor at m=4..8, including the smallest `N=143=11*13`:

```text
m=4 N=143   vars=144 clauses=444  pycosat=True success=0/2 restore=2/2
m=5 N=667   vars=225 clauses=702  pycosat=True success=0/2 restore=2/2
m=6 N=2279  vars=324 clauses=1019 pycosat=True success=0/2 restore=2/2
m=7 N=8927  vars=441 clauses=1395 pycosat=True success=0/2 restore=2/2
m=8 N=34571 vars=576 clauses=1830 pycosat=True success=0/2 restore=2/2

success rates: {4: 0.0, 5: 0.0, 6: 0.0, 7: 0.0, 8: 0.0}
```

The prereg predicted m=4 solvable; C4 fails. The planted SAT success does not transfer:
the pre-seeded `O(M)` verify is doing the work, and self-seeding is a search over a
rugged constraint that this heuristic does not solve even at 4-bit factors. The tape
cycle is real; the factoring search is the wall. Checks 5/6, one falsified prediction.
No break.

## 6bk. The m=4 factoring wall was the heuristic; the wall is m=6 (E101)

E100 failed at m=4 with 2 restarts and 2000 flips. E101 strengthens the local search to
a C WalkSAT with 50 restarts, 20000 flips, and 50% noise, with pycosat as the CDCL
baseline and a tape replay of the successful flip sequence:

```text
m=4 N=143   vars=144 clauses=444  pycosat=True (0.000s) C=True  flips=1213 (0.6s)  replay=True restore=True
m=5 N=493   vars=225 clauses=702  pycosat=True (0.000s) C=True  flips=4602 (2.2s)  replay=True restore=True
m=6 N=2279  vars=324 clauses=1019 pycosat=True (0.001s) C=False flips=0    (5.9s)
m=7 N=5609  vars=441 clauses=1395 pycosat=True (0.001s) C=False flips=0    (8.1s)
m=8 N=29329 vars=576 clauses=1830 pycosat=True (0.002s) C=False flips=0    (10.6s)
```

E100's m=4 failure was the heuristic: the stronger search solves N=143 in 1213 flips.
m=5 solves in 4602 flips, about 3.8x for +1 bit. m=6,7,8 fail within 1e6 flips; the
local-search wall is m=6. The constraint itself is CDCL-easy (pycosat milliseconds), so
the wall is the local search's scaling, not satisfiability. The tape replay verifies
`p*q=N` and restores bit-exactly. Checks 5/5. No poly(log N). No break.

## 6bl. The order search is O(N), slope 0.9751 (E102)

E101's factoring wall moves to the order constraint. E102 keeps an R-bit candidate `r`
on the tape, draws a fresh candidate each try, applies the XOR difference as recorded
flips, checks `a^r = 1 mod N`, and factors via `gcd(a^(r/2) +/- 1, N)` with the standard
bad-base retry:

```text
N=   15 r=    4 median_tries=     7 tries/r= 1.75
N=   21 r=    6 median_tries=     6 tries/r= 1.00
N=   33 r=   10 median_tries=    24 tries/r= 2.40  (base 5; base 2 is bad)
N=   35 r=   12 median_tries=    14 tries/r= 1.17
N=  143 r=   60 median_tries=    45 tries/r= 0.75
N=  323 r=   72 median_tries=    47 tries/r= 0.65
N=  667 r=  308 median_tries=   164 tries/r= 0.53
N=  899 r=  140 median_tries=   600 tries/r= 4.29
N= 1763 r=  140 median_tries=    83 tries/r= 0.59
N= 3599 r= 1740 median_tries=  3736 tries/r= 2.15
N=10403 r= 5100 median_tries=  5431 tries/r= 1.06

log-log slope median tries vs N = 0.9751
```

All 55 trials find a multiple, factor, and restore bit-exactly. The density of multiples
of `r` in `[1,2^R)` is `1/r`, so the search takes `~r ~ O(N)` tries; the measured slope
is 0.9751. The classical order search is `O(N) = O(2^n)`, not poly(log N); the quantum
QPE/Kitaev source is `O(log N)` measurements. Checks 6/6. No break.

## 6bm. The division encoding does not move the m=6 wall (E103)

E101 failed at m=6 on the multiplier CNF. E103 repeats the strengthened search (50
restarts, 20000 flips, 50% noise) on a restoring long-division CNF: `R <- 2R + N_i`,
conditional subtract `p`, final `R=0`, with the divisor `p` as the search variable.

```text
m=6 N=1739  p=47  q=37  vars=673  clauses=2092  pycosat=True C=False (11.9s)
m=7 N=12091 p=107 q=113 vars=897  clauses=2804  pycosat=True C=False (16.0s)
m=8 N=51983 p=227 q=229 vars=1153 clauses=3620  pycosat=True C=False (20.8s)
```

pycosat validates every division CNF and finds a divisor; the strengthened local search
fails at m=6,7,8 exactly as on the multiplier encoding. The encoding did not move the
wall: the local-search hardness is the constraint, not the multiplier-vs-division
circuit. Checks 4/5, C2 falsified. No break.

## 6bn. The order-phase re-encoding now works on the tape (E104)

E75/E77 failed on the order phase because they used `k/r` (c=1, exponentially small),
the cosine only (even, locks to `1-u`), and `k<=n` (below the continued-fraction
precision). E104 changes all three: the eigenphase `c/r` with random `c` coprime, the
quadrature from the full tape phase, `k` up to `n^2`, and a neighborhood-preserving
grid refinement.

```text
N=65536 a=3 r=16384 c=12345 | new r=16384 u=0.753479003906 q=40000 factor=[2,32768] restore=True
  cos-only r_cf=31750 fail; k<=n r_cf=62015 fail
N=65535 a=2 r=16    c=7     | new r=16    u=0.437500000000 q=40000 factor=[255,257] restore=True
  cos-only r_cf=56515 fail; k<=n r_cf=16    pass
N= 8192 a=3 r=2048  c=1235  | new r=2048  u=0.603027343743 q=40000 factor=[2,4096] restore=True
  cos-only r_cf=7219 fail; k<=n r_cf=7003 fail
N=10403 a=2 r=5100  c=3217  | new r=5100  u=0.630784313721 q=40000 factor=[101,103] restore=True
  cos-only r_cf=6287 fail; k<=n r_cf=9206 fail
```

The new encoding recovers `r` for all four cases; the factors follow; every tape
restores bit-exactly. The cosine-only control fails on the orientation alias; the
`k<=n` control fails for the large-`r` cases (r=16 passes because `k<=n` is already
enough there). Work `q=40000`; the ACZ is `O(q)`, not the gate QPE. Checks 6/6. The
phase `c/r` is still the conditional input; the quantum eigenphase source remains the
wall. No jackpot.

## 6bo. The controlled-U source works with the E104 CF (E105)

E104 reconstructed the order from a supplied `c/r`. E105 removes the supplied phase: the
E39 controlled-U Kitaev source (work `w` bits, ancilla 1, state `2^(w+1)`, no `r`, no
`c`) produces the phase bits; the E104 continued fraction recovers the order.

```text
N=65536 a=3 w=17 t=34 r=16384 map=16384 factor=[2,32768] state=2^18 restore=True
N= 8192 a=3 w=14 t=28 r= 2048 map= 2048 factor=[2,4096]  state=2^15 restore=True
N=10403 a=2 w=14 t=28 r= 5100 map= 5100 factor=[101,103] state=2^15 restore=True
N=32768 a=3 w=16 t=32 r= 8192 map= 8192 factor=[2,16384] state=2^17 restore=True
```

The order and factor are recovered; the tape holds the bits and restores bit-exactly;
the state fits the tape for w<=19. The `t=w` control also recovers these orders, so the
`t=2w` precision prediction was too strong. Checks 5/6, C4 falsified. The 2048-bit state
`2^2049` is `2^2029` times the tape; that remains the wall. No jackpot.

## 6bp. The controlled-U source at w=19-20 and the exact tape cutoff (E106)

E105 ran the controlled-U source to w=17. E106 extends it to w=20 with a vectorized
modular permutation and measures the exact tape cutoff:

```text
w=17 N=82519  r=40940 t=34 map=40940 factor=[179,461] bytes=4MB  fit_complex=True  restore=True
w=18 N=195673 r=97394 t=36 map=97394 factor=[]        bytes=8MB  fit_complex=True  restore=True
w=19 N=325183 r= 9000 t=38 map= 9000 factor=[433,751] bytes=16MB fit_complex=False restore=True
w=20 N=696649 r=38610 t=40 map=38610 factor=[]        bytes=32MB fit_complex=False restore=True
```

The order is recovered for w=17..20; pow holds; the tape bits read and restore. The
exact cutoff is `w=18` for complex amplitudes (8 MB = the tape) and `w=19` for amplitude
counts (2^20 cells); `w=20` exceeds both (32 MB, 2^21 amplitudes). The empty factors at
w=18,20 are the bad-base cases; the order itself is recovered. The 2048-bit state
`2^2049` is `2^2029` times the tape. Checks 6/6. No jackpot.

## 6bq. The orbit compression fits; the Kitaev bit readout is the bug (E107)

E106 measured the full-state cutoff. E107 tests the exact orbit-basis compression:
the work register is supported on the `r` orbit elements, and the controlled-U is the
cyclic shift `j -> j+k mod r`, so the state is `2r` amplitudes, not `2^(w+1)`. For
Mersenne `N=2^w-1`, `r=w`, so w=20..40 runs where the full state is infeasible:

```text
w=20 r=20 state=40   full=2^21 compression=5.24e+04 fit=True
w=24 r=24 state=48   full=2^25 compression=6.99e+05 fit=True
w=28 r=28 state=56   full=2^29 compression=9.59e+06 fit=True
w=32 r=32 state=64   full=2^33 compression=1.34e+08 fit=True
w=40 r=40 state=80   full=2^41 compression=2.75e+10 fit=True
```

The orbit closes at the true order, the compressed state fits the tape at every w, the
ratio grows to 2.75e10 at w=40, and the tape restores. But the orbit-basis Kitaev does
not recover the order (`map=None` for w=20,24,28,40; `w=32` returns 4096, a multiple).
The E81/E105/E106 code measures the Hadamard-test probability at `k=2^(t-1-j)` and treats
the outcome as the bit, with no LSB-first feedback. That outcome is the sign of the
cosine, not the phase bit; the CF/multiple search masked it in E105/E106 at the tested
sizes. In the orbit basis the mask is gone.

The compression is exact; the phase readout is the bug. E105/E106's order recoveries are
PROVISIONAL and need the corrected readout. E104's ACZ uses the cosine directly and is
unaffected. Checks 4/6. No jackpot.

## 6br. The LSB readout is fixed; the eigenstate is the missing input (E108)

E107 exposed the MSB-first no-feedback bit convention. E108 implements the LSB-first
rungs `k=2^(j-1)` with the feedback phase `-2 pi L / 2^(t-j+1)` and validates on a known
eigenstate:

```text
eigen c=1 r=4 t=8 x=192 u=0.7500 ok=True
eigen c=3 r=4 t=8 x=64  u=0.2500 ok=True

full w=17 N=82519  r=40940 t=34 map=None   (fails)
full w=18 N=195673 r=97394 t=36 map=None   (fails)
full w=19 N=325183 r= 9000 t=38 map=None   (fails)
full w=20 N=696649 r=38610 t=40 map=None   (fails)

orbit w=20 r=20 map=20 factor=[1023,1025]       compression=5.24e+04
orbit w=24 r=24 map=24 factor=[4095,4097]       compression=6.99e+05
orbit w=28 r=28 map=28 factor=[16383,16385]     compression=9.59e+06
orbit w=32 r=32 map=32 factor=[65535,65537]     compression=1.34e+08
orbit w=40 r=40 map=40 factor=[1048575,1048577] compression=2.75e+10
```

The readout is correct on the eigenstate. The orbit compression recovers the order and
factor at w=20..40 and restores. The full-state source from `|1>` still fails at large r:
the iterative feedback assumes a definite eigenstate, and `|1>` is a superposition of r
eigenstates. For the small Mersenne r=20..40 the feedback happens to pin the phase; for
r~9e3..4e4 it does not. E105/E106's order recoveries used the wrong readout and are
WITHDRAWN. E104's ACZ uses the cosine directly and is unaffected. Checks 4/6. The missing
object is the eigenstate, not the readout. No jackpot.

## 6bs. The QFT eigenstate + ACZ works; the r-circularity remains (E109)

E108's LSB bit readout fails for non-dyadic r (the Hadamard p0 is `cos^2(pi frac)`, not
0/1). E109 prepares the eigenstate by the orbit QFT (`|0> -> FFT_r -> measure c ->
inverse FFT_r`, c measured not supplied) and reads it with the E104 ACZ:

```text
N=82519  r=40940 c=26477 phase_err=0 u=0.646726917440 q=40000 map=40940 factor=[179,461] restore=True
N=195673 r=97394 c=40936 phase_err=0 u=0.420313366326 q=192   map=97394 factor=[]        restore=True
N=325183 r= 9000 c= 3074 phase_err=0 u=0.341555555556 q=192   map= 9000 factor=[433,751] restore=True
N=696649 r=38610 c=11126 phase_err=0 u=0.288163688164 q=192   map=38610 factor=[]        restore=True
```

The order is recovered at all four, the factors follow for the good bases, every tape
restores, and the orbit state `r` compresses `2^(w+1)` by 5.4-117x. The QFT preparation
is exact (`phase_err=0`). The remaining wall is `r`: the FFT acts on `r` states, so
preparing `|u_c>` needs the orbit length, which is the unknown. The c is measured, not
supplied; the r is not. Checks 6/6. No jackpot.

## 6bt. The sine bit readout is fragile; the ACZ is the robust path (E110)

E108 used the cosine+feedback bits; E110 tests the sine bits (`-i` before the final H),
which read `[2^j c/r > 1/2]`:

```text
N=82519  r=40940 sine eigen_phase_err=3.27e-01 eigen_map=None full_map=None
N=195673 r=97394 sine eigen_phase_err=2.03e-01 eigen_map=None full_map=None
N=325183 r= 9000 sine eigen_phase_err=3.56e-01 eigen_map=None full_map=None
```

The sine bits fail on the exact eigenstate, not just on `|1>`: for non-dyadic `r`,
`c/r` has an infinite binary expansion, and at the truncation boundary the sine
probability is near 0.5. The bit readouts (cosine, sine, with/without feedback) are
fragile; the Mersenne small-r successes were CF luck. The ACZ reads the full phase with
both quadratures and is robust, but it needs the eigenstate, and the eigenstate needs
`r`. The `|1>` source still fails. Checks 3/5, C1/C2 falsified. No jackpot.

## 6bu. The semiclassical QFT circuit does not reproduce the distribution (E111)

E111 implements the Griffiths-Niu circuit over the work register (state 2^(w+1), no r):

```text
validate N=15 w=4 t=6 TV=0.0060
validate N=21 w=5 t=7 TV=0.5916
validate N=33 w=6 t=8 TV=0.7276

w=21 N=1546459 r=128640  map=None factor=[] tape=True state=2^22 fit=False
w=22 N=2415089 r=1205970 map=None factor=[] tape=True state=2^23 fit=False
```

The implemented convention (`k=0..t-1`, power `2^(t-1-k)`, lower-bit correction) matches
only N=15. A brute force over order/power/correction at N=21,33 gives best TV 0.37-0.49,
so the circuit family is wrong, not the parameters. The N=15 match was a coincidence.
The w=21-22 source returns `map=None`; the tape restores; the state 2^22,2^23 exceeds
the 2^20 tape. Checks 2/5. The full source without r remains unachieved. No jackpot.

## 6bv. The QPE bits are independent; the per-bit marginal is the target (E112)

E111 guessed the semiclassical circuit. E112 extracts the exact QPE state at tiny N and
the reference marginals:

```text
N=15 t=8  support=4    P(bit7=1)=0.5 P(bit6=1|bit7=0)=0.5 P(bit6=1|bit7=1)=0.5
N=21 t=10 support=1024 P(bit9=1)=0.5 P(bit8=1|bit9=0)=1/3 P(bit8=1|bit9=1)=1/3
N=33 t=12 support=4096 P(bit11=1)=0.5 P(bit10=1|bit11=0)=2/5 P(bit10=1|bit11=1)=2/5
```

The bits are independent at these t: the second conditional is constant (1/2, 1/3,
2/5), so the pairwise conditional is not the discriminator. The distribution factorizes;
the reference for the semiclassical QFT is the per-bit marginal sequence. The first
circuit p0 matches the 0.5 marginal for the low powers; the later bits need the correct
work-state evolution. E111's per-bit p0 sequence does not match the marginals, which is
why its TV is 0.59/0.73. The exact marginals are now the target. Checks 3/4, C4
falsified. The w=21-22 run remains blocked by the circuit derivation, not the tape. No
jackpot.

## 6bw. The per-bit p0 target is smooth; the circuit p0 is dyadic (E113)

E112 extracted the exact marginals; E113 scores the circuit p0 against them:

```text
N=21 t=10 marginals [0.5,0.375,0.344,0.336,0.334,0.333,0.333,0.333,0.333,0.5]
  best msb/k/none/1 mismatch=0.3998 TV=0.684 p0=[0.5,0.75,0.25,...]
N=33 t=12 marginals [0.5,0.5,0.406,0.406,0.4,0.4,0.4,0.4,0.4,0.4,0.4,0.5]
  best lsb/rev/higher/2 mismatch=0.2244 TV=0.678 p0=[0.5,0.5,0.375,0.1667,...]
```

The exact marginals are smooth (1/3, 0.4); the circuit p0 values are dyadic
(1/4,1/2,3/4). The mismatch is structural: the work state is a two-element dyadic
superposition, not the smooth orbit mixture. None of the 32 variants matches; the best
TV is 0.68. The semiclassical sampler remains unvalidated; the w=21-22 run is blocked by
the circuit derivation, not the tape. Checks 4/4. No jackpot.

## 6bx. The smooth marginals are the rank-r orbit mixture (E114)

E113 left the circuit p0 dyadic vs the smooth marginals. E114 measures the exact
post-bit work-state rank:

```text
N=21 t=10 bit=9 rank=5 marginal=0.5  circuit support=2
N=21 t=10 bit=8 rank=6 marginal=1/3  circuit support=2
N=33 t=12 bit=11 rank=9 marginal=0.5  circuit support=2
N=33 t=12 bit=10 rank=10 marginal=0.4 circuit support=2
```

The exact work state is the rank-r orbit mixture; the circuit's post-measurement state
is a pure two-element superposition, whose overlaps are dyadic. A pure two-element
state cannot produce the smooth orbit fractions. The work-state evolution that would
match the marginals is the rank-r orbit mixture itself, which needs r. The r-circularity
is the wall; the w=21-22 run is blocked by the work state, not the tape. Checks 4/4. No
jackpot.

## 6by. The semiclassical QFT from |1> works; the wall is the state size (E116)

E111 failed because of two implementation bugs: the control qubit was not reset to |0>
after each measurement, and the H after the reset had the wrong sign. E116 fixes both.
The corrected circuit matches qpe_distribution from the coherent |1> source, with no r
and no eigenphase c:

```text
validate N=15 a=2 w=4 t=8  TV=0.0014
validate N=21 a=2 w=5 t=10 TV=0.0162
validate N=33 a=2 w=6 t=12 TV=0.0221

source w=21 N=1943233 a=5 r=970154 t=42 M=4 hit=[0,1,2,3] factor=[1019,1907] tape=True state=2^22 fit=False 26.1s
source w=22 N=3573103 a=2 r=356932 t=44 M=4 hit=[0,1,2,3] factor=[1811,1973] tape=True state=2^23 fit=False 54.0s
```

The |1> source no longer needs the orbit length r or the eigenstate |u_c>. The
r-circularity of the phase source is broken. The wall is now the state 2^(w+1) = 2N
complex amplitudes: 2^22,2^23 at w=21,22 (4-8x the 2^20 tape), and 2^2049 at N=2048
bits (2^2029 times the tape). The algorithm is O(N log N) time and O(N) memory, which
does not beat E102's O(N) order search; the next target is a compressed representation
of the work state, not another convention.

E114's rank measurement is corrected here: the rank-r object is the work-register
marginal, not the sequential circuit's state. The sequential circuit carries the
control-work correlations through the resets and is exact without r. E113's dyadic p0
and E111's circuit-family verdict were artifacts of the same two bugs. Checks 5/5.

## 6bz. The state compresses to O(q); the observable is an Omega(r) sum (E117)

The E116 work state after q measurements is exactly a product in the eigenbasis:

```text
alpha(c) = prod_{j<q} (1 + (-1)^b_j exp(i theta_j) exp(2 pi i 2^(t-1-j) c / r))
```

E117 verifies it against the dense FFT (max error 8e-16 .. 2e-15) and confirms the
r-sum p0 (max error 4e-15 .. 7e-13). The state has an O(q) description. The observable
is the 0-th Fourier coefficient of a Riesz product, with M = r/gcd(2^(t-q),r) terms:

```text
N=21     r=6       peak_min_basis 4     final_support 6      final_sig 4  final_M 3
N=33     r=10      peak_min_basis 8     final_support 10     final_sig 8  final_M 5
N=100003 r=100002  peak_min_basis 2048  final_support 100002 final_sig 1  final_M 50001
```

The orbit support grows to r; the eigenbasis significant count falls to 1; the exact p0
still needs r/2 terms because the Dirichlet tails are polynomial, so truncation is not
exact. The best exact sparse basis peaks at 2048 for r=1e5, 7x w^2 and r/49, not
poly(w). The wall moves from the state to the observable: the subset-sum count of
+/- 2^(t-1-j) mod r. Checks 5/5. No jackpot.

## 6ca. The exact observable is Theta(r); the CRT factorization fails (E118)

E117 left the observable as an r-point subset-sum. E118 tests the factor-dependent hope:
the DP over Z/r factored over the prime powers, cost sum_i P_i^e_i. It does not. The
update T = I + (a/2)S + (conj(a)/2)S^-1 is not the tensor product of the component
operators; the per-component ratio product gives nan (the factor-2 component for even r)
or a finite wrong value (r=4165: 1.89). The exact DP is over all r residues:

```text
N=100003  r=100002  sum_p=2393  full_err 5.3e-15  crt_nan 65
N=99961   r=4165    sum_p=71    full_err 2.0e-15  crt_err 1.89
N=1943233 r=970154  sum_p=1464  full_err 5.3e-14  crt_nan 162  hit 4/4  factor [1019,1907]
N=3573103 r=356932  sum_p=231   full_err 2.4e-14  crt_nan 169  hit 4/4  factor [1811,1973]
```

The exact DP is O(t r); at r=970154 that is ~1.6e8 operations, one second. The CRT would
have been 663x cheaper but is invalid. The observable is Theta(r) for smooth and
non-smooth r alike, and it needs r; the dense E116 sampler is the only r-free route, at
O(N) memory. The r>1e5 recovery here is the dense route. Checks 5/5. No jackpot.

## 6cb. The orientation bit is information-absent; the quadrature channel orients (E119)

E119 tests the 50.14 re-encoding question. The public cosine oracle is exactly invariant
under d -> N-d, so the orientation bit has Bayes accuracy 1/2 for any function of the
public data, any lift, and any adaptive policy. Measured:

```text
n=8   N=256   llr_max 2.8e-12  even_sign 0.500  sine_sign 1.000  complex 1.000
n=10  N=1024  llr_max 1.2e-11  even_sign 0.495  sine_sign 1.000  complex 1.000
n=12  N=4096  llr_max 4.3e-11  even_sign 0.495  sine_sign 1.000  complex 1.000
even classifiers (linear/poly2/rff): 0.45-0.56
```

The orientation bit is information-absent, not merely non-separable: products of even
functions are even, so no re-encoding of the even data synthesizes the odd component.
The sine channel and the complex phase oracle orient exactly; they are new physical
observables, not re-encodings. E63/E64's poly(log N) recovery of the 50.14 fixed point
(up to reflection) stands; the reflection is the only part that needs the quadrature.
The AGENTS.md success criterion is therefore not met by any function of the even data,
and the failure for the orientation bit is stronger than 2^Omega(sqrt n). The r-free
sampler has the same shape: a poly(log N) exact sampler would compute the discrete log
(conditional proposition, Section 5 of the E119 report); E116-E118 are its numerical
evidence. Checks 6/6. No jackpot.

## 6cc. The in-lab phase processors read the quadrature; they do not supply it (E120)

**Record note.** The Phase 6 HOLO phase-cavity report
(`04_holo_phase_substrate/REPORT_HOLO_PHASE_SUBSTRATE.md`) already contains the
hardened homodyne version: fold 1.000, orientation FAIL_CHANCE at n=8..14, hidden
control 1.000. E120 is consistent with it and narrower; it is not a new crossing.

E120 tests the two in-lab phase processors on the 50.14 signal: the Exp 20.5 grating
(polar -> FFT -> peak) and the .holo phase-cavity eigenbasis (Hankel SVD -> dominant
singular vector spectrum).

```text
n=8   N=256   FFT complex exact 1.000 orient 1.000 | FFT even fold 1.000 orient 0.550
n=10  N=1024  FFT complex exact 1.000 orient 1.000 | FFT even fold 1.000 orient 0.510
n=12  N=4096  FFT complex exact 1.000 orient 1.000 | FFT even fold 1.000 orient 0.540
.holo SVD eigenmode, complex: exact 1.000 at all three
```

Both processors recover d exactly from the complex quadrature e^{2 pi i k d / N}; the
FFT orients at 1.000. On the even cosine the FFT recovers the fold min(d,N-d) exactly but
the orientation is at chance (0.51-0.55); the .holo eigenmode's fold recovery degrades
with N. This is a processor test, not a supply test: the complex input is computed from
d (E20's S2 smuggle), the even input is S5. The in-lab code reads the channel it is
given; it does not create the quadrature. The only legitimate cheap supply remains S3 (a
physical carrier correlated with d, not in the repo) or S6 (the sieve, 2^O(sqrt n)).
Checks 4/4. No jackpot.

## 6cd. The S6 sieve extension: no beat, and a b=2 label anomaly (E121)

E121 extends the 50.2d Kuperberg label sieve to n=36..62 and scans the b schedule.

```text
n=18..62, b=round(sqrt(n)): M=64..2048, log2M/n 0.333..0.177
fits: sqrt R2=0.979 (a=1.342), linear R2=0.963, log R2=0.983
b=2 label counts: M=128 at n=36, 48, 60
```

The standard schedule stays subexponential; over this range the log fit is as good as the
sqrt fit, the same degeneracy 50.2d recorded. The b=2 scan needs only M=128 at n=36..60,
which would beat 2^O(sqrt n) IF it were the quantum cost. It is not verified: the 50.2d
sieve is a label simulation and does not track the combination amplitudes, which can be
exponentially suppressed. The amplitude test is E122. The real-cosine pair-product
combination has SNR slope ~0.4-0.5 vs P, so its sample cost is the birthday 2^(n/2),
worse than the coset sieve, and its orientation is at chance (0.46-0.55). The S3 audit
finds no available physical quadrature source; the chiral PDN native run is unlaunched.
Checks 6/6. No jackpot.

## 6ce. The b=2 sieve amplitude is exponentially suppressed (E122)

E121's b=2 label count (M=128 at n=36,48,60) would beat 2^O(sqrt n) if the label count
were the quantum cost. E122 runs the same first-label rule with per-copy coefficients
and normalization, tracking the target label 2^(n-1):

```text
n=12..20, b=2, M=128: amp_p 1.27e-13 .. 6.41e-23, label_prod 1.000,
  label/amp 7.9e12 .. 1.6e22
n=16 M=128: b=2 2.64e-18, b=4 6.00e-09, b=7 2.03e-07 (b7/b2 = 7.7e10)
M-scaling n=16: b=2 2.68e-18 (128) -> 8.64e-25 (1024); b=7 ~1e-7
```

The b=2 amplitude is exponentially suppressed and worsens with more states; the standard
b is ten orders of magnitude larger at the same M. The label count is a combinatorial
proxy, not the amplitude probability. The 50.2d label M_needed and the E121 standard-b
extension carry the same caveat: the 2^{O(sqrt n)} rate remains the cited Kuperberg
result; the label simulation is not an amplitude verification. The b=2 anomaly is
closed. Checks 6/6. No jackpot.

## 6cf. The pairing rule is better but the label count is still not the amplitude (E123)

E123 tests the standard collimation pairing rule (partition the low-bit group into pairs,
keep one difference per pair) with per-copy coefficients and normalization:

```text
n=12 b=4: M=64 label 0.88 amp 3.66e-07 | M=128 label 1.00 amp 1.38e-07 | M=256 amp 4.85e-08
n=16 b=7: M=64 label 0.01 amp 0.00e+00 | M=128 label 0.60 amp 5.10e-08 | M=256 amp 2.89e-08
```

The pairing rule is far better than the first-label rule (n=16: 5.1e-8 vs 2.6e-18), but
at the label M_needed (50% production) the amplitude is still 1e-7..1e-14 and decreases
with M. The label count is the probability that the target label is present; the
amplitude is the post-selected transition probability. The cited Kuperberg 2^O(sqrt n)
remains the standard result and is not re-proven by this label simulation; the 50.2d and
E121 label M values are combinatorial proxies. Checks 14/14. No jackpot.

## 6cg. The physical S3 chiral PDN run is launched, and the public data cannot orient it (E124)

E121's audit listed the chiral PDN native run as unlaunched. It is launched: Ryzen 9
5900X, sender CPU 4, receiver CPU 5, 144 s, no privileged writes. E124 verifies all
three result files:

```text
native public n=8/10   AUC 0.620/0.571  null95 0.690/0.675  NO_CROSSING
native hidden          AUC 1.000        both n             HIDDEN_LIVE
candidate search public AUC 0.566/0.494 null95 0.570/0.573  NO_CROSSING
microstep public       AUC 0.505/0.518  null95 0.593/0.570  NOT_RESOLVED
fold magnitude exact 1.000 in every cell
```

The physical carrier is live (hidden 1.000); the public even data is at chance. This is
the physical form of E119's information-absence theorem. The Phenom-specific replication
is not the missing piece; the orientation is not in the public data. Checks 28/28. No
jackpot.

## 6ch. A new line: order finding from the computation's signature period (E125)

E125 opens a new observable line: the modular-exponentiation sequence v_x = a^x mod N has
period r; a physical power/timing trace of the multiplication loop inherits it. The
observable is the autocorrelation of a rich per-instruction signature (popcounts of v,
a*v, v*v, and the low bytes), with the shuffled trace as the null.

```text
six composite cases, r=100..900, L=4r:
  recovery 1.00 at sigma 0..2, null 0.00 in every case
exact: N=11009 a=2 r=900, recovered 900, pow=1
```

The scalar Hamming weight alone is not robust: its autocorrelation peaks at a near-2r
harmonic (1399=2r-1, 599=2r-1) for two cases even though its trace period is r. The rich
signature moves the maximum to r. The cost is O(r) samples, not poly(log N); the
birthday-collision variant (O(sqrt r)) is the next mathematical step, and the physical
timing trace on the local Ryzen is the next hardware step. Checks 5/5. No jackpot.

## 6ci. The birthday-collision readout works at O(sqrt r); the injectivity wall is real (E126)

E126 samples L=4 sqrt(r) positions, signatures S(a^x mod N), groups equal signatures, and
gcds the distances. The rich signature (three popcounts plus the low 16 bits) recovers r
at 1.00 for r=2096..67860 with the shuffled null at 0.00 and exact pow. The coarse
signature (three popcounts) has 10-45x fewer unique values and fails at 0.00.

```text
r=7770  L=353   rich rec 1.00  coarse 0.00
r=2096  L=183   rich rec 1.00  coarse 0.00
r=22692 L=603   rich rec 1.00  coarse 0.00
r=67860 L=1042  rich rec 1.00  coarse 0.00
```

A signature collision is a multiple of r only when the signature is injective on the
orbit; the birthday count r^2/M_s makes a compact signature non-injective for large r.
The rich signature stays injective to r~1e5; an injective signature needs Omega(r) values
in the worst case. The cost sqrt(r) matches the class-group/ECM scale; for RSA it is
2^1024, not poly(log N). Checks 6/6. No jackpot.

## 6cj. The full-v signature is injective and w bits; instruction timing is flat (E127)

E126's "injective signature needs Omega(r) values" is the image size, not the
description. The full value v=a^x mod N is injective on the orbit and only w bits, which
is poly(log N). The full-v birthday collision:

```text
N=47053  r=7770   L=353   recovery 1.00  null 0.00
N=67591  r=2096   L=183   recovery 1.00  null 0.00
N=136891 r=22692  L=603   recovery 1.00  null 0.00
N=272483 r=67860  L=1042  recovery 1.00  null 0.00
```

The signature size is not the wall; the O(sqrt r) birthday sample count is. The
physical rdtsc timing of (v*a)%N has F=2.20, one cluster at 3 SE, 85.5% of pairs within
the tolerance: no usable per-value signature. The earlier 32-value F=3.57 was a subset
fluke. Instruction timing cannot replace the full-v signature. Checks 7/7. No jackpot.

## 6ck. The structured multiplicative-orbit search beats the birthday asymptotically (E128)

E128 compares the full-v birthday collision (L=4 sqrt(r), exact pow, factor) with E48's
QS at 24-36 bits, three N per bit:

```text
bits=24  birthday 3/3 0.005 s | QS 3/3 0.007 s
bits=28  birthday 3/3 0.040 s | QS 3/3 2.782 s
bits=32  birthday 3/3 0.029 s | QS 0/3 3.234 s
bits=36  birthday 3/3 0.792 s | QS 3/3 3.582 s
```

The birthday is robust at toy scale; the QS is outside its validated 40-64 bit regime
there. The asymptotic answer is E48: QS 64-bit 9.6 s, GNFS-2048 2^117, versus the
birthday 2^(n/2). The structured search beats the birthday asymptotically, but it is
subexponential, not poly(log N). The physical power/rail would transmit a known pattern
and cannot reduce the sample count. Checks 5/5. No jackpot.

## 6cl. The group-algebra trace prefix is blind to large orders (E129)

The traces t_k = gcd(a^k-1,N) are the power sums of the multiplication-by-a permutation;
the period of the trace sequence is r. A poly(log N) prefix (K=256):

```text
small: r=12-30, period r, exact pow, null 0.00
large: r=42840-256536, first jump 340-504 > K, prefix all one, no candidate
```

The first jump is min(r_p,r_q), which can be ~sqrt(N); a poly(log N) prefix cannot see
it. The full trace sequence is the p-1/r-1 method (O(r) gcds); the best structured route
is QS/ECM/GNFS (E48/E95), subexponential. Checks 5/5. No jackpot.

## 6cm. The induced character gives the index, not the order (E130)

The multiplication-by-a permutation on (Z/N)^* has C=phi/r cycles of length r. The
induced permutation representation on the cosets has degree C, character chi(a)=C, and
kernel <a> of size r:

```text
N=77  r=30 C=2 kernel=30 chi=2 pow=True null=0.35
N=91  r=12 C=6 kernel=12 chi=6 pow=True null=0.35
N=119 r=24 C=4 kernel=24 chi=4 pow=True null=0.00
N=133 r=18 C=6 kernel=18 chi=6 pow=True null=0.40
```

The character is exact and gives C, not r. The order is r=phi/C; phi=(p-1)(q-1)
requires the factorization. The random-element null sits at the order-collision base
rate, not a signal. This is the character dual of E129's trace barrier. Checks 6/6. No
jackpot.

## 6cn. The character-order estimator works with poly(log r) samples; the table is the barrier (E131)

For a character chi of (Z/N)^*, ord(chi(a)) divides r, and the lcm over all characters
equals r. E131 builds the character table via the CRT:

```text
N=77  r=30 full=30 random(12)=1.00 jacobi=2 null=0.25
N=91  r=12 full=12 random(12)=1.00 jacobi=2 null=0.40
N=119 r=24 full=24 random(12)=0.98 jacobi=1 null=0.10
N=133 r=18 full=18 random(12)=1.00 jacobi=2 null=0.40
```

The full-table lcm is exact; K=12 random characters recover r at 0.98-1.00. The
Jacobi-only (quadratic) control gives at most 2, so the odd part of r is absent. The
barrier is the full character table: it needs the CRT/factorization. The number of
characters is poly(log r); the table is the wall. Checks 6/6. No jackpot.

## 6co. The bounded-order characters miss the large factor (E132)

A fixed-order character (quartic, cubic, ...) is poly via reciprocity but its order
divides the fixed k, so the lcm of orders <=B covers only the B-bounded part of r:

```text
N=371 q=53  r=156 small(12)=12 cofactor=13 pow(small)=False pow(r)=True
N=413 q=59  r=174 small(12)=6  cofactor=29 pow(small)=False pow(r)=True
N=581 q=83  r=246 small(12)=6  cofactor=41 pow(small)=False pow(r)=True
N=749 q=107 r=318 small(12)=6  cofactor=53 pow(small)=False pow(r)=True
```

The full-table lcm is r; the bounded-order part is 12 or 6; the large cofactors 13, 29,
41, 53 are missing, and pow(a,small,N) != 1. The large factor needs an order-Omega(r)
character, not poly-computable. The next route is the ECM/class-group baseline
(E95/E96/E97): subexponential/sqrt. Checks 6/6. No jackpot.

## 6cp. The bounded-character smooth part reduces to p-1; the ECM is the baseline (E133)

The character smooth part s (lcm of the orders <=B) is a divisor of r and a sub-exponent
of the p-1 method. A head-to-head at the same toy N:

```text
N=1003  r=232  s=8   char=17 p1=17 ecm=17  table=928
N=901   r=104  s=8   char=17 p1=17 ecm=17  table=832
N=1717  r=200  s=40  char=17 p1=17 ecm=17  table=1600
N=10403 r=5100 s=60  char=None p1=None ecm=103 table=10200
```

The character factors only when s covers r_p; that is the p-1 condition, and the p-1 with
M=lcm(1..B) is a multiple of s and succeeds on the same cases. The ECM finds a factor on
all cases, including (101,103) where both the character and p-1 fail. The character
table is O(N)=phi; the character route is a p-1 with a table overhead, not a new factor
algorithm. The null is at the base rate. Checks 6/6. No jackpot.

## 6cq. ECM and QS win at 40-48 bits; the class group is O(sqrt N) (E134)

Two semiprimes per size, exact factors, prime null:

```text
bits=40  ECM 0.09-0.24s | QS 0.01-0.71s | CG 2.29-2.92s
bits=44  ECM 0.02-0.07s | QS 0.08-0.28s | CG 10.8-18.2s
bits=48  ECM 0.02-0.06s | QS 0.41-2.52s | CG 52.5-58.1s
prime null: ECM None, QS None, CG None
slopes: ECM -0.254, QS 0.424, CG 0.552
```

The class group is 50x slower at 48 bits and follows the O(sqrt N) slope. The 2048-bit
extrapolations are ECM/QS 2^117 and class group 2^1024; none is poly(log N). The prime
null is clean. Checks 6/6. No jackpot.

## 6cr. The ECM/QS scaling at 52-56 bits remains subexponential (E135)

Two semiprimes per size, exact factors, 56-bit prime null:

```text
bits=52  ECM 0.019-0.044s | QS 0.498-7.159s
bits=56  ECM 0.020s      | QS 0.448-8.238s
prime null: ECM None, QS None
combined QS slope 0.298; ECM slope -0.153; class-group slope 0.556
class group capped; 52/56 extrapolation 240/960s
```

The ECM is the practical method at 52-56 bits; the QS is slower and noisy; the class
group is O(sqrt N) and capped. The 2048-bit extrapolations are ECM/QS 2^117 and class
group 2^1024. None approaches poly(log N). Checks 6/6. No jackpot.

## 6cs. The QS ledger reaches 64-72 bits; the reduction-period candidate is pre-registered (E136)

The QS at 64, 68, 72 bits with exact factors and a 72-bit prime null:

```text
bits=64 QS 3.47s | bits=68 QS 15.64s (second attempt) | bits=72 QS 21.04s
prime null: QS None 21.96s
QS slope 0.325; 80-bit cap 128s; NFS-2048 2^117
```

The 68-bit miss on the first N is the E48 QS's fixed scan/relation budget, not the
method. The ledger is complete from 40 to 72 bits. The new candidate E137 (small-modulus
reduction period route) is pre-registered with its predicted barrier: the lcm over small
p is the (B+1)-smooth part of r; the large factor needs p = 1 mod P. Checks 6/6. No
jackpot.

## 6ct. The reduction-period route captures only the smooth part; the large prime needs a companion (E137)

The reduced periods d_p = ord_p(a) over small p <= B=20, the captured part gcd(r,L), the
missing cofactor, and the progression companion:

```text
N=413   r=174  captured=6   cofactor=29  missing 29  pprog=59
N=901   r=104  captured=4   cofactor=26  missing 2,13 pprog=53
N=10403 r=5100 captured=60  cofactor=85  missing 5,17 pprog=103
positive control N=1147 r=180 captured=180 (all companions <= B)
null 0.0 on all three cases
```

The prereg's (B+1)-smooth equality is withdrawn in place: gcd(r,L) is only upper bounded
by the B-smooth part. A missing prime P needs a companion p = 1 mod P, at least P+1; with
P ~ N that is exponential in log N. The positive control N=1147 is fully captured only
because its prime powers have companions 5, 19, 11 <= B. The route is a smooth-part
sieve, not an order-finder. Checks 6/6. No jackpot.

## 6cu. The half-frequency fold-odd readout is still r-periodic; the fold is a value symmetry (E138)

The half-frequency cosine cos(pi d/N) is odd under the fold d -> N-d, unlike the even
cos(2 pi d/N). But it is still r-periodic, and its autocorrelation peaks at the same lag
r:

```text
N=413   r=174  even_C_r=0.750 half_C_r=0.750 half_peak=174 null=-0.025
N=901   r=104  even_C_r=0.750 half_C_r=0.750 half_peak=104 null=-0.025
N=1717  r=200  even_C_r=0.750 half_C_r=0.750 half_peak=200 null=-0.024
N=10403 r=5100 even_C_r=0.750 half_C_r=0.750 half_peak=5100 null=-0.001
```

The fold is a value symmetry, not a time shift; the bit is real but not order-bearing.
The prereg's DC-domination prediction is withdrawn in place (the complex DC ratio is
3.7-19.8, not uniformly >4; the real cosine splits into conjugate frequencies). The
orientation bit lives in the amplitude phase; a probability-only substrate cannot read
it, and a phase-resolving substrate is the open hardware question. Checks 6/6. No
jackpot.

## 6cv. The Ryzen Linux port is dead; the native Phenom is the carrier (E139)

The half-frequency fold-odd pattern cos(pi k d/N) and a same-OS even control were driven
on the local Ryzen timing carrier:

```text
recorded Windows hidden    AUC 1.000 / null95 0.676   HISTORICAL
Ryzen Linux even hidden    AUC 0.592 / null95 0.681   NOT LIVE
Ryzen Linux even n=10      AUC 0.627 / null95 0.692   NOT LIVE
Ryzen Linux search hidden  AUC 0.468 / null95 0.580   GATE NOT LIVE
half hidden control        AUC 0.615 / null95 0.685   NOT LIVE
half public cell           AUC 0.685 / null95 0.682   NO CROSSING
half candidate search      AUC 0.506 / null95 0.588   NO CROSSING
half search hidden control AUC 0.424 / null95 0.561   GATE NOT LIVE
```

The Ryzen Linux even hidden control is at chance, so the Ryzen Linux port of the timing
carrier is not live; the half-carrier null is confounded and the half-carrier question
is inconclusive on the Ryzen. The first reading "the half carrier is not live" is
withdrawn. The recorded Windows 1.000 is a historical artifact (MSVC .pdb; likely the
QEMU guest; not rerun), not a control. The native Phenom is the carrier. E152 ran a
Wine compatibility half control (even hidden 0.911/0.928, half hidden 0.965, candidate
hidden 0.938, public 0.600), but it is a compatibility footnote. E153 reran the half
hidden control natively on the Phenom: 0.611 / null 0.679, NOT LIVE; the candidate
hidden gate 0.406 / null 0.580, NOT LIVE. The bound half carrier is not established
natively; the public tape is null. Checks 6/6. No jackpot.

## 6cw. The Ryzen Linux port is not live even under FIFO; the native Phenom is the carrier (E140)

Real-time priority is available (rtprio 95, `chrt -f 50` exit 0), but the Linux even
hidden control stays at chance:

```text
recorded Windows hidden  AUC 1.000 / null95 0.676   HISTORICAL
RT Ryzen even hidden     AUC 0.634 / null95 0.677   NOT LIVE
RT Ryzen even hidden     AUC 0.598 / null95 0.696   NOT LIVE
RT Ryzen search hid.     AUC 0.541 / null95 0.563   GATE NOT LIVE
RT Ryzen search hid.     AUC 0.462 / null95 0.572   GATE NOT LIVE
```

Scheduling priority is not the cause on the Ryzen. The Ryzen Linux port is dead for
another reason (compiler/timing source, governor, allocator, or topology); the Phenom
Linux port is the native carrier. E152 ran a Wine compatibility half control (even
hidden 0.911/0.928, half hidden 0.965, candidate hidden 0.938, public 0.600), but it is
a compatibility footnote. E153 native half hidden 0.611 / null 0.679 is NOT LIVE; the
candidate hidden 0.406 / null 0.580 is NOT LIVE. The public tape is null. Checks 5/5.
No jackpot.

## 6cx. The SMT order-finder: the circuit is poly(w), the cost tracks the order (E141)

A bit-vector encoding of a^r = 1 mod N, with the exponent minimized:

```text
r <= 1740 (w=4..13)      exact in 0.01-10.3 s
r >= 1e5 (w=17..32)      unknown at the 10 s budget
w=31, r=31               exact in 0.78 s
wrong exponent r+1       unsat
non-subgroup target      unsat
```

The circuit is poly(w), but the solver's cost tracks the order r, not the bit length. The
large-order cases time out; the small-order large-w case is fast. This is a new family
(constraint solving) and it closes as a constraint-solving barrier, not a poly(log N)
route. Checks 6/6. No jackpot.

## 6cy. The learned order-finder memorizes, it does not generalize (E142)

A 17-256-14 MLP on the public bits of (N, a), split by N:

```text
true model  train_exact=1.000  test_exact=0.000  test_bit=0.696  min=0.000
null model  train_exact=1.000  test_exact=0.000  test_bit=0.674  min=0.000
labels exact 1035/1035; 220 train N, 56 held-out N
```

The model memorizes the training moduli perfectly and the shuffled labels just as well,
but on held-out N the exact match and the minimality rate are 0.000, and the bit accuracy
does not beat the null. The learned family is a memorization barrier, not a poly(log N)
route. Checks 6/6. No jackpot.


## 6cz. The Phenom dual-lane PDN sideband is live to the drive, not the orientation (E144)

The connected Phenom (AMD Phenom II X6 1090T, Debian 13) ran the fixed dual-lane PDN
harness: senders on CPUs 4/5, receiver on CPU 2, tone 200 Hz, n=8, 42 trials, seed 42.

```text
preflight  drive=0.146730 no_send=0.012358 ratio=11.9 live=YES
CSV means  no_sender=0.009040 public=0.148057 contrast=16.4x
public     n=42 mean=+0.000135 median=-0.000606 frac=0.429 AUC=0.465
hidden 2x  n=42 mean=+0.001232 median=+0.000926 frac=0.548 AUC=0.549
```

The PDN lock-in is live to the drive (11.9-16.4x over no-sender), but the candidate sign
is a common-mode load: the public orientation AUC is 0.465, and the true-candidate 2x
control is at chance (0.549). The sideband carries the drive, not the orientation at this
configuration. Checks 6/6. No jackpot.


## 6da. The Phenom 5x true-candidate drive is marginally live; the public stays null (E145)

Same Phenom harness and run, only the true-candidate amplification changes from 2x to 5x:

```text
preflight  drive=0.153563 no_send=0.014136 ratio=10.9 live=YES
CSV means  no_sender=0.009308 public=0.149082 contrast=16.0x
public     n=42 mean=-0.000039 median=-0.001082 frac=0.381 AUC=0.428
hidden 5x  n=42 mean=+0.003782 median=+0.002346 frac=0.690 AUC=0.658
E144 2x hidden AUC=0.549
```

The 5x drive raises the bound-orientation AUC by 0.109 over 2x, a marginal but above-chance
liveness: the detector can see a 5x bound load difference. The public orientation stays at
chance (0.428); the public tape does not bind the orientation. The wall is the tape's
information-absence, not only the readout. Checks 6/6. No jackpot.


## 6db. The Phenom 16x drive is live; the public tape stays null (E146)

The 16x true-candidate drive, above the harness's 5x clamp:

```text
preflight  drive=0.153756 no_send=0.012046 ratio=12.8 live=YES
CSV means  no_sender=0.009100 public=0.148878 contrast=16.4x
public     n=42 mean=-0.002198 median=-0.001737 frac=0.476 AUC=0.434
hidden 16x n=42 mean=+0.005188 median=+0.005756 frac=0.810 AUC=0.792
dose       2x=0.549  5x=0.658  16x=0.792
```

The detector is not the bottleneck: the 16x hidden control is live at 0.792 and the
dose-response is monotonic. The public orientation is at chance (0.434); the public even
tape carries no orientation. This is the physical confirmation of E119: the wall is the
tape, not the readout. This is an orientation bit, not an order; the exact order check is
the O(N) QPE (E116). Checks 6/6. No jackpot.


## 6dc. The Phenom half-frequency public tape is a null (E147)

The fold-odd half-frequency sign cos(pi*(c*k mod N)/N), driven as a 255/1 heavy-light
pattern on the live PDN:

```text
preflight  drive=0.146696 no_send=0.081749 ratio=1.8 live=YES
CSV means  no_sender=0.008230 half_public=0.149829 contrast=18.2x
public      n=42 mean=+0.000559 median=+0.000733 AUC=0.515
half_public n=42 mean=+0.001004 median=+0.001395 AUC=0.512
hidden 16x  n=42 mean=+0.003066 AUC=0.650
```

The half-frequency sign is a real value-level re-encoding, but it does not carry the
orientation: half-public 0.512, even public 0.515. The detector is live (18.2x; hidden
16x 0.650). This agrees with E138 (the half cosine is still r-periodic) and E119 (the
public even data is information-absent). The fold-odd value sign is not the quadrature
channel. Checks 6/6. No jackpot.


## 6dd. The scalar public-tape family is closed; E151 shows the phase live, E153 the native half is not (E148)

The scalar PDN readouts of the public tape, all on the Phenom:

```text
even 2x/5x/16x public   0.465 / 0.428 / 0.434   hidden 0.549 / 0.658 / 0.792
half-frequency          public 0.515  half 0.512  hidden 16x 0.650
lock-in phase           mean |dphi| 0.047 rad, concentration 0.998 (flat)
slot2 matrix            sender owns the phase; claim cap NOT d-recovery
```

The hidden controls are live; the public true-vs-false AUCs are at chance and the phase
is flat. The harness forces d0 < N/2, so the "orientation" label is the true-vs-false
candidate comparison, not a random hidden bit. The public even data is information-absent
(E119); no scalar value re-encoding or phase readout of the same tape creates the
quadrature. E151 later shows the phase channel live (near_pi 0.982/0.977/0.983, p ~1e-18,
sender-owned). E152's Wine compatibility lane showed the half hidden 0.965, but E153
reran it natively on the Phenom: 0.611 / null 0.679, NOT LIVE; candidate hidden 0.406 /
null 0.580, NOT LIVE. The public half is 0.600 (E152) and 0.512 (E147). The remaining
gap is the public binding and a native bound half carrier. The exact order/factor route
is the O(N) QPE (E116). Checks 6/6. No jackpot.


## 6de. The Phenom sine quadrature is a hint, below the crossing (E149)

The 50.14 imaginary channel sin(2 pi*(c*k mod N)/N), driven as a 255/1 heavy-light
pattern on the live PDN:

```text
preflight  drive=0.151816 no_send=0.015294 ratio=9.9 live=YES
CSV means  no_sender=0.007583 sine_public=0.147702 contrast=19.5x
public      n=42 mean=-0.001264 frac=0.619 AUC=0.519
sine_public n=42 mean=+0.001134 frac=0.548 AUC=0.561
hidden 16x  n=42 mean=+0.005765 AUC=0.768
toy order   3 mod 256: r=64 pow(3,64)=1 pow(3,32)=129
```

The sine quadrature is the closest value re-encoding yet (+0.042 over the even public),
but not significant (p=0.583, CI includes 0) and below the pre-registered 0.65 AUC / +0.05
crossing margin. The detector is live (19.5x; hidden 16x 0.768, p=0.003, effect 0.518). The exact toy order check passes; the sine bit is not an
order; the exact order route remains the O(N) QPE (E116). Checks 6/6. No jackpot.


## 6df. The phase-locked sine I/Q readout is flat (E150)

The E149 sine run's lock-in I/Q, phase-locked:

```text
public       mean_dphi=-0.0066  ci=[-0.0295,+0.0163]  p=0.6097  conc=0.9972
sine_public  mean_dphi=-0.0071  ci=[-0.0281,+0.0139]  p=0.5142  conc=0.9976
hidden 16x   mean_dphi=-0.0016  ci=[-0.0216,+0.0184]  p=0.8896  conc=0.9979
E149 magnitude: public 0.519 p=0.4643; sine 0.561 p=0.5832; hidden 0.768 p=0.0030
toy order 3 mod 256: r=64 pow=1 min=129
```

The phase difference is flat (~0.007 rad, CIs include 0, p 0.51-0.89, concentration
0.998). The 16x load is magnitude-only: hidden 0.768 with p=0.003, its phase p=0.89. The
sine magnitude hint is not significant and not a phase effect. The exact toy order passes;
the phase is not an order; the exact route is the O(N) QPE (E116). Checks 6/6. No jackpot.


## 6dg. The phase-encoded PDN drive is the first live phase channel (E151)

The true candidate is driven at square-wave phase 0, the false at phase pi:

```text
public       n=42 near_pi=+0.9820 frac=1.000 ci=[0.916,1.000] p=2.57e-18 mag_auc=0.497
hidden 16x   n=42 near_pi=+0.9767 frac=0.929 ci=[0.810,0.975] p=3.98e-18 mag_auc=0.684
sine_public  n=42 near_pi=+0.9834 frac=1.000 ci=[0.916,1.000] p=2.29e-18 mag_auc=0.492
toy order    3 mod 256: r=64 pow=1 min=129
```

The phase channel is live: the lock-in I/Q difference is near pi with concentration 0.98
and p ~1e-18. E150's flat phase was a zero-contrast drive artifact. But the phase is the
sender's label: the public magnitude AUC is 0.497 (chance) even while the phase is live;
the hidden 16x is 0.684. The phase difference is mode-independent. The public tape still
carries no hidden orientation; the claim cap "sender owns the drive phase" is confirmed.
The exact toy order passes; the phase is not an order; the exact route is the O(N) QPE
(E116). Checks 6/6. No jackpot.


## 6dh. E152 Wine compatibility half control; the native half is not live (E152/E153)

E152 is a Windows-target PE under Wine on the Ryzen. It is a compatibility lane, not a
native result. Under Wine the even hidden control is live (0.911/0.928), unlike the Ryzen
Linux port (E140 dead). The half carrier was then run under the same Wine lane:

```text
even Wine   hidden 0.911/0.928 (null 0.679/0.691)   LIVE
even Wine   public 0.596/0.613                       no crossing
half Wine   hidden 0.965 (null 0.683)               LIVE
half Wine   public 0.600 (null 0.679)               no crossing
half Wine   candidate search 0.520 (null 0.591)     no crossing
half Wine   candidate hidden 0.938 (null 0.570)     LIVE
fold 1.000, pins true/true
```

Under Wine the half hidden control is 0.965 and the candidate hidden 0.938, but E153
reran the same control natively on the Phenom: half hidden 0.611 / null 0.679 NOT LIVE,
candidate hidden 0.406 / null 0.580 NOT LIVE. The E152 0.965 does not reproduce
natively; it is a compatibility artifact. The native half carrier is not established.
The public half stays at chance (0.600; candidate 0.520) and E147 native half public is
0.512: the public tape has no orientation. The exact toy order passes (3 mod 256, r=64);
the half bit is not an order; the exact route is the O(N) QPE (E116). E152 6/6
compatibility checks; E153 3/6: C1/C5 liveness fail, and C3 fails the fixed 0.65
shuffle threshold while staying below its own null95 0.698. No jackpot.


## 6di. The analog cosine oracle at N=1024 (E154)

The E40 chain (EVO4 playback `hw:1,0` -> HDA line-in `hw:2,0`, 48 kHz) was run at
N=1024 with a 0.8 s tone per query and a 1.0 s capture. The tone is
`f_k = 500 + k*46.875 Hz`, k=1..256; the 500 Hz base is common-mode and cancels in the
reference subtraction.

```text
phase fit        d = 367.000   R2 = 1.00000   residual = 0.0102 rad
usable k         256/256, tone ratio 61-176
null (d=0)       d = 0.009
drift            max 0.0013 rad
ACZ              map 367, queries 3, pmax 0.9916
orientation      657 -> 367, queries 3
scan             367, queries 256
```

The analog cosine oracle scales to N=1024 and the ACZ recovers `d=367` in three queries
against a 256-query scan. The orientation secret `657` returns `367`, so the quadrature
is still absent. This is a calibration, not a `poly(log N)` or RSA result. The next step
is N=4096 or a reconfigurable source that removes the per-tone capture. Checks 11/11.
No jackpot.


## 6dj. The analog cosine oracle at N=4096 (E155)

The E40 chain was run at N=4096 with a 0.8 s tone per query and a 1.0 s capture. The
tone is `f_k = 500 + k*11.71875 Hz`, k=1..256; the 500 Hz base is common-mode and cancels
in the reference subtraction.

```text
phase fit        d = 1466.999   R2 = 1.00000   residual = 0.0098 rad
usable k         256/256, tone ratio 25-173
null (d=0)       d = -0.094
drift            max 0.0022 rad
ACZ              map 1467, queries 4, pmax 0.9979
orientation      2629 -> 1467, queries 4
scan             1467, queries 256
```

The analog cosine oracle scales to N=4096 and the ACZ recovers `d=1467` in four queries
against a 256-query scan. The orientation secret `2629` returns `1467`, so the quadrature
is still absent. This is a calibration, not a `poly(log N)` or RSA result. The next step
is a reconfigurable source or the state-scale QPE/Kitaev route. Checks 11/11. No jackpot.


## 6dk. The compressed orbit QPE at 2048 bits (E156)

A 2048-bit semiprime was generated with `p = q = 1 mod 1024`; the public base `a` was
chosen with order `r=64,256,1024`. The orbit `a^j mod N` has `r` distinct values, so the
QPE work register is `r`, not `N`. The control register is `M=2r`.

```text
r=64      orbit 64; tape 2048 cells; QPE M=128, state 8192 (14 bits)
          peak 2 -> 1/64; order 64; factor p; tape restored
r=256     orbit 256; tape 8192 cells; QPE M=512, state 131072 (18 bits)
          peak 128 -> 1/4; order 256; factor p; tape restored
r=1024    orbit 1024; tape 32768 cells; QPE M=2048, state 2097152 (22 bits)
          peak 512 -> 1/4; order 1024; factor p; tape restored
```

The QPE peak denominator divides `r`; the standard order check with `pow(a,d,N)==1`
recovers `r`. The reflected peak `M-y` has the same denominator, so the order route is
fold-invariant. The orbit tape restores bit-exactly. The random-base null has orbit
`lambda` of 2038 bits, so the compression is conditional on the small order. This is a
conditional break, not a general RSA break. Checks 24/24. No jackpot.


## 6dl. The blind control-size and phase-source sampling null (E157)

E156 used the known `r` as the continued-fraction bound. E157 removes it: the recovery
uses `limit_denominator(M)` for a control prefix of size `M`, or `limit_denominator(K)`
for a control sample of size `K`, followed by minimal-order reduction.

```text
r=64      M<64 FAIL, M>=64 PASS; K<64 0/20, K>=64 20/20
r=256     M<256 FAIL, M>=256 PASS; K<256 0/20, K>=256 20/20
r=1024    M<1024 FAIL, M>=1024 PASS; K<1024 0/20, K>=1024 20/20
E156      M=2r PASS for all three
null      lambda 2038 bits; the required control/sample is ~2^2038
```

The phase source is not compressible below the order with the blind bound. The
small-order state cap is `2^22`; the random-base null is exponential. Checks 19/19.
No jackpot.


## 6dm. The fixed-budget random-base phase-source probe (E158)

The E85 recursive power state `1/sqrt(2^T) sum_x |x>|a^x mod N>` was run on the E156
2048-bit semiprime with the random base `a=2`, `T=18,20,22`. The blind recovery uses
`limit_denominator(2^T)` and minimal-order reduction.

```text
E156 full orbit      M=2048, frac=1/32, rhat=1024, p=0.0010    PASS
Kitaev control       c=3, T=22, x=256, order=1024              PASS (phase supplied)
random a=2 T=18      frac=1/262144, rhat=None                  FAIL
random a=2 T=20      frac=1048415/1048576, rhat=None           FAIL
random a=2 T=22      frac=2476983/4194304, rhat=None           FAIL
```

The fixed-budget public state covers only `2^T` powers of an orbit whose period divides
`lambda ~ 2^2038`; the FFT has no order peak. The E156 full orbit passes because `r` is
small and fully prepared; the Kitaev control passes only because `c/r` is supplied.
The random-base `2^2038` phase source is not prepared. Checks 12/12. No jackpot.


## 6dn. The native arithmetic phase-drive probe on the E151 channel (E159)

The E151-derived harness was run on the Phenom at n=8: sender core 4, receiver core 2,
200 Hz square wave. The amplitude pattern is the same in all three modes; only the
phase differs.

```text
mode          n    R       cstd     mean_diff   mag
arith_small  42   0.9920   0.1265   -1.3727     0.0552
arith_large  42   0.9904   0.1391   -1.4327     0.0594
phase_null   42   0.9920   0.1264   -1.3949     0.0572
```

`arith_small` is a=15, order 16; `arith_large` is a=3, order 64; the null is a uniform
random phase. The preflight is live at 2.2. All three modes track the sender phase with
`R ~ 0.99`; the arithmetic target and the random null are indistinguishable. The E151
channel is a phase transmitter, not an arithmetic phase source. The E156 full-orbit
control is software; the hardware probe does not bind it. Checks 10/10. No jackpot.


## 6do. The carrier-state arithmetic phase source (E160)

E159 showed the native drive phase is sender-owned. E160 moves the public arithmetic
phase into the carrier state: the E85 state
`1/sqrt(2^T) sum_x e^(2*pi*i*(a^x mod N)/N)|x>` for the small-order base and the random
base `a=2`, against a random-phase null and the E156 full-orbit control.

```text
E156 full orbit      M=2048, frac=1/32, rhat=1024, p_top=0.000977    PASS

T=20
  small arith        p_top=0.00716024  frac=39/256          rhat=1024
  small null         p_top=1.546e-05   (median of 5)
  random arith       p_top=1.51271e-05 frac=1048415/1048576 rhat=None
  random null        p_top=1.39459e-05 (median of 5)

T=22
  small arith        p_top=0.00716024  frac=39/256          rhat=1024
  small null         p_top=3.77201e-06 (median of 5)
  random arith       p_top=3.91624e-06 frac=2476983/4194304 rhat=None
  random null        p_top=3.87221e-06 (median of 5)
```

The small-order carrier-state arithmetic phase concentrates; the random-base arithmetic
state matches the random-phase null. The order check alone is confounded when `2^T` is
a multiple of `r`; the peak concentration is the discriminator. Checks 18/18. No
jackpot.


## 6dp. The parity-phase carrier state (E161)

E160 used the E85 continuous value phase. E161 uses the public parity of the binary
representation of `a^x mod N`:

```text
1/sqrt(2^T) sum_x (-1)^popcount(a^x mod N) |x>
```

```text
E156 control      M=2048, frac=1/32, rhat=1024, p_top=0.000977    PASS

T=20
  small parity    p_top=0.00612512  frac=139/256          rhat=1024
  small null      p_top=1.546e-05
  random parity   p_top=3.33108e-05 frac=508301/524288    rhat=None
  random null     p_top=1.39459e-05

T=22
  small parity    p_top=0.00612512  frac=117/256          rhat=1024
  small null      p_top=3.77201e-06
  random parity   p_top=8.21527e-06 frac=16489/2097152    rhat=None
  random null     p_top=3.87221e-06
```

The parity phase is independent of the value phase (circular overlap 0.0305). It
concentrates for the small-order orbit; the random-base parity state is only 2.1-2.4x
its null, not concentrated, and does not recover an order. The E156 control passes.
Checks 17/17. No jackpot.


## 6dq. The modular inverse relation state (E162)

E162 uses the public inverse relation `(x, a^x, a^{-x})` with `a^x * a^{-x} = 1 mod N`.
Two phases are tested: the inverse sum `2*pi*(a^x + a^{-x})/N` and the inverse bit
`[a^x > a^{-x}]`.

```text
E156 control      M=2048, frac=1/32, rhat=1024, p_top=0.000977    PASS

T=20, M=1048576
  small invsum    p_top=0.0058305   frac=121/512            rhat=1024
  small invbit    p_top=0.0119922   frac=481/1024           rhat=1024
  small null      p_top=1.39338e-05
  random invsum   p_top=1.181e-05   frac=26965/524288       rhat=None
  random invbit   p_top=2.29158e-05 frac=32767/32768        rhat=None
  random null     p_top=1.39338e-05
```

The small-order inverse-sum/bit concentrate (418x/861x the null); the random-base
inverse-sum is at the null, and the inverse-bit is 1.64x the null but not concentrated
and recovers no order. The inverse relation is independent of the value phase (overlap
0.010958). Checks 14/14. No jackpot.


## 6dr. The fold/coset relation state (E163)

E163 uses the public fold/coset relation `{a^x, N-a^x}`: the fold-even phase
`2*pi*min(a^x, N-a^x)/N` and the fold-bit phase `[a^x > N-a^x]`.

```text
E156 control      M=2048, frac=1/32, rhat=1024, p_top=0.000977    PASS

T=20, M=1048576
  small foldeven  p_top=0.00481788  frac=425/512            rhat=1024
  small foldbit   p_top=0.00653379  frac=357/1024           rhat=1024
  small null      p_top=1.34504e-05
  random foldeven p_top=1.45476e-05 frac=61/1048576         rhat=None
  random foldbit  p_top=1.43726e-05 frac=1048443/1048576    rhat=None
  random null     p_top=1.34504e-05
```

The small-order fold-even/bit concentrate (358x/486x the null); the random-base fold
states are at the null (1.08x/1.07x) and recover no order. The fold-even is distinct
from the value phase (overlap 0.4847). With E160-E163, the four independent orbit-state
invariants all concentrate only for the small-order orbit. The invariant family is
closed for the random base. Checks 12/12. No jackpot.


## 6ds. The pattern-rotation hardware carrier (E164)

E159 showed the E151 channel follows the sender's drive phase. E164 fixes the drive gate
at 0 and rotates the operand pattern by the public arithmetic value. If the pattern is a
phase source, the receiver should track the rotation.

```text
preflight drive/no_sender 4.2, live=YES

mode        n    R       cstd     mean_diff   mag
pat_small  42   0.0338   2.6034   +1.8306     0.0639
pat_large  42   0.0587   2.3817   +0.2181     0.0561
pat_null   42   0.1191   2.0627   +2.4908     0.0589
```

The pattern rotation is not tracked; the measured phase stays near the channel offset
while the rotation varies. The small-order pattern control fails too. The E151 channel
follows the gate, not the operand pattern. The pattern carrier is dead. Checks 8/8. No
jackpot.


## 6dt. The cache/address arithmetic pattern (E165)

E165 uses the 5.10D cache/address topology carrier with a public 64-bit exponent orbit
`a^j mod (2^61-1)` and a random-address null.

```text
none               266.4576
compute            266.4588
same_address       411.4106
different_address  298.6840
random_address     322.0326
arith_address      266.8403
arith_null         295.6883

arith - null       -28.8480
permutation p      4.99975e-05
pairs              72
positive           0
sign fraction      0.000
```

The 5.10D same-address control is live (411.41 vs 322.03). The arithmetic pattern is
reproducibly **below** the random null and at the no-aggressor/compute floor (266.84 vs
266.46). It is a layout/avoidance artifact, not a timing phase above the null. The
positive requirement fails: 3/6 checks pass. The E156 control is software; the hardware
address pattern does not bind it. No jackpot.


## 6du. Audio as the catalytic tape (E166)

The audio chain was used as a phase tape: 8 stereo 1 kHz cells, ch0 data phase, ch1
phase-0 reference, zero-tape calibration. The zero tape is live, but the naive read is
not stable.

```text
zero tape live=True mean_amp=468177.146

mode     read_err   restore_err
small    2.8143     0.3176
large    2.4394     0.3082
null     3.1052     0.4018
```

The read error is 2.4-3.1 rad, not <0.2; the restoration residual is 0.31-0.40 rad,
not <0.2. The inverse tape cancels the distorted mapping, not the data. The audio
carrier is live, but the phase tape is not established. Checks 2/9. No jackpot.


## 6dv. The dual-reference audio tape (E167)

Each cell is `ref0, data, ref1` (3 x 0.05 s) on a continuous 1 kHz carrier; ch0 data,
ch1 phase-0 pilot. The two refs measure the drift inside the capture; the data phase is
interpolated at the cell midpoint.

```text
zero tape live=True mean_amp=1446.499

mode     read_err   restore_err
small    1.6424     0.2463
large    2.9273     0.1611
null     2.6117     0.5038
```

The dual references improve one residual (large 0.161), but the read errors are
1.6-2.9 rad, far above 0.2. The drift is not a linear ramp the two refs can
interpolate. The audio tape is not established. Checks 3/9. No jackpot.


## 6dw. The long-cell audio tape (E168a)

E168a lowers the carrier to 500 Hz and lengthens the cell to 0.40 s with a 0.20 s read
window.

```text
zero tape live=True mean_amp=1366117.825

mode     read_err   restore_err
small    1.0188     0.0905
large    1.3629     0.2872
null     1.8653     0.0483
```

The small/null residuals pass, but the read errors are 1.0-1.9 rad, not <0.2. The
longer cell improves the residual, not the absolute read. The FM sideband test E168b is
blocked by the read gate. Checks 4/9. No jackpot.


## 6dx. The time-reversed audio tape (E168b)

E168b reads each 500 Hz long-cell tape forward and time-reversed and circularly
averages the cell phases.

```text
zero live=True amp=1371263.3

mode     read_err   restore_err
small    2.0161     0.1185
large    2.0974     0.0396
null     2.4627     0.1145
```

The residual passes (0.04-0.12), but the absolute read errors are 2.0-2.5 rad. Time
reversal cancels a time-antisymmetric residual, not the distorted read mapping. The FM
sideband test remains blocked. Checks 5/9. No jackpot.


## 6dy. The single-tone-per-capture audio tape (E169)

E169 uses one stereo 500 Hz tone per cell: ch0 data phase, ch1 phase-0 reference in the
same 0.4 s window. The zero tone calibrates the channel; the inverse tone is the
uncompute.

```text
zero live=True

mode     read_err   restore_err
small    0.0691     0.0316
large    0.0693     0.0188
null     0.0609     0.0447
```

The flat-read gate passes: all read errors are 0.06-0.07 rad and all residuals are
0.02-0.04 rad. The sequential tape was the wrong readout, not the audio carrier. The
two-level FM sideband test can now run. Checks 9/9. No jackpot.


## 6dz. The two-level FM sideband tape (E170)

E170 nests one level on the E169 flat read: 500 Hz carrier, 25 Hz phase modulation,
`beta=1`, sidebands at 475/525 Hz. The sideband pair reads the data phase modulo pi.

```text
zero FM tone live=True

mode     read_err   restore_err
small    0.0852     0.1044
large    0.0354     0.0249
null     0.0446     0.0382
```

The folded small-order, random-base, and random null patterns all pass the 0.2 rad
gate. The sideband pair reads the phase; the pi fold is the two-level invariant. The
carrier is faithful; the pattern is supplied, not computed. Checks 9/9. No jackpot.


## 6ea. The depth-2 public phase (E172)

E172 nests the second sideband pair on the E169 flat read: 500 Hz carrier, 25 Hz
modulation, `beta=1`, second pair 450/550, on a 2048-bit semiprime with the E156
small-order base and a 2047-bit random base.

```text
mode     read_err   restore_err
small    3.1193     0.0595
random   0.0245     1.4812
null     0.0829     0.0920
```

The small row is correct on 7/8 cells; cell 5 sits at `+pi`, a representative flip.
The random row is correct on 7/8 inverse cells; cell 3 is one inverse outlier at
1.48 rad. The preregistered metric compared raw representatives, so the pass/fail is
representative-sensitive. The second pair is also redundant for a mod-pi phase:
`2*phi mod pi` is a function of `phi mod pi`. Checks 8/11. No jackpot.

## 6eb. The symmetric pair folds the phase (E173)

E173 uses the third pair 425/575 at `beta=2.5` and attempts to see the fold.

```text
mode     read_err   restore_err
small    0.0586     0.0861
random   0.0493     0.0167
null     0.0596     0.0168

fold     blind     flip_err
0.3      0.0203    3.0601
0.8      0.0676    3.0385
1.3      0.0788    0.0653
1.9      0.1012    3.1320
```

The public rows read and restore below 0.2 rad on the half circle, and the first pair
is blind to the fold. The third-pair flip test fails because the symmetric difference
`(arg(ch0,+n) - arg(ch0,-n))/2` returns `n*phi mod pi`: the fold is discarded at the
reference stage, so no sideband order can recover it through that estimator. The data
is consistent with `3*phi mod pi`. Checks 13/14. No jackpot.

## 6ec. The odd harmonic selects the fold (E174)

E174 reads a single positive sideband per channel: `r_n = arg(ch0,+n) - arg(ch1,+n)`.
That cancels the start time and the channel phase without folding. It uses the same
2048-bit bases and the four fold pairs.

```text
mode     read_err   restore_err
small    0.0654     0.0257
random   0.0565     0.0542
null     0.0490     0.0197

fold    delta1    delta2    delta3
0.3     3.124     0.016     3.024
0.8     3.030     0.030     3.115
1.3     3.018     0.074     3.137
1.9     3.054    -0.028    -3.056
```

The public rows read at 0.049-0.065 rad and restore at 0.020-0.054 rad. The harmonic
ladder `r_n = n*r_1` holds at 0.141 rad for n=2 and 0.265 rad for n=3; the n=3 check is
the one failure, a consistency check on the weakest harmonic. The fold parity is clean:
n=1 flips by `pi` (0.123), n=2 does not (0.074), n=3 flips by `pi` (0.118). The even
harmonic is blind to the antipodal bit; the odd harmonics carry it. That is the wall
map measured on the audio carrier. The pattern is supplied, not computed. Checks 15/16.
No jackpot.


## 6ed. The clocked small-N modular cell (E175)

E175 specifies the smallest cell that advances `x -> a*x mod N` in the carrier: a state
register, a ROM multiplication table, a clock, and a DAC. It simulates the cell and its
readout before any parts are bought.

```text
N=15  a=2  orbit 1,2,4,8                            period 4
N=35  a=2  orbit 1,2,4,8,16,32,29,23,11,22,9,18    period 12
readout     both periods recovered exactly at 12-bit / 0.2 percent noise
null        0/200 false positives at periods 4/12
```

The next state is the ROM image of the current state; there is no sender phase label.
The design passes 9/9. The external build is specified in
`goals/CELL_SPEC_SMALL_N_MODULAR.md` as an optional carrier probe; it is not the
programme. The cell is small (group order 12) and does not scale to RSA. No jackpot.


## 6ee. The tape capacity wall (E176)

E176 writes the orbit to a dirty tape and reads the period by first repeat. It writes
two cycles so the readout has a repeat to find.

```text
r=64     4096 cells    period 64
r=256    16384 cells   period 256
r=1024   65536 cells   period 1024
random   cells_bits 2044 vs 2^20   gap 2024 bits
null     65536 cells   no period
```

The small-order orbit fits and reads; the tape restores in every case. The random-base
orbit is `2^2044` cells against the `2^20` cap, a 2024-bit gap: the random base is
capacity-blocked, not readout-blocked. The next probe is the lattice/dihedral wall, not
a larger tape. Checks 18/18. No jackpot.


## 6ef. The tape-native dihedral coset (E177)

E177 carries the dihedral coset samples and the candidate log-likelihood scores on the
catalytic tape, with a random-coset null.

```text
N=64; 200 trials; tape 96 cells
single-coset coherence  0.0057
T=1    recovery 0.020   null 0.010
T=16   recovery 0.915
T=32   recovery 0.995   null 0.010
tape true/null read and restore
```

One coset is at chance; the slope is information-cheap; the random-coset null is at
chance; the tape restores. The closed loop does not expose the reflection from one
coset. It confirms the wall: the information is in the collection, and recovery is an
`O(N*T)` search. Checks 10/10. No jackpot.


## 6eg. The dihedral budget wall (E178)

E178 carries the dihedral coset samples and the candidate score tape for the full N
search and for a poly(n) budget.

```text
N=64   full 1.000  budget 0.305  2B/N 0.375  null 0.030
N=128  full 1.000  budget 0.225  2B/N 0.219  null 0.005
N=256  full 1.000  budget 0.125  2B/N 0.125  null 0.015
tape full/budget/null read and restore
```

The full search recovers; the poly budget fails as `~2B/N` and falls with N; the null is
at chance; the tape restores. The wall is compute, not information. Checks 11/11. No
jackpot.


## 6eh. The relaxation representation bound (E179)

E179 carries a replicator/softmax relaxation over the N candidates on the tape.

```text
N=64/128/256   full 1.000   relax 1.000   null 0.020/0.020/0.010
tape true/null read and restore
n=21 state     2^23 cells vs 2^20 cap
```

The relaxation matches the full search at small N and the null is at chance; the tape
restores. But the state is `2N` cells, linear in N. For the dihedral HSP `N=2^n`, `n=21`
needs `2^23` cells against the `2^20` cap. The relaxation is a different `O(N)` readout,
not a `poly(log N)` access model. The wall is the candidate dimension. Checks 11/11. No
jackpot.


## 6ei. The 50.14 fixed-point map on the tape (E180)

E180 carries the public 50.14 map `f(x) = x` if the verifier accepts, else `x+1 mod N`.

```text
N=256/512/1024   accept 1.000   found 0.990/1.000/1.000
median steps      61/116/274     fraction 0.238/0.228/0.267
tape true/null    read and restore; 433 cells; one x cell
```

The map is public and scalar; the fixed point is the true slope. The tape carries it in
O(1) state and restores, but the forward scan is O(N) steps and grows with N. The wall is
the forward time/substrate, not the N-candidate representation. The tape-native 50.14
route is closed; the crossing needs a reversible/CTC substrate. Checks 11/11. No jackpot.


## 6ej. The tape inside QEMU (E181)

E181 runs the tape and the 50.14 map inside a QEMU guest: the tape is a `uint64_t` array
in guest RAM, the map runs on the guest CPU, and SHA-256 checks the restoration.

```text
true256    97    96 steps   385 cells
true512   211   210 steps   433 cells
true1024  377   376 steps   481 cells
null512   179   178 steps   target 211, not hit
```

The fixed point is the true slope; the tape restores; the null is not the target. The
forward scan is O(N) and grows with N. QEMU is the virtual substrate; no external device
is required. The wall is the forward time, not a missing machine. Checks 10/10. No
jackpot.


## 6ek. The qemu_phase_tape device (E182)

E182 builds a QEMU 10.2.4 PCI device with N phase/pi cells and N public scores.

```text
true256    97    97 steps   phase 1627389952
true512   211   211 steps   phase 1769996288
true1024  377   377 steps   phase 1581252608
null512   179   179 steps   target 211, not hit
```

The device scans the tape, returns the fixed point and its Q32 phase, and hashes the tape
before and after. The SHA-256 is equal; RESTORE clears. The wall is still the O(N) scan.
The next device adds the coupling matrix and the entropic source. Checks 24/24. No
jackpot.


## 6el. The coupled phase/EBM relaxation (E183)

E183 adds a public coupling matrix and a deterministic entropic source to
`qemu_phase_tape`.

```text
full scan      13; null scan 29
ring           51   hit
random J       13   hit (the null does not kill)
null scores    35   not the target
```

The ring and the random coupling both recover the target pair `{13,51}`; the random
coupling changes the representative, not the pair. The null-score table does not hit. The
bias dominates; the coupling is not the carrier. The SHA-256 tape is unchanged; RESTORE
clears. Checks 12/12. The SOTA note maps this to the TSU/EBM; the next device weakens the
bias. No jackpot.


## 6em. The weak-bias EBM (E184)

E184 zeroes the bias and puts the public Hebbian sign coupling in J. A Gibbs EBM samples
the phase/pi cells; the readout is the sampled sign pattern's overlap with the public
signs.

```text
public overlaps  1.0 x 8   mean 1.000
random overlaps  mean 0.180 (max 0.344)
```

The public J carries the pattern exactly; the random J null fails. SHA-256 unchanged;
RESTORE clears. The coupling is the carrier. The state is `O(N^2)`, so the public problem
scales in the coupling, not in the bias. Checks 11/11. No jackpot.


## 6en. The computational-memory EBM tape (E185)

E185 widens the phase/EBM device to an 8 MiB BAR and scales the public Hebbian coupling
from N=64 to N=1024.

```text
N      J        public  random
64     4 KiB    1.000   0.160
128    16 KiB   1.000   0.066
256    64 KiB   1.000   0.043
512    256 KiB  1.000   0.038
1024   1 MiB    1.000   0.035
```

The public J recovers the public sign pattern at every N; the random J null fails. SHA-256
unchanged; RESTORE clears. The coupling representation is O(N^2): N=2048 is 4 MiB and fits,
N=4096 is 16 MiB and exceeds the BAR. Checks 32/32. The first run aliased the phase region
onto the score tail; the fix moves phases to 0x3000 and J to 0x8000. No jackpot.


## 6eo. The factored and sparse coupling (E186)

The public Hebbian coupling is rank 1: `J = a a^T`. E186 carries it as the factor `a` in
mode 3 and as a c-edge sparse list in mode 4.

```text
N      factor   sparse c=4   public factor   public sparse   random sparse
64     64 B     1 KiB        1.000           1.000           0.094
128    128 B    2 KiB        1.000           0.996           0.059
256    256 B    4 KiB        1.000           1.000           0.057
512    512 B    8 KiB        1.000           0.998           0.012
1024   1 KiB    16 KiB       1.000           1.000           0.047
2048   2 KiB    32 KiB       1.000           0.999           0.026
```

The factor recovers the public pattern at 1.000 to N=2048; the c=4 sparse list stays at
0.996-1.000; the random sparse null fails; SHA-256 unchanged; RESTORE clears. At N=2048
the factor is 2048x and the c=4 list 128x smaller than the 4 MiB dense matrix. The O(N^2)
wall was a materialization artifact, not an information wall. The factor and the edge list
carry the public sign vector only; no hidden order. Checks 155/155. No jackpot.


## 6ep. The hidden-factor label test (E187)

E187 puts an explicit factor on the tape and runs the paired `d` vs `N-d` label test.

```text
N      public table   public step   random   oracle
64       0.50           0.50        0.50     1.00
128      0.50           0.50        0.50     1.00
256      0.50           0.50        0.50     1.00
512      0.50           0.50        0.50     1.00
```

The `d` and `N-d` tables are bit-identical. The scan returns `d` for both. Every public
factor is the same vector for both orientations; the scan-step factor has the oracle's
margin (1.188 at N=64) but 0.50 accuracy, because it applies the same step to both. The
conditional oracle selection reaches 1.00. The margin is not the label; the selection is.
The remaining wall is the public/hidden information boundary. Checks 44/44. No jackpot.


## 6eq. The phase-winding re-encoding (E188)

E188 adds mode 6, a signed-winding readout, and tests the phase ramp
`phi_k = 2 pi d k / N`.

```text
N      oracle W    scan W   even W   sign W   alg W   random W   oracle   public
64     +13/-13      +13       0      -14      +7      -1         1.00     0.50
128    +29/-29      +29       0      -38      +7      -5         1.00     0.50
256    +57/-57      +57       0      -67      +7      -1         1.00     0.50
512    +113/-113    +113      0     -133      +7     +12         1.00     0.50
```

The oracle ramp labels both orientations; the public scan phase is bit-identical to the
oracle-`d` ramp but is applied to both labels, so it stays at 0.50. The public even phase has
zero winding; the sign and algebraic phases have fixed public windings. The wall is the
preparation of the sign, not the readout. Checks 56/56. No jackpot.


## 6er. The public-preparation information absence (E189)

E189 tests the E68b algebraic map and every public preparation on mode 6, then states the
invariance proof.

```text
E68b     N=15/21/35/77: r=4/6/12/30 recovered; map winding 0
dihedral N=64..512:
         alg_map -4, alg_ramp +3, order_ramp +4, scan +d, even 0, sign fixed
         every public preparation 0.50; oracle selection 1.00
```

The public data is invariant under `d <-> N-d`; every public preparation is a function of
it, so the device output is identical for both orientations and the paired accuracy is
exactly 0.50. The oracle `+d/-d` is not invariant and scores 1.00. The missing resource is
the orientation bit. Checks 76/76. No jackpot.


## 6es. The secret phase oracle and the closure (E190)

E190 adds mode 7: the device prepares the ramp internally from a secret register.

```text
N      secret d W   secret N-d W   oracle   public
64       +13          -13          1.00     0.50
128      +29          -29          1.00     0.50
256      +57          -57          1.00     0.50
512      +113         -113         1.00     0.50
```

The device's internal phases match the ramp; the score region is zero for the secret cases;
the digest covers zero scores + secret + phases. Given the secret, the oracle labels both
orientations; every public preparation stays at 0.50. The secret is the hidden order; no
public channel supplies it (E189). The line is closed at the information boundary. Checks
52/52. No jackpot.


## 6et. The 50.14 fixed-point signed-ramp no-go (E191)

E191 runs the 50.14 forward and backward fixed-point scans and the secret oracle.

```text
N      forward fixed   forward W   backward fixed   original   backward W
64       13             +13          12               51         -13
128      29             +29          28               99         -29
256      57             +57          56              199         -57
512     113            +113         112              399        -113
```

A forward scan returns `d` with the `+d` ramp; a backward scan returns `N-d` with the `-d`
ramp. The construction can produce either ramp by choosing the direction, but the direction
is a public convention. Each fixed direction and the random direction score 0.50 on the
paired orientation; the secret oracle scores 1.00. The construction returns the unordered
pair, not the orientation. The line is closed at the information boundary. Checks 55/55. No
jackpot.


## 6eu. The closure theorem and the only escape (E192)

E192 audits the recorded E187-E191 evidence as a model, not a new device mode.

```text
public channels   88 recorded accuracies, all 0.50
secret channels    8 recorded accuracies, all 1.00
device modes       0 scan, 1 relax, 2 gibbs, 3 factored, 4 sparse, 5 factor,
                   6 winding: public 0.50; 7 secret: 1.00
```

The theorem: every public preparation is a function of the even table `P`; `sigma: d <-> N-d`
leaves `P` invariant; the deterministic readout is invariant; the paired accuracy is 1/2.
The only 1.00 channel reads the secret `S`. The public-table/QEMU-secret model is closed.
The only escape is a non-public phase oracle, which the QEMU stack does not have. Checks
13/13. No jackpot.


## 6ev. The Phenom secret source (E193)

E193 ran the native capture with both orientations and isolated the amplitude marker.

```text
capture              mode              combined   pos     neg     near_pi
phase-difference     hidden_positive    0.452    0.765   0.240   0.976
same-phase 16x sat   hidden_amp         0.500    0.760   0.118   0.000
same-phase 16x lin   hidden_amp         0.524    0.520   0.529   0.000
same-phase 5x lin    hidden_amp5        0.548    0.625   0.444   0.024
same-phase 2x lin    hidden_amp2x       0.476    0.591   0.350   0.000
public phase         public             0.452    0.500   0.357   0.905
```

The native amplitude is at chance; the phase is the sender's label at 0.98. The E151 0.684
was the phase/candidate-order confound. The QEMU hybrid gives native 0.571, oracle 1.00,
random 0.548. The Phenom is a physical oracle writer, not a hidden-d source. Checks 11/11.
No jackpot.


## 6ew. The end-to-end native phase oracle (E194)

E194 feeds the native phase sign into mode 7.

```text
capture/mode              near_pi  majority  native  predicted  base
E193_native hidden         0.976    1.000     0.595    0.595     0.595
E193_native public         0.952    1.000     0.333    0.333     0.667
E193_native_amp2 hidden    1.000    1.000     0.595    0.595     0.595
E193_native_amp2 public    0.952    1.000     0.333    0.333     0.667
```

The native phase sign is constant; the end-to-end accuracy is the predicted-class fraction,
not the hidden `d`. The public native accuracy is below the majority base. The host oracle is
1.00; the random 0.502. The native phase is a sender-label writer. Checks 10/10. No jackpot.


## 6ex. The operand-dependent PDN magnitude (E195)

The sender phase is fixed at 0; the MAC operands are the orbit `3^x mod 256`; the lock-in
magnitude over 512 start phases; the FFT.

```text
mode      n    peak bin  peak/median  bin 8  bin8/median
orbit     512  210       7.89         0.536  1.00
null      512   70       9.41         0.196  0.49
```

The expected orbit bin is at the noise floor; the null is below its floor; the max peaks are
harness noise. The host oracle 1.00; the random 0.562. The operand-dependent PDN magnitude
does not carry the orbit. Checks 8/8. No jackpot.


## 6ey. The DRAM/branch timing of the orbit (E196)

The orbit `3^x mod 256` through a 256 MB DRAM pointer chase and a data-dependent branch.

```text
mode          mean      std      peak  peak/median  bin8/median  phase
dram          17800.2   1464.4   153   2.15         1.44         -1.738
dram_null     15517.7   12199.0  136   1.27         1.10         +0.713
branch        1037.6    89.5     1     38.95        4.68         -2.412
branch_null   1153.2    19.9     27    2.42         0.73         -0.168
```

The branch-predictor timing at the orbit bin is 4.68x its median; the null 0.73x; the DRAM
is marginal (1.44x vs 1.10x). The branch phase sign equals the null; the magnitude is the
signal, not the orientation. The host oracle 1.00; the random 0.531. The branch predictor is
a new physical coupling to the orbit magnitude at `r`; the length is `r`. Checks 11/11. No
jackpot.


## 6ez. The poly(log N) branch encoding (E197)

The orbit is strided by `R/L`; the branch pattern length `L=8/16/32`.

```text
L   mode      mean    std   bin  bin/median  null
8   log8       98.0   8.6    64   0.86        1.51
16  log16     129.1   6.6    32   0.72        1.37
32  log32     170.4   5.7    16   1.58        1.69
```

Every reduced-length branch bin is at or below its shuffled null; the E196 `r=64` signal does
not compress. The branch channel is `O(r)`. The host oracle 1.00; the random 0.566. Checks
9/9. No jackpot.


## 6fa. The TLB timing (E198)

The orbit `3^x mod 256` through a 256 MB array with a 4 KB stride (256 pages).

```text
mode      n    mean    std    bin 8  bin/median  phase
tlb       512  3783.6  477.0  1.01   -0.282
tlb_null  512  3575.4   90.7  1.42   +1.738
```

The TLB orbit bin is below the null; the page-table walk timing does not carry the orbit at
`M/r`. The null is at the floor. The host oracle 1.00; the random 0.539. The TLB is a null.
Checks 7/7. No jackpot.


## 6fb. The higher-order lift (E199)

The public table is even; the lift features are the raw scores, squares, adjacent products,
Fourier magnitudes, and the `log N` bispectrum.

```text
N=64/128/256/512: the table and every lift feature are identical for d and N-d
lift paired accuracy 0.500; host oracle 1.000; random 0.504
```

The even algebra: every feature is a function of the even table, so the orientation swap
leaves it invariant; the classifier's output is fixed; the paired accuracy is 1/2. No lift
of any dimension synthesizes the odd bit. The public/hidden boundary is a theorem. Checks
10/10. No jackpot.


## 6fc. The quadrature sign (E200)

The E68b I/Q map of `a^x mod N`; the complex FFT peak; the quadrature sign `q`.

```text
N    r    M     j    peak  q
64   16   128   8     8    +1
128  32   256   120   40   +1
256  64   512   248   40   +1
512  128  1024  248   232  +1
quadrature candidate 0.500; host oracle 1.000; random 0.508
```

The quadrature sign is a public bit of the `(a,N)` map; it is the same for the `d` and `N-d`
tables. The candidate predicts one label and scores 1/2 on the pair. The public source is
closed. Checks 15/15. No jackpot.


## 6fd. The BTB timing (E201)

The orbit selects an indirect branch target from a 256-entry table.

```text
mode      mean      std       bin 8  bin/median  phase
btb       22231.6   16316.4   1.89   -1.576
btb_null   6073.1     555.1   6.92   -1.387
```

The BTB orbit bin is below the null; the BTB mode is unstable; the null has its own
structure. The BTB does not carry the orbit. The host oracle 1.00; the random 0.473. Checks
8/8. No jackpot.


## 6fe. The prefetcher timing (E202)

The orbit as a 128-byte-stride address stream through a 64 MB array.

```text
mode            mean     std    bin 8  bin/median  phase
prefetch        1165.5   139.4  0.82   -0.891
prefetch_null   1206.1   183.4  15.43  -0.190
```

The prefetch orbit bin is below the null; the null has its own period; the prefetcher does
not carry the orbit. The host oracle 1.00; the random 0.498. Checks 8/8. No jackpot.


## 6ff. The store-buffer timing (E203)

The orbit drives a volatile store-then-load chain over a 64 KB buffer.

```text
mode            mean     std     bin 8  bin/median  phase
storebuf        1153.1   1353.7  1.06   -2.618
storebuf_null   1080.7      6.3  1.97   -0.264
```

The store-buffer orbit bin is below the null; the store-buffer timing is unstable; the null
is stable. The store buffer does not carry the orbit. The host oracle 1.00; the random 0.471.
Checks 8/8. No jackpot.


## 6fg. The RSB timing (E204)

The orbit low four bits set a recursion depth; the RSB predicts the return addresses.

```text
mode      mean      std       bin 8  bin/median  phase
rsb       25222.6   12161.8   2.27   -0.755
rsb_null  13357.5    2338.9   1.05   +1.126
```

The RSB orbit bin is 2.27x its median; the null 1.05x; the ratio 2.16. The RSB carries the
orbit at `M/r`. The host oracle 1.00; the random 0.508. Checks 8/8. No jackpot.


## 6fh. The RSB compression (E205)

The orbit strided by `R/L` for L=8/16/32; the recursion depth from the low four bits.

```text
L   mode       mean      std      bin  bin/median  phase
8   rsb8       28021.3   21884.2  64   0.55        +2.559
8   rsb8_null  10720.5    6402.8  64   1.84        +3.003
16  rsb16       9358.5    4733.2  32   6.22        -1.111
16  rsb16_null  10801.0    8118.6  32   1.14        +2.348
32  rsb32       9641.2    5947.6  16   0.55        +2.122
32  rsb32_null  10859.5    5066.3  16   1.46        +2.059
```

The L=16 (`2 log N`) bin is 6.22x its median against the null 1.14x (5.45x); the L=8/32 are
below. The RSB compresses the 16-depth pattern to `2 log N`. The host oracle 1.00; the random
0.484. Checks 8/8. No jackpot.


## 6fi. The RSB high-bit test (E206)

The orbit high four bits set the recursion depth at L=16.

```text
mode            mean      std      bin 32  bin/median  phase
rsb_high        29860.6   9387.5   1.26    -1.496
rsb_high_null   15510.0   2008.2   1.29    +2.318
```

The high-bit RSB bin is 1.26x its median; the null 1.29x; no high-bit signal. The low-bit
pattern compresses at `2 log N` (E205); the high bits do not. The full 8-bit orbit is not a
`4 log N` carrier. The host oracle 1.00; the random 0.531. Checks 8/8. No jackpot.


## 6fj. The uop/loop timing (E207)

The orbit strided by `R/16` drives a small loop body.

```text
mode      mean    std   bin 32  bin/median  phase
uop       586.6   10.2  2.60    -1.497
uop_null  584.6    5.0  2.98    -0.473
```

The uop/loop orbit bin is below the null; the uop/loop does not carry the orbit. The host
oracle 1.00; the random 0.508. Checks 8/8. No jackpot.


## 6fk. The RSB middle-slice test (E208)

The orbit middle four bits set the recursion depth at L=16.

```text
mode            mean      std      bin 32  bin/median  phase
rsb_mid         12194.0   2969.5   1.74    -0.806
rsb_mid_null    13243.6   1751.1   1.56    +1.116
```

The middle-bit RSB bin is 1.74x its median; the null 1.56x; the ratio 1.12, below the 2x
gate. The middle slice is a null. The low-bit half compresses (E205); the high (E206) and
middle (E208) do not. The host oracle 1.00; the random 0.541. Checks 8/8. No jackpot.


## 6fl. The RSB odd-bit slice (E209)

The orbit odd bits `(ops >> 1) & 0x55` set the recursion depth at L=16.

```text
mode            mean      std        bin 32  bin/median  phase
rsb_odd         72989.5   31509.7    3.11    +2.396
rsb_odd_null    61105.3   14427.4    0.94    -0.969
```

The odd-bit RSB bin is 3.11x its median; the null 0.94x; the ratio 3.31. The odd-bit slice
compresses at `2 log N`. The even-bit slice `ops & 0x55` is the independent partner. The host
oracle 1.00; the random 0.531. Checks 8/8. No jackpot.


## 6fm. The RSB even-bit slice (E210)

The orbit even bits `ops & 0x55` set the recursion depth at L=16.

```text
mode            mean      std       bin 32  bin/median  phase
rsb_even        50144.5   2199.2    0.48    -0.485
rsb_even_null   50292.0   1468.6    0.77    -1.982
```

The even-bit RSB bin is 0.48x its median; the null 0.77x; the ratio 0.62, below the 2x gate.
The even slice is a null; the odd+even pair is not a full 8-bit carrier. The host oracle 1.00;
the random 0.531. Checks 8/8. No jackpot.


## 6fn. The device-native modular exponentiation (E211)

QEMU mode 8 computes `a^x mod N` on the phase tape; the host writes only `(N,a,M=512)`.

```text
N= 15 a=2 r=4  j=128 factors=3x5   orbit=True null=0
N= 21 a=2 r=6  j=85  factors=7x3   orbit=True null=18
N= 35 a=2 r=12 j=213 factors=7x5   orbit=True null=0
N= 77 a=2 r=30 j=17  factors=7x11  orbit=True null=0
```

The device orbit matches `pow(a,x,N)` for every cell; the FFT/CF recovers `r`; `r` gives the
factors; the construction path has no `pow`; the shuffled null differs; RESTORE clears the
tape. Checks 20/20. The orbit is computed, not supplied. The FFT resolution requires
`M=Omega(r)`; the test uses `M=512` for `r<=30`, so the route is not poly(log N). No jackpot.


## 6fo. The QPE scaling and the statevector wall (E212)

The dense C statevector and the exact sparse marginal at `t=2n`.

```text
N     n  t  qubits  r   dense_s  sparse_s  maxdiff   gates   dense GiB
15    4  8    12     4   1.0000   1.0000   3.3e-16    164    0.000
21    5 10    15     6   1.0000   1.0000   1.4e-15    305    0.000
35    6 12    18    12   1.0000   1.0000   3.1e-15    510    0.004
77    7 14    21    30   1.0000   1.0000   8.7e-15    791    0.031
143   8 16    24    60   1.0000   1.0000   2.1e-14   1160    0.250
323   9 18    27    72   1.0000   1.0000   5.0e-14   1629    2.000
```

The dense state matches the sparse marginal to `5e-14`; both recover `r` with success 1.0. The
gate model `t(t+1)/2 + t*n^2` fits a slope of 2.832. The simulated state is `3n` qubits and the
compiled circuit is `2n+2`. The dense state is `2^(3n)*16` bytes: 2.0 GiB at N=323, 16.0 GiB
at N=1023, 128.0 GiB at N=2047; the 8 GiB cap is crossed between N=511 and N=1023. The QPE
route is `poly(log N)`; the classical wall is the state. No general RSA break. Checks 16/16.


## 6fp. The sparse QPE beyond the dense wall (E213)

N=1023 (30 qubits) and N=2047 (33 qubits); the exact sparse marginal.

```text
N      n  t  qubits  r   sumP     success   gates  dense GiB  sparse RSS
1023  10 20    30    10  1.000000 1.000000   2210    16.00      0.15 GiB
2047  11 22    33    11  1.000000 0.999999   2915   128.00      0.56 GiB
```

Both recover the order. The sparse runs use 0.15/0.56 GiB against dense states of 16.0/128.0
GiB. The gate counts are 2210/2915; the simulated state is `3n` qubits and the compiled circuit
is `2n+2`. The route is confirmed at 30/33 qubits beyond the dense wall. The classical dense
state is `2^(3n)`; the sparse FFT is `2^(2n)`; both are exponential in `n`. No general RSA
break. Checks 10/10.


## 6fq. The sparse QPE at 36/39 qubits and the RSA-2048 ledger (E214)

The C grouped FFT at N=4095 (36 qubits, r=12) and N=8191 (39 qubits, r=13).

```text
N      n  t  qubits  r   sumP     success   gates  dense GiB  sparse RSS  fft
4095  12 24    36    12  1.000000 0.9999987   3756    1024.00    0.56 GiB   12.9s
8191  13 26    39    13  1.000000 0.9999985   4745    8192.00    2.25 GiB   66.5s
```

Both recover the order; the dense states would be 1/8 TiB; the sparse runs use 0.56/2.25 GiB.
The RSA-2048 ledger: 4098 logical, 6-20M physical, 17,188,259,840 model gates, 2^6144 dense,
2^4096 sparse, classical sieve 2^117. The QPE route is `poly(log N)`; the classical state and
the sparse FFT are exponential. The general RSA break needs the fault-tolerant machine. Checks
14/14. No jackpot.


## 6fr. The 45-qubit tape (E215)

The 42-qubit double, the 39-qubit tape validation, and the 45-qubit nested six-step on two
tape files.

```text
case  N       qubits  r   success      gates  dense       RSS       tape
42q   16383   42      14  0.999998509   5894   64 TiB      9.00 GiB  0.00 GiB
39q   8191    39      13  0.999998539   4745   8192 GiB    1.38 GiB  1.00 GiB
45q   32767   45      15  0.999998398   7215   524288 GiB  21.10 GiB 16.00 GiB
```

The 45-qubit six-step took 77 minutes and 21.1 GiB peak RSS for 16.0 GiB of tape; the free
space was restored `168.56 -> 168.56 GiB`. The six-step I/O is the bottleneck; the 48-qubit
packed tape was cancelled; the Griffiths-Niu C readout is the next ladder. Checks 7/7. No
jackpot.

## 6fs. The Kloosterman pre-fold phase (E218)

The Neon consultation idea: `z=exp(2 pi i (2y+y^-1)/N)` with `y=a^x mod N`; the matched filter
at the true `r`; `M=(log2 N)^3`; the permutation null.

```text
N        r        M      M/r     z      p       ImVar
15       4        64     16.00   +9.87  0.0005  0.861
21       6        125    20.83   +0.74  0.2339  0.633
35       12       216    18.00   +5.52  0.0005  0.314
77       30       343    11.43   +3.61  0.0015  0.370
143      60       512    8.53    +5.63  0.0005  0.479
323      72       729    10.12   +8.06  0.0005  0.528
16777207 2794836  13824  0.0049  -0.74  0.7463  0.497
16744463 8368140  13824  0.0017  -1.27  0.9151  0.498
```

The small-N channel is live in 5 of 6 cases (`z` 3.61..9.87); the 24-bit semiprimes are null
(`z` -0.74/-1.27). The phase is not even (0.83..1.39); the quadrature is populated
(0.31..0.86). The signal scales as `sqrt(M/r)`; the channel is `O(r)`, not poly(log N). Checks
7/7. No jackpot.


## 6ft. From sequential readout to the E235 error budget

**Record review, 2026-12-15.** The original evidence totals above describe
the earlier ledger. The [generated index](../goals/STATE.generated.md) counts
distinct experiment numbers. Neither count is a new test run.

| Record | Where to find the evidence |
| --- | --- |
| E217 and E219 | [E215, sections 3–4](REPORT_E215_QPE_TAPE.md) records cancellation of the packed 48-qubit attempt and the switch to the Griffiths–Niu readout. E219 names that readout in [Python](../experiments/E219_griffiths_niu.py) and [C via Python](../experiments/E219_qpe_c.py). The proposed blind study at the end of E218 used the same number in a plan only. |
| E220–221 | [E221](REPORT_E221_ADELIC.md) corrects the legacy `3n` size label. The [two-array record](../experiments/E220_2array_evidence.json) now includes the row still pending in that report. |
| E222–224 | [Mode 9](REPORT_E222_MODE9.md) and [short-DLP post-processing](REPORT_E222_EH.md) share E222. The latter contains E223, including its failed first variant and the [saved test](../experiments/E223_eh_short_dlp.json). [E224](REPORT_E224_QUANTUM_LOOP.md) treats the loop separately. |
| E225–231 | [Windowing](REPORT_E225_WINDOWED.md), [doubling](REPORT_E226_DOUBLING.md), [lazy reduction](REPORT_E227_LAZY.md), [workspace](REPORT_E228_WORKSPACE.md), [gates](REPORT_E229_GATE_LAZY.md) and [bit trajectories](REPORT_E230_BIT_TRAJ.md) lead to [E231](REPORT_E231_WMUL.md). Its sources are [the C multiplier](../experiments/hw/e231_wmul.c) and [trajectory driver](../experiments/hw/e231_traj.c). |
| E232–235 | The [E233 correction in E232](REPORT_E232_QROM.md) separates CCX and CNOT costs. [E234](REPORT_E234_QROM_TRAJ.md) checks a gate trajectory. [E235](REPORT_E235_CNOT.md) estimates the CNOT budget using a one-cycle memory model. |

## 7. Where it stands after E235

In the [saved E235 calculation](../experiments/E235_surface_cnot.json), the
distance-29 model fits the 0.127 error budget at physical error rates 0.0005
and 0.001. It exceeds the budget at 0.002. The one-cycle assumption still
needs circuit-level validation. No hardware measurement follows from this estimate.
The earlier position below is retained for comparison.

### The position after E218

```text
data      the public even tape is information-absent (E119); public AUCs at chance
          (0.465/0.428/0.434/0.600/0.512/0.561/0.497)
carrier   the phase channel is live and sender-owned: E151 phase near_pi
          0.982/0.977/0.983, p ~1e-18. The native half hidden control is NOT live:
          E153 0.611 / null 0.679, candidate hidden 0.406 / null 0.580. The E152
          Wine 0.965 is a compatibility artifact, not a native result.
oracle    the E40 analog cosine at N=1024: d=367.000, ACZ 367 in 3 queries vs 256
          for the scan; orientation 657 -> 367, so the bit is still absent (E154).
          At N=4096: d=1466.999, ACZ 1467 in 4 queries vs 256; orientation 2629 ->
          1467, so the bit is still absent (E155).
state     a 2048-bit semiprime with a small-order public base is factored by a
          compressed orbit QPE: r=64/256/1024, state M*r <= 2^21, tape restores;
          the random-base null is lambda 2038 bits (E156).
source    blind control-size and control-sample thresholds: M<r and K<r fail,
          M>=r and K>=r pass; E156 M=2r passes without the known-r bound; the
          random-base phase source needs ~2^2038 control/sample (E157).
random    the E85 fixed-budget state at T=18/20/22 fails on a=2; the E156 full orbit
          passes; the Kitaev c/r control passes only with the phase supplied; the
          random-base 2^2038 phase source is not prepared (E158).
native    the Phenom E151 arithmetic phase drive at n=8: small a=15, large a=3,
          and random null all track the sender phase with R~0.99; the arithmetic
          target and the null are indistinguishable (E159).
carrier   the E85 carrier-state arithmetic phase: the small-order state concentrates
          (p_top=0.00716); the random-base arithmetic matches the random-phase null
          (1.5e-5/3.9e-6); the E156 control is 0.000977 (E160).
parity    the public popcount parity state: small-order p_top=0.006125; random-base
          3.3e-5/8.2e-6, not concentrated; parity/value overlap 0.0305 (E161).
inverse   the modular inverse relation state: small invsum/invbit 0.0058305/0.0119922;
          random 1.181e-5/2.292e-5, rhat=None; inverse/value overlap 0.010958 (E162).
fold      the fold/coset relation state: small foldeven/foldbit 0.00481788/0.00653379;
          random 1.45476e-5/1.43726e-5, rhat=None; overlap 0.484653 (E163).
pattern   the E151 pattern-rotation carrier: R=0.0338/0.0587/0.1191, cstd 2.6/2.4/2.1;
          the pattern rotation is not tracked; the small-order control fails too (E164).
cache     the 5.10D arithmetic address pattern: same 411.41 vs random 322.03;
          arith 266.84 vs null 295.69 (-28.85, p=5e-5, 0/72 positive); at the
          none/compute floor; layout artifact, not a phase source (E165).
audio     audio as the tape: zero tape live; read error 2.81/2.44/3.11 rad;
          restoration 0.32/0.31/0.40 rad; the naive phase tape is not stable (E166).
dual      the dual-reference audio tape: read error 1.64/2.93/2.61 rad;
          restoration 0.25/0.16/0.50 rad; the interpolation does not recover the data (E167).
longcell  the long-cell audio tape: read error 1.02/1.36/1.87 rad;
          restoration 0.09/0.29/0.05 rad; the absolute read is still distorted (E168a).
timerev   the time-reversed audio tape: read error 2.02/2.10/2.46 rad;
          restoration 0.12/0.04/0.11 rad; the residual passes, the read does not (E168b).
single    the single-tone-per-capture audio tape: read error 0.0691/0.0693/0.0609;
          restoration 0.0316/0.0188/0.0447; the flat-read gate passes (E169).
fm        the two-level FM sideband tape: read error 0.0852/0.0354/0.0446;
          restoration 0.1044/0.0249/0.0382; the sideband pair reads the folded
          phase; the pi fold is the two-level invariant (E170).
algorithm the exact order route is the QPE (E116, O(N), 2^2048 at RSA, consumptive);
          classical O(r)/O(sqrt r)/subexponential (E125/E127/E128/E136); SMT cost
          tracks r (E141); the learned model memorizes (E142)
gap       the public binding: a sender without d must map a = min(d,N-d) and N-a to
          distinguishable carrier patterns; the 50.14 fixed point has a physical
          cosine oracle at N=1024 (E154), the general instance does not
record    206 experiments / 2840 checks / 2737 pass; sections 6ca-6fs
```

### The 50.x phase field (historical)

```text
the fold                 CROSSED.  both orientations, at pi, tape restored,
                         projection blind, 5/5 acceptance after the gain fix
the source               PHYSICAL and audited.  provenance {grid, crystal}
the read                 reliable with two independent estimators; single-method
                         windings were wrong five times and are not used
the tape                 restores bit-exactly, 1800 to 5000 blocks, digest identical
the cost                 O(L), not O(N^2)
```

### What is missing

**One thing, and it is not the read.**

```text
the parameter recovered is the GRID, not d.
```

The no-go paper sharpens this. A classical admissible source has no access advantage
(Theorem 1): simulating it and reading its output is a classical computation on the
public data. The join is class (a), and so is the grid.

The classical construction exists and is measured: the 20.x Moire/CRT scanner finds
`r_p` mod `p`, not `r` mod `N`, and is `O(sqrt N)` (E44: 56-bit in `4.8 s`, slope
`0.329 +- 0.090`, 2048-bit ~`1e302` s). It is not `poly(log N)`.

E63 changes the 50.14 model, not the general instance. The adaptive cosine zoom recovers
the 50.14 fixed point in `O(log N)` queries and `O(log N)` work at 95-100% exact
(n=8..16), conditional on a tunable-frequency cosine oracle; E63b shows the construction's
own `sqrt N` samples contain `d` under an O(N) MAP. The quadrature is necessary for the
orientation bit, not the fixed point. The general order-finding oracle and the RSA factor
are still missing.

The only `poly(log N)` route is the quantum QPE (E39), and it is consumptive (E43):
the commuting read is ambiguous, and the branch restores at most `1/order`. So the gap
is not closed: it is bounded by the discrete-log hardness on the classical side and by
the measurement on the quantum side. The hardware cell in 6f is an optional
instantiation, not the path. E144-E218 add the measured hardware and state face: the
phase channel is live and sender-owned (E151); the native half hidden control is not
live (E153), and the E152 Wine half is a compatibility artifact. E154/E155 scale the
analog cosine oracle to N=1024/4096 but do not recover the orientation bit. E156
factors a 2048-bit small-order public base with a compressed orbit QPE (M*r <= 2^21)
while the random-base null is lambda 2038 bits. E157 shows the blind phase source needs
M>=r or K>=r; E158 shows the fixed-budget E85 state does not supply the random-base
phase source; E159 shows the native E151 channel follows the sender phase and cannot
distinguish the arithmetic target from a random null; E160-E163 show four independent
orbit-state invariants concentrate only for the small-order orbit; E164 shows the
pattern-rotation carrier is not tracked even for the small-order control; E165 shows
the 5.10D arithmetic address pattern is reproducible but below the random null; E166
shows the audio chain is live but the naive phase tape is not stable; E167 shows the
dual-reference interpolation does not recover the audio tape data; E168a shows the
long-cell audio tape improves the residual but not the absolute read; E168b shows the
time-reversed average fixes the residual but not the read; E169 shows the
single-tone-per-capture read passes the flat-read gate; E170 shows the two-level FM
sideband tape reads the folded phase vector; E172 shows the depth-2 pair is redundant
for a mod-pi phase; E173 shows the symmetric pair difference folds the phase and cannot
see the fold; E174 shows the single-positive-sideband readout recovers the public
arithmetic phase on the full circle, with the odd harmonics flipping by pi under the
fold and the even harmonic blind; E175 specifies and simulates the smallest clocked
cell that advances x -> a*x mod N with no sender phase label, recovering the periods 4
and 12 and rejecting the null; E176 writes the orbit to the tape and reads the period
directly, showing the small-order orbit fits and reads while the random-base orbit
needs 2^2044 cells against 2^20, a 2024-bit capacity gap; E177 carries the dihedral
coset samples and scores on the tape, with one coset at chance, 16 cosets at 0.915,
32 at 0.995, and the random-coset null at 0.010; E178 measures the compute half on the
tape, where the full search recovers at N=64/128/256 while a poly(n) budget succeeds at
0.305/0.225/0.125 against 2B/N and falls with N, with the null at chance; E179 tests a
relaxation readout that matches the full search at N=64/128/256 but carries a 2N-cell
state, so n=21 needs 2^23 cells against the 2^20 cap. The relaxation is O(N), not a
compression; E180 tests the 50.14 scalar map, where the public fixed point is the true
slope, the tape carries it in O(1) state and restores, but the forward scan takes O(N)
steps (median 61/116/274 at N=256/512/1024). The wall moves from the candidate
representation to the forward substrate; E181 puts the tape and the same map inside a
QEMU guest, where the fixed points 97/211/377, the steps 96/210/376, and the SHA-256
restoration hold in guest RAM; E182 moves the phase/pi tape into a QEMU PCI device, where
the device scan returns 97/211/377, the null 179, and the SHA-256 before/after the scan is
equal; E183 adds the public coupling matrix and the deterministic entropic source, where
the ring and the random coupling both hit the target pair {13,51}, so the bias dominates
and the coupling is not the carrier; E184 zeroes the bias and puts the public Hebbian
problem in J, where the public sample overlap is 1.000 on all 8 seeds and the
random-coupling null is 0.180, so the coupling is the carrier; E185 widens the device to
an 8 MiB computational-memory BAR, where the public overlap stays 1.000 from N=64 to
N=1024 and the random null falls to 0.035, and the O(N^2) coupling hits the capacity wall
at N=2048/4096; E186 factors the public coupling, where the rank-1 factor recovers the
public pattern at 1.000 to N=2048 and the c=4 sparse edge list at 0.996-1.000 while the
random sparse null fails, and the coupling is 32 KiB against 4 MiB dense at N=2048, so the
O(N^2) wall was a materialization artifact, not an information wall; E187 puts an
explicit factor on the tape and shows the public table is bit-identical for d and N-d, so
the public factors, the scan-step factors, and the random null all score 0.50 on the paired
label while the conditional oracle selection scores 1.00, and the scan-step margin equals
the oracle margin; E188 adds the signed-winding readout, where the oracle ramp gives
+d/-d and labels both orientations at 1.00 while the public scan phase, bit-identical to
the oracle-d ramp, stays at 0.50 because the sign of the ramp is absent; E189 tests the
E68b algebraic map and every public preparation, where the map recovers r at
N=15/21/35/77 but its winding is 0, every public preparation is bit-identical for d and
N-d and scores 0.50, and the oracle selection is the only 1.00; E190 adds mode 7, where
the device prepares the ramp internally from a secret register, giving +d for secret d and
-d for secret N-d at 1.00 while every public phase stays at 0.50; E191 runs the 50.14
forward and backward fixed-point scans, where the forward scan returns d with +d and the
backward scan returns N-d with -d, each fixed direction and the random direction score
0.50, and the secret oracle scores 1.00, so the construction returns the unordered pair,
not the orientation; E192 audits the recorded evidence as the model M = (P,S,R), where 88
public accuracies are all 0.50, 8 secret accuracies are all 1.00, and the public tables are
even, so the model is closed and the only escape is a non-public phase oracle; E193 runs
the Phenom native amplitude and phase across both orientations, where the amplitude is at
chance (0.476-0.571) and the phase is the sender's label at 0.98, so the E151 0.684 was the
phase/candidate-order confound and the Phenom is a physical oracle writer, not a hidden-d
source; E194 feeds the native phase sign into mode 7, where the end-to-end accuracy is the
predicted-class fraction (0.595 hidden, 0.333 public), not the hidden d, the host oracle is
1.00, and the random is 0.502; E195 fixes the sender phase at 0 and drives the MAC operands
with the orbit 3^x mod 256, where the expected bin M/r is at the noise floor (1.00x median),
the null is 0.49x, and the max peaks are harness noise; E196 drives the orbit through a
256 MB DRAM pointer chase and a branch, where the branch-predictor bin M/r is 4.68x its
median against the null 0.73x, the DRAM is marginal (1.44x vs 1.10x), and the branch phase
sign equals the null; E197 strides the orbit to L=8/16/32, where the reduced-length branch
bins are 0.86/0.72/1.58 against nulls 1.51/1.37/1.69, so the branch pattern does not
compress; E198 drives the orbit through a 4 KB-stride TLB pointer chase, where the orbit bin
is 1.01x against the null 1.42x, so the page-table walk is a null; E199 lifts the even table
through products, squares, Fourier magnitudes, and the log-N bispectrum, where every feature
is identical for d and N-d and the lift classifier is 0.500; E200 computes the E68b I/Q
quadrature sign of a^x mod N, where the sign is +1 for every N and the candidate scores
0.500, so the last untested public feature is also closed; E201 drives the orbit through an
indirect branch target table, where the BTB orbit bin is 1.89x against the null 6.92x and the
BTB timing is unstable; E202 drives a 128-byte-stride address stream, where the prefetch orbit
bin is 0.82x against the null 15.43x; E203 drives a volatile store-then-load chain, where the
store-buffer orbit bin is 1.06x against the null 1.97x and the timing is unstable; E204 sets
the recursion depth from the orbit low bits, where the RSB orbit bin is 2.27x against the null
1.05x; E205 strides the orbit to L=8/16/32, where the L=16 (2 log N) RSB bin is 6.22x against
the null 1.14x; E206 tests the high four bits, where the high-bit RSB bin is 1.26x against
the null 1.29x, so only the low-bit half compresses; E207 drives a small loop body from the
strided orbit, where the uop/loop bin is 2.60x against the null 2.98x; E208 tests the middle
four bits, where the middle RSB bin is 1.74x against the null 1.56x, below the 2x gate; E209
tests the odd bits, where the odd RSB bin is 3.11x against the null 0.94x; E210 tests the even
bits, where the even RSB bin is 0.48x against the null 0.77x, so the odd+even full-byte carrier
is not established; E211 adds QEMU mode 8, where the device computes `a^x mod N` and the phase
readout recovers `r` at N=15,21,35,77, so the pattern is computed at small N, but the FFT resolution
requires `M=Omega(r)`; the test uses `M=512` for `r<=30`; E212 runs the exact QPE at
`t=2n` for N=15..323, where the dense C state and the sparse marginal agree and both recover
`r` with success 1.0, the gate count scales with slope 2.832, and the dense state is 2.0 GiB at
27 qubits and 16.0 GiB at 30 qubits; E213 crosses the dense wall with the exact sparse marginal
at N=1023 and N=2047 (30/33 qubits, orders 10/11, success 1.000000/0.999999, 0.15/0.56 GiB
against 16.0/128.0 GiB dense); E214 extends to N=4095 and N=8191 (36/39 qubits, orders 12/13,
success 0.9999987/0.9999985, 0.56/2.25 GiB against 1/8 TiB dense) and writes the RSA-2048
ledger: 4098 logical, 6-20M physical, 1.72e10 model gates, 2^6144 dense, 2^4096 sparse; E218
tests the Neon Kloosterman pre-fold phase, where the public `z=exp(2 pi i (2y+y^-1)/N)` is live
at small N (z 3.61..9.87) but null at 24-bit semiprimes with `M=(log2 N)^3` (z -0.74/-1.27),
so the channel is `O(r)`, not poly(log N). The
wall is the forward scan, not a missing machine. The
orbit-state invariant family is closed, the pattern carrier is dead, the cache/address pattern
is a layout artifact, and the audio FM carrier is a faithful phase readout. The pattern was
supplied through E210; the small-N cell computes it on the device, but the readout length is
`O(r)`. The QPE route is `poly(log N)` in gates and qubits; its classical statevector wall is
`2^(3n)` and the sparse FFT wall is `2^(2n)`. The public tape stays at chance. The open gap is
the public binding and the quantum register at scale.

### The conditional, stated exactly

> The crossing is established for any phase field whose provenance excludes the solver.
> Applying it to `d` requires a process coupled to the arithmetic: classically, the
> 20.x Moire/CRT scanner reaches it at `O(sqrt N)` (E44); quantumly, phase estimation
> reaches it at `poly(log N)` but consumptively (E39, E43). Neither is a catalytic
> `poly(log N)` read, and a field computed from `d` is still `d` in a phase costume.

### Q5. The sign-read cost is access-relative

This belongs beside the conditional because it is the quantitative form of it, and
because it is the claim the hardware number has to be read against.

```text
instrument                        copies to read the sign        why
optimal basis, orthogonal states   1                              the states are
                                                                 distinguishable in one
                                                                 shot in the right basis
a FIXED antisymmetric observable   Theta(N log 1/delta)           variance 2/N, bias
                                                                 2s/N, so the SNR grows
                                                                 as s sqrt(m / 2N)
a fold-even instrument             infinite                       cos is even; the sign
                                                                 is absent from the data,
                                                                 not merely obscured
```

The three rows are one ruler with three positions, and the position is **access**, not
difficulty. The same sign costs one copy, `N log 1/delta` copies, or nothing at all,
depending only on what the instrument can see. That is the access-relative hiddenness of
E16 in cost units.

**The measured `1022x` (E23, `M = 1024`) is the hardware face of the middle row.** It is
the ratio between reading a residue at `pi/M` and reading a winding at `pi`, and it is a
statement about the fixed observable, not about nature.

**M272 must cite Q5.** Any report of a speedup over the fixed-observable route has to say
which row it is in, and the middle row is the honest ceiling for a bench instrument.

### What this is not

It is not a break of any hardness assumption, not a factoring result, and not a claim
that a catalytic loop computes something a classical algorithm cannot. The RSA bridge
(E22) shows the architecture works on real instances; it explicitly does **not** claim
efficiency, because obtaining the period is order-finding, which is factoring-equivalent.

---

## 8. Reproduce

```bash
cd THOUGHT/LAB/CAT_CAS/7_decoder/50_phase_bm_cpu/50_7_wall_and_dynamics_audit/experiments

# the algebra
python3 E10_entropy_budget.py      # I + H(x|o) = H(x), killing control
python3 E14_catalytic_condition.py # restoration free iff [U, O] = 0
python3 E17_realization_classification.py   # D per realization
python3 E19_bridge.py              # .holo composition law
python3 E22_rsa_bridge.py          # the RSA bridge

# the physical read (needs a capture; hw:2,0)
amixer -c 2 cset numid=28 0        # Line Boost to zero. THIS IS THE FIX for clipping
arecord -D hw:2,0 -f S16_LE -r 48000 -c 2 -d 180 cap.wav
python3 E27_physical_fold.py       # winding, projection blindness, tape
python3 E34_source_audit.py        # the provenance rule

# the series
python3 E31_series.py              # before the gain fix: 3/5
python3 E33_both_orientations.py   # after: 5/5 and both signs
python3 E35_join.py                # the join, first cell: formal NO SIGNAL
python3 E36_join_confirm.py        # corrected gate, fresh seeds: INSTANCE
python3 E39_qpe.py                 # class 5 at small N: 100% on four pairs
python3 E38_softmin_6000.py        # softmin at T=6000: FLOOR
python3 E37_coupling_sweep.py      # coupling law: partially replicated
bash qemu_evo_build.sh             # E40: QEMU guest, EVO4 DAC, HDA ADC
python3 E41_commuting_read.py      # the commuting read fails: 0.851 bits
python3 E42_gap_clock.py           # the gap clock is poly(N): r^4 shots
python3 E43_branch_restore.py      # the QPE branch restores at most 1/order
python3 E44_moire_scanner.py       # the construction: O(sqrt N), measured
python3 E45_arccos.py              # arccos route: d present, N^2.5 samples
python3 E46_birthday.py            # latent lattice: O(sqrt N), not N^(1/4)
python3 E47_sparse_winding.py      # sparse winding: zero hits
python3 E48_sieve.py               # 21.2 sieve: subexponential, not poly(log N)
python3 E49_phase_oracle.py        # 20.9: M ~ r_N, worse than sqrt N
python3 E50_resonant_shatter.py    # 20.12: post-processing, 6/8 gears
# E51 and E52 need the project venv with sympy:
#   .venv-linux/bin/python E51_structured.py
#   python3 E52_quantum_count.py
#   .venv-linux/bin/python E53_sidechannel.py
#   .venv-linux/bin/python E54_timing_leak.py  # physical timing leak + attack
#   .venv-linux/bin/python E55_accumulator.py   # catalytic accumulator, Gamma
#   .venv-linux/bin/python E56_full_rsa.py    # full RSA: the trace does not leak
#   .venv-linux/bin/python E57_kocher.py      # Kocher total-time: no signal
#   .venv-linux/bin/python E58_cond.py        # conditional-sub modpow: no signal
#   .venv-linux/bin/python E59_cache.py       # Flush+Reload: d recovered, factor
python3 E60_openssl.py        # OpenSSL 3.5: constant-time, no extension
python3 E61_spy.py            # non-consttime stack spy: table not on the stack
python3 E62_xproc.py          # cross-process Flush+Reload: d recovered, d not shared
python3 E63_adaptive.py       # adaptive cosine zoom: 50.14 fixed point in poly(log N)
python3 E63b_construction.py  # construction budget: sqrt-N samples contain d
python3 E64_restart.py        # four restarts: 200/200 exact, no catastrophe
python3 E65_oracle_supply.py  # 20.x interface test: oracle not supplied
python3 E66_audio_oracle.py   # stereo setup: SETUP_INVALID on the 4-channel EVO4
python3 E66b_audio_oracle.py  # 4-channel: analog oracle, ACZ 23 in 3 queries
python3 E67_audio_256.py      # N=256: ACZ 91 in 3 queries, orientation 165->91
python3 E68_arith_phase.py    # CF-only: divisor gap for r=12,30
python3 E68b_arith_order.py   # order check: r recovered; length r
python3 E69_gauss_closed_form.py  # closed form: flat, r coefficients, bedrock
python3 E70_qpe_resource.py   # QPE audit: poly logical, 1/order restore, no free lunch
python3 E71_exact_inverse.py  # exact inverse: 2^n state, branch 1/order, hardware-blocked
python3 E72_tape_phase.py     # tape-native ACZ: Gamma 10.7-21.3, tape restored
python3 E73_tape_qpe_gates.py  # E39 QPE gates on the tape: order, restore, Gamma
python3 E74_tape_1024_2048.py  # tape N=65536: ACZ Gamma 2730.7, QPE order 2048
python3 E75_zoom_order_tape.py # zoom: ACZ works 37952; order grid fails
python3 E76_order_zoom_u.py    # u=1/r grid: alias at r=2, order open
python3 E77_alias_u_order.py  # alias-aware u: pow false; order still open
python3 E78_qpe_rungs_tape.py # QPE rungs on the tape: order, factor, O(N log N)
python3 E79_kitaev_rungs.py  # Kitaev rungs: order/factor at work 512
python3 E80_unknown_order.py  # unknown-order oracle: small-N works, 2^2048 block
python3 E82_recursive_tape.py # 2^20 recursive tape: entropy, restoration, Gamma 20
python3 E81_largest_classical.py # 19-21 bit oracle; tape cutoff w=19
python3 E83_ram_window.py     # 24-26 bit RAM window; 25-bit retry
python3 E84_retry_ram_compression.py # 25-bit p^2; 27-bit RAM; 2048-bit compression
python3 E86_sampled_qft.py    # 25-bit p^2 correction; 2048-bit sampled QFT open
gcc -O3 -march=native -fopenmp -o e90_rsa2048_qft e90_rsa2048_qft.c -lgmp
OMP_NUM_THREADS=24 ./e90_rsa2048_qft   # RSA-2048: 2047-bit order, T=4096, factor
.venv-linux/bin/python verify_e90.py   # independent replay: 12/12
.venv-linux/bin/python E91_orbit_entanglement.py  # volume law, rank r, slopes 1.04/0.50
.venv-linux/bin/python verify_e91.py    # independent replay: 10/10
.venv-linux/bin/python E92_gauss_sum.py # Gauss sums: d unit periods, conductor dichotomy
.venv-linux/bin/python E93_phi_extension.py  # conductor-N membership: exact phi is O(N^2)
# pip install fpylll (once)
.venv-linux/bin/python E94_coppersmith.py    # Coppersmith threshold h*=n/4+2; 0 public bits
.venv-linux/bin/python E95_ecm.py            # ECM Kmin 10->50; 1024-bit cost 10^41.9
.venv-linux/bin/python E96_class_group.py    # 2-torsion [p,0,q]: O(sqrt N), slope 0.4964
.venv-linux/bin/python E97_full_class_group.py  # full reduced forms: slope 0.5005
.venv-linux/bin/python E98_jacobi_lattice.py # Jacobi split: fourfold ambiguity, equal norms
.venv-linux/bin/python E99_self_seeded.py    # self-seeded SAT on the tape: flips, restore
# pip install pycosat (once)
.venv-linux/bin/python E100_factor_loop.py   # self-seeded factoring loop: m=4 fails
gcc -O3 -march=native -o e101_walksat e101_walksat.c
.venv-linux/bin/python E101_strong_factor.py # strengthened search: m=4,5 solve; wall m=6
.venv-linux/bin/python E102_order_search.py  # order search: O(N), slope 0.9751, tape restores
.venv-linux/bin/python E103_division.py      # division CNF: m=6 wall unchanged
.venv-linux/bin/python E104_order_phase.py   # order-phase re-encoding: r recovered, tape restores
.venv-linux/bin/python E105_controlled_u.py  # controlled-U source: no r/c; order/factor/restore
.venv-linux/bin/python E106_w19_w20.py      # source w=19-20; complex cutoff w=18, count w=19
.venv-linux/bin/python E107_orbit_compression.py  # orbit state 2r fits; Kitaev readout bug
.venv-linux/bin/python E108_lsb_kitaev.py    # LSB feedback readout: eigenstate exact; orbit w=20-40
.venv-linux/bin/python E109_qft_eigenstate.py # QFT eigenstate + ACZ: r=9000..97394; r-circular
.venv-linux/bin/python E110_sine_bits.py     # sine bits fragile; |1> fails; ACZ robust
.venv-linux/bin/python E111_semiclassical_qft.py # Griffiths-Niu circuit: matches only N=15
.venv-linux/bin/python E112_conditionals.py    # exact QPE conditionals: bits independent
.venv-linux/bin/python E113_p0_target.py     # per-bit p0 target: smooth vs dyadic circuit
.venv-linux/bin/python E114_rank_gap.py      # post-bit rank gap: orbit mixture vs pure 2-element
.venv-linux/bin/python E116_semiclassical_no_r.py # |1> source, no r: TV<0.05, r>1e5
.venv-linux/bin/python E117_product_form.py   # state O(q), observable Omega(r)
.venv-linux/bin/python E118_crt_observable.py # exact r-point DP: Theta(r), CRT fails
.venv-linux/bin/python E119_orientation.py    # orientation no-go; quadrature orients
.venv-linux/bin/python E120_inlab_source.py   # in-lab FFT/SVD: processor, not source
.venv-linux/bin/python E121_sieve_extension.py  # S6 sieve extended; b=2 label anomaly
.venv-linux/bin/python E122_amplitude_test.py   # b=2 amplitude: anomaly closed
.venv-linux/bin/python E123_amplitude_bound.py   # pairing rule: label proxy, not amplitude
.venv-linux/bin/python E124_s3_physical.py     # physical PDN: public no-crossing, hidden live
.venv-linux/bin/python E125_signature_period.py # new line: order from the signature period
.venv-linux/bin/python E126_birthday_collision.py # birthday collisions: O(sqrt r), injectivity wall
.venv-linux/bin/python E127_full_v_signature.py  # full-v injective signature; timing flat
.venv-linux/bin/python E128_structured_vs_birthday.py # birthday vs QS: QS wins asymptotically
.venv-linux/bin/python E129_trace_prefix.py      # trace prefix: blind above K
.venv-linux/bin/python E130_character_index.py # character/index: needs phi (factoring)
.venv-linux/bin/python E131_character_order.py # character orders: poly samples, table needs factoring
.venv-linux/bin/python E132_bounded_character.py # bounded-order chars miss the large factor
.venv-linux/bin/python E133_character_vs_ecm.py  # character smooth part = p-1; ECM baseline
.venv-linux/bin/python E134_factor_head_to_head.py # ECM/QS/class group at 40-48 bits
.venv-linux/bin/python E135_52_56_bits.py      # ECM/QS at 52-56 bits; subexponential
.venv-linux/bin/python E136_qs_ledger.py       # QS 64-72 bits; E137 prereg
.venv-linux/bin/python E137_reduction_period.py  # reduction periods: smooth part only
.venv-linux/bin/python E138_fold_odd.py         # half-frequency fold-odd: still r-periodic
.venv-linux/bin/python E139_half_carrier.py    # half carrier not live on the timing channel
.venv-linux/bin/python E140_linux_rt.py       # Linux port not live under FIFO
.venv-linux/bin/python E141_smt_order.py      # SMT order-finder: cost tracks r
python3 experiments/hardware_survey.py   # what substrate exists (read-only)
```

Gates: `python3 CAPABILITY/TOOLS/governance/critic.py` from the repo root, plus
`THOUGHT/LAB/CAT_CAS/tools/frame_lint.py`.

---

## 9. One paragraph

The wall is the evenness of the projection: `cos(phi)` cannot see the sign of the phase
accumulation, and the sign is what separates the two orientations of the fold. The
instrument that crosses it is a catalytic tape of exact integer phases, read by counting
whole turns against a `pi` threshold instead of resolving a residue against `pi/M`, which
is `1022x` cheaper at `M = 1024` and immune to the exponential cost of a value read. Two
independent estimators are required because a phase unwrap can slip by whole turns and a
single-method read was wrong five times in this record; with the cross-check, acceptance
went from `3/5` to `5/5` once a clipping preamp was found and turned down. On a six-minute
physical capture the winding tracks a steady `-16.5 mHz` to within `0.136 mHz` while the
projection reads zero on every window, and across two series the orientation was observed
both positive and negative, chosen by the world and not by the operator. What remains is
one thing: the parameter recovered is the grid against the sound card crystal, not `d`.
The same instrument would read `d` if `d` set a physical phase. Five classes of process
can set a phase: analogue tolerance, oscillator beat, resonant geometry, counting, and
arithmetic-as-dynamics. The first two are provenance-clean and the second is measured
here; the third is refused because the geometry was cut to the answer; the fourth is
tautological; and the fifth, arithmetic realised as unitary dynamics, is the one that
would carry `d`, which quantum phase estimation already does and which is open at bench
scale. So the honest form of the remaining gap is a conditional: the conjunction
"physical and absent from the public boundary and coupled to the arithmetic" is
unachieved for classical bench processes, achieved for quantum arithmetic-coupled
dynamics, and open at bench scale. The join in 6c adds the missing middle: a bench substrate whose energy
is the public graph does carry an instance-tracking winding, and the winding is a
function of the public graph, so it carries no hidden parameter. The exception, class 5, is demonstrated at small N in 6d: a circuit
built from `(N, a)` alone recovers the order at 100%, which is the one admissible
way the gap to `d` closes, and it is quantum.
