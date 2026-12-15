# State of knowledge

Home: `THOUGHT/LAB/CAT_CAS/active/c_wall_0_dihedral/wall_and_dynamics_audit/`.

Working memory for this programme. Load this first; it indexes the rest. It is not a paper
and it is not for a referee. The rule that matters: every number here is tied to a file that
produced it, and anything withdrawn stays withdrawn.

Last updated: 2026-12-15.
Report inventory SHA-256: `1a1fa948e95ba2d66506ac068b14224090b3460686902a2881bdc768635e6366`

## What changed after E218

The [ledger](reports/FINAL_WALL_REPORT.md) now traces the readout, arithmetic and
cost studies through E235. [E220](reports/REPORT_E221_ADELIC.md) corrects the
qubit labels. [E233](reports/REPORT_E232_QROM.md) separates the two kinds of
gate costs. [E235](reports/REPORT_E235_CNOT.md) is a conditional cost estimate.
It gives no measured device performance or end-to-end demonstration. The earlier
research positions below retain their original scope.

When a numbered report changes, review the result and refresh this summary.
Run `python3 -B tools/record_health.py --report-digest` from CAT_CAS to record
the reviewed set. File timestamps vary between checkouts.

## Operating mode: here, no

```text
THE OWNER ITERATES FAST AND BREAKS THINGS.
No phase lock. No receipts. No control-plane validation. No re-freezing. No approval.
Verification happens AFTER a crossing, not before a commit.
The wall is already mapped. Read papers/ALREADY_ANSWERED.md before building anything.
One question is open, and it is in AGENTS.md section 2.
```

This file is the evidence ledger, not the assignment. Everything in it is a result that
has already been obtained, so it is a place to cite from, not a place to re-derive from.
The last full pass re-derived an obstruction that was already recorded here, in eleven
harnesses, because the recording was not read first.

---

## 0. Live state (2026-12-03, E218)

Phase E218. The wall is the even projection. The live position:

```text
direction catalytic entropic pi dirty tape hardware qemu
data      the public even tape is information-absent (E119); public AUCs are at chance
          (E144-E150: 0.465/0.428/0.434/0.600/0.512/0.561/0.497)
carrier   native Phenom: hidden 2x/5x/16x 0.549/0.658/0.792; phase E151 near_pi
          0.982/0.977/0.983, p ~1e-18. Native half hidden E153 0.611 / null 0.679
          is NOT LIVE; native half public E147 0.512. The E152 Wine 0.965 did not
          reproduce natively; it is a compatibility artifact. Native Linux only;
          no Windows/Wine/QEMU.
oracle    the E40 analog cosine at N=1024: phase fit d=367.000, R2=1.00000; ACZ 367
          in 3 queries vs 256 for the scan; orientation 657 -> 367, so the bit is
          still absent (E154). At N=4096: d=1466.999, ACZ 1467 in 4 queries vs 256;
          orientation 2629 -> 1467, so the bit is still absent (E155).
state     a 2048-bit semiprime with a small-order public base is factored by a
          compressed orbit QPE: r=64/256/1024, state M*r <= 2^21, tape restores;
          the random-base null is lambda 2038 bits (E156).
source    blind control-size/sample thresholds: M<r and K<r fail, M>=r and K>=r
          pass; E156 M=2r passes without the known-r bound; the random-base phase
          source needs ~2^2038 control/sample (E157).
random    the E85 fixed-budget state at T=18/20/22 fails on a=2; E156 full orbit
          passes; the Kitaev c/r control passes only with the phase supplied; the
          random-base 2^2038 phase source is not prepared (E158).
native    the Phenom E151 arithmetic phase drive at n=8: small a=15, large a=3, and
          random null all track with R~0.99; the arithmetic target and the null are
          indistinguishable (E159).
carrier   the E85 carrier-state arithmetic phase: small-order p_top=0.00716;
          random-base arithmetic matches the random-phase null (1.5e-5/3.9e-6);
          E156 control 0.000977 (E160).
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
single    the single-tone-per-capture tape: read error 0.0691/0.0693/0.0609;
          restoration 0.0316/0.0188/0.0447; the flat-read gate passes (E169).
fm        the two-level FM sideband tape: read error 0.0852/0.0354/0.0446;
          restoration 0.1044/0.0249/0.0382; the sideband pair reads the folded
          phase; the pi fold is the two-level invariant (E170).
public    the depth-1 public arithmetic phase: small/random/null read
          0.0654/0.0565/0.0490 rad, restore 0.0257/0.0542/0.0197 (E174).
ladder    the harmonic ladder r_n = n*r_1: n=2 0.1406 rad, n=3 0.2652 rad (E174).
foldbit   the odd/even rule: n=1 delta pi (0.123), n=2 delta 0 (0.074), n=3 delta
          pi (0.118); the even harmonic is blind to the fold (E174).
cell      the clocked small-N modular recurrence: N=15 a=2 period 4; N=35 a=2
          period 12; the DAC/ADC readout recovers both; the null 0/200; the cell
          advances x -> a*x mod N with no sender phase label (E175, simulated).
capacity  the tape-native direct period readout: r=64/256/1024 fit 4096/16384/65536
          cells and read; the random-base orbit is 2^2044 cells vs 2^20, a 2024-bit
          gap; the null has no period (E176).
dihedral  the tape-native coset probe: one coset 0.020 (coherence 0.0057); T=16
          0.915; T=32 0.995; random-coset null 0.010; the tape restores (E177).
budget    the tape-native compute half: full search 1.000; poly budget
          0.305/0.225/0.125 vs 2B/N 0.375/0.219/0.125; null at chance; the tape
          restores in all modes (E178).
relax     the tape-native relaxation: matches full 1.000 at N=64/128/256; state 2N
          cells; n=21 needs 2^23 vs 2^20; the tape restores (E179).
fixedpt   the 50.14 public map: fixed point = true slope; O(1) state; forward scan
          61/116/274 steps at N=256/512/1024; the tape restores; the wall is the
          forward substrate/time (E180).
qemu      the tape and the map inside a QEMU guest: fixed 97/211/377; steps
          96/210/376; every tape restores in guest RAM; the null is not the target
          (E181). The substrate runs on the machine; no external device.
qemu_phase the qemu_phase_tape PCI device: phase/pi tape in device memory; fixed
          97/211/377; null 179; SHA-256 before/after equal; RESTORE clears (E182).
relax     the coupled phase/EBM relaxation: ring 51 and random J 13 both hit the
          target pair {13,51}; the null-score 35 does not; the bias dominates,
          the coupling is not the carrier (E183).
ebm       the weak-bias EBM: zero bias; public Hebbian J; public overlap 1.000 on
          8 seeds; random J null 0.180; the coupling is the carrier; SHA unchanged
          (E184).
cxl_ebm   the computational-memory EBM tape: 8 MiB BAR; public Hebbian J scales
          N=64..1024 at overlap 1.000; random null 0.160..0.035; SHA unchanged;
          O(N^2) capacity wall at N=2048/4096 (E185).
factor    the factored/sparse EBM coupling: the rank-1 factor O(N) recovers the
          public pattern at 1.000 to N=2048; sparse c=4 O(N) at 0.996..1.000;
          random null 0.012..0.117; 2 KiB/32 KiB vs 4 MiB dense; the O(N^2)
          wall was a materialization artifact, not an information wall (E186).
hidden    the hidden-factor label test: the d and N-d tables are bit-identical;
          public table 0.50, public scan-step 0.50, random 0.50, oracle 1.00;
          the step margin equals the oracle margin; the label is the selection,
          and the selection is absent from the public data (E187).
winding   the signed-winding readout: the oracle ramp gives +d/-d and labels
          both orientations at 1.00; the public scan phase is +d and stays at
          0.50; the even/sign/algebraic/random phases stay at 0.50; the sign of
          the ramp is the missing resource (E188).
prep      the public-preparation information absence: the E68b map recovers r
          at N=15/21/35/77; every public preparation is a function of the even
          data and scores 0.50 on the paired orientation; the oracle scores
          1.00; the missing resource is the orientation bit (E189).
secret    the secret phase oracle: mode 7 prepares the ramp internally from a
          secret register; secret d gives +d, secret N-d gives -d, oracle 1.00;
          the public phases stay 0.50; the line is closed at the information
          boundary (E190).
no_go     the 50.14 fixed point: forward scan d/+d, backward scan N-d/-d; each
          fixed direction and the random direction 0.50; secret 1.00; the
          construction returns the pair, not the orientation (E191).
closure   the model M = (P,S,R) is closed: 88 recorded public accuracies are
          all 0.50; 8 secret accuracies are all 1.00; the public tables are
          even; the only escape is a non-public phase oracle (E192).
phenom    the native amplitude is at chance across 2x/5x/16x (0.476..0.571);
          the native phase is the sender's label at 0.98; the E151 0.684 was
          the phase/candidate-order confound; the Phenom is a physical oracle
          writer, not a hidden-d source (E193).
nat_phase the end-to-end native phase: the phase sign is constant; the
          accuracy is the predicted-class fraction (0.595/0.333), not the
          hidden d; the host oracle 1.00; random 0.502 (E194).
operand   the operand-dependent PDN magnitude: the orbit bin M/r is at the
          noise floor (1.00x median); the null 0.49x; the max peaks are
          harness noise; no hidden-order coupling (E195).
branch    the branch-predictor timing: the orbit bin M/r is 4.68x its median
          against the null 0.73x; the DRAM is marginal (1.44x vs 1.10x); the
          phase sign equals the null; a physical magnitude channel at r (E196).
branch_lg the poly(log N) branch: L=8/16/32 bins 0.86/0.72/1.58 against
          nulls 1.51/1.37/1.69; the r=64 signal does not compress; the O(r)
          wall holds (E197).
tlb       the TLB / page-table-walk timing: the orbit bin is 1.01x against
          the null 1.42x; the page-table walk does not carry the orbit; the
          physical channel set is exhausted (E198).
lift      the higher-order lift: products, squares, Fourier magnitudes, and
          the log-N bispectrum of the even table are identical for d and N-d;
          the lift classifier is 0.500; the even algebra closes the boundary
          (E199).
quad      the E68b I/Q quadrature sign: q=+1 for N=64..512; the candidate is
          0.500; the sign is a public bit; the public source is closed (E200).
btb       the branch-target-buffer timing: the orbit bin is 1.89x against the
          null 6.92x; the BTB timing is unstable; the BTB is a null (E201).
prefetch  the hardware-prefetcher timing: the orbit bin is 0.82x against the
          null 15.43x; the prefetcher does not carry the orbit (E202).
storebuf  the store-buffer / memory-disambiguation timing: the orbit bin is
          1.06x against the null 1.97x; the timing is unstable; the store
          buffer is a null (E203).
rsb       the return-stack-buffer timing: the orbit bin is 2.27x against the
          null 1.05x; the RSB is a second live predictor at r (E204).
rsb_log   the RSB compression: the L=16 (2 log N) bin is 6.22x against the
          null 1.14x; the L=8/32 are at their nulls; the RSB compresses the
          16-depth pattern to 2 log N (E205).
rsb_high  the RSB high bits: the L=16 bin is 1.26x against the null 1.29x;
          only the low-bit half compresses; the full 8-bit orbit is not a
          4 log N carrier (E206).
uop       the uop-cache / loop-stream timing: the bin is 2.60x against the
          null 2.98x; the uop/loop does not carry the orbit (E207).
rsb_mid   the RSB middle slice: the bin is 1.74x against the null 1.56x
          (1.12x, below the 2x gate); the middle slice is a null (E208).
rsb_odd   the RSB odd-bit slice: the bin is 3.11x against the null 0.94x
          (3.31x); the odd bits compress at 2 log N (E209).
rsb_even  the RSB even-bit slice: the bin is 0.48x against the null 0.77x
          (0.62x, below the 2x gate); the even slice is a null (E210).
qemu_arith the device mode 8 computes a^x mod N; the host writes only
          (N,a,M=512); r is recovered at N=15,21,35,77; the FFT
          resolution requires M=Omega(r); M=512 for r<=30 (E211).
qpe        the exact QPE at t=2n for N=15..323; dense and sparse agree;
          success 1.0 at 12..27 qubits; gate slope 2.832; the dense
          state is 2^(3n) (2.0 GiB at 27 qubits) (E212).
qpe_large  the sparse QPE at N=1023/2047 (30/33 qubits); r=10/11;
          success 1.000000/0.999999; 0.15/0.56 GiB vs 16/128 GiB
          dense (E213).
qpe_36_39  the C grouped FFT at N=4095/8191 (36/39 qubits); r=12/13;
          success 0.9999987/0.9999985; 0.56/2.25 GiB vs 1/8 TiB (E214).
rsa_ledger the RSA-2048 ledger: 4098 logical, 6-20M physical, 1.72e10
          model gates, 2^6144 dense, 2^4096 sparse (E214).
qpe_tape   the 45-qubit tape: 42/39/45 qubits, success 0.9999985;
           16.0 GiB tape, 77 min, 21.1 GiB RSS; the six-step I/O is
           the bottleneck; the 48q packed tape is cancelled (E215).
kloosterman the Kloosterman pre-fold phase: small-N live (z 3.61..9.87);
          24-bit null (z -0.74/-1.27); the channel is O(r), not
          poly(log N) (E218). See E215 for the cancelled 48q run.
algorithm the exact order route is the QPE (E116, O(N), 2^2048 at RSA, consumptive);
          classical routes are O(r)/O(sqrt r)/subexponential (E125/E127/E128/E136);
          SMT cost tracks r (E141); the learned model memorizes (E142).
gap       the public binding: a sender that does not know d must map a = min(d,N-d)
          and N-a to distinguishable carrier patterns. The 50.14 fixed point has the
          tunable oracle; the general instance does not.
```

Record: 206 experiments / 2840 checks / 2737 pass. The full ledger is
`reports/FINAL_WALL_REPORT.md` sections 6ca-6fs; the live phase is
`goals/SMALL_WALL_STATE.md`.
Generated view: `goals/STATE.generated.md` (do not edit).

## 1. What is being tested

A continuous dynamical system over constraint-satisfaction instances was proposed as a
computational substrate with an advantage over search. The programme tested that proposal,
mostly by trying to break it. Three lines survive, one is retired.

```text
dynamics     why the continuous flow fails, and what the failure is        active
Wall         what can and cannot be read out of a state, and why           settled as theory
trichotomy   orientation sample complexity: 1 / Theta(N/s^2) / infinity    proved
hardware     Phenom carriers (E144-E153) + audio cosine (E154/E155)         native; half hidden not live; oracle N=4096
FORMULA/QEC  a functional form for suppression laws                        retired
```

The central empirical claim is not that the substrate works. It is that the obstruction is
the **update rule**, not the energy function, and that the update-rule advantage is a
small-instance effect.

---

## 2. Established facts

| fact | level | evidence | where |
|---|---|---|---|
| the obstruction is the update rule, not the energy | L5 | both energies fail under a Gaussian proposal and both succeed under sign flips; proposal effect `p ~ 2e-6`, energy effect `p = 1.0 / 0.63`; at 40,000 sweeps Gaussian 0.010 against sign-flip 0.620 | `RESULTS_3BODY.md`, `E7_gaussian_clause_n126_s40000.json` |
| coordination in general does not close the 4-body gap | L5 | block2/4/8, defect and PT 0/400 at 20,000 against sign-flip 12/400, Fisher p=4.5e-4 | E9 files, `RESULTS_MOVE_REPAIR.md` |
| the witness is a saddle, not an attractor | L5 | 43 positive-real Jacobian eigenvalues; raw `|dv| = 1.0` on all 128 coordinates; the clamp manufactures the fixed point | `DELIVERABLE_2_NEGATIVE.md` s6 |
| defect heterogeneity is sufficient for the coupling effect | L5 | one clamped coordinate on the bare cycle, no added edge: `0/20 -> 20/20`, Fisher `p < 1e-4`; pin `+1.0` vs `+0.5` indistinguishable, `p = 1.00` | `E1_local_field.json` |
| the effect is not dynamics-specific | L5 | under the sampler: `k=1` 0.974, `k=48` 0.573, Fisher `p = 2.1e-117` | `E2_coupling_sampler.json` |
| the 5,000-sweep rate falls with arity | L5 | 2/3/4-body: 0.820, 0.095, 0.010 at 5,000 sweeps | `E3_4BODY_energy.json` |
| that fall is a horizon effect at 3-body | L5 | n=126: 0.090 at 5,000 (matches 0.095), 0.175 at 10,000, 0.375 at 20,000, **0.620 at 40,000**; median first hit 16,378 sweeps | `E5_horizon_n126_s40000.json` |
| the size fall is also a horizon effect | L5 | n=252: 0.005 at 5,000, 0.015 at 10,000, 0.050 at 20,000, **0.155 at 40,000**; median first hit 25,806 sweeps | `E5_horizon_n252_s40000.json` |
| at a matched 40,000-sweep horizon, size costs about 4x | L5 | 0.620 at n=126 against 0.155 at n=252 | the two E5 files |
| the 4-body is horizon-limited too | L5 | 0.010 at 5,000, 0.015 at 10,000, 0.025 at 20,000, 0.055 at 30,000, **0.095 at 37,500** (partial; 40k hit the wall-clock limit) | `E6_horizon_n128_s20000.json`, `E6_horizon_n128_s37500_partial.json` |
| the arity gap is 6-15x, not a fixed law | L5 | 9.5x at 5,000 (0.095/0.010), 15x at 20,000 (0.375/0.025), ~6.5x at ~40,000 (0.620/0.095) | E5/E6 |
| the Gaussian arm is at zero at 4-body too | L5 | 0/200 at 20,000 sweeps, against 0.025 for sign flips; arity-independent at this budget | `E8_gaussian_4body_n128_s20000.json` |
| the preparation hinge is a trichotomy | theory | fold-even public data (DPI), classical orientation, DCP; case 3 is a dual preparation hardness, not a DCP reduction; N=5,7,9 check passes | `PREPARATION_HINGE.md` |
| the readout boundary is a continuum | theory | visibility eta: `Theta(N/(eta^2 s^2))` at matched variance, `Theta(N^2/(eta^2 s^2))` at unit variance; N=101 check | `READOUT_BOUNDARY.md` |
| the chiral readout is a measured fourth case | L4-5, source | fixed d-independent chiral array: AUC 0.609/0.507/0.582/0.508; no poly M*; independent B1 Theta(N); structured Kuperberg 2^{O(sqrt n)} | `READOUT_BOUNDARY_CHIRAL.md` |
| the case-3 oracle is ill-posed | proof | unitary extension public; measurement success = preparation overlap; both reduce to P | `PREPARATION_VS_DCP.md`, `RESULTS_CASE3.md` |
| thermal-time failure is generic in the TFIM | L5 | n=6,8,10; `|A|`=1..4; beta=0.5..2; 32 of 36 cells above 1.0 | `T1b_modular_grid.json` |
| "8x per arity step" and "10x per doubling" | **withdrawn** | fixed-budget readings; 3-body reaches 0.620 at 40,000 and 4-body 0.025 at 20,000 | this file, Q1 |
| boundary thermal time fails for the TFIM chain | L5 | `D` grows with `beta*t` from 0.06 (`beta=0.5, t=0.1`) to ~1.3; 14/36 grid cells above 1.0; full-system boundary `D=0`; `h=0` also fails (1.12) | `T1_modular_flow.json`, `T1b_modular_grid.json`, `T1c_commuting.json` |
| the coupling regularity replicates | L5 | 2-body 3 cells, `p < 1e-4`; 3-body `p = 1.9e-16` | batch B, `RESULTS_3BODY.md` |
| the Wall separates readout from preparation | theorem | readout is an intensity-instrument statement; preparation is a data-processing statement | `THE_WALL_report.md` |
| the orientation trichotomy | theorem | 1 copy / `Theta(N/s^2)` / infinite; sympy checks V1-V4 exact | `E_TRICHOTOMY.md` |

Two claims are deliberately capped:

```text
"sufficient" not "necessary"   E1 does not show the hub works only through heterogeneity
"small-instance phenomenon"    withdrawn: the 3-body rate reaches 0.620 at 40,000 sweeps;
                               the effect is a mixing-time scaling, not a capability cap
```

---

## 3. Withdrawn, closed, do not redo

```text
27 claims withdrawn                 table in DELIVERABLE_1_METHODS.md s4
12 of 27 catchable by six checks    gate: test_six_checks.py; the paper's own 24/27 was
                                    itself withdrawn to 12/27
foliation search                    V21 sampled 100, V22 tested transfer, answer was no
{d, N-d} closure holonomy           circular by construction
parity hardness                     the parity family is the simplest XORSAT member (a cycle);
                                    no hardness conclusion can rest on it
clamp ablation                      removing the clamp removed saturation (0.797 -> 0.000)
                                    and the flow still failed 0/15
energy ablation                     closed; the sampler is the variable
"24/27"                             wrong; 12/27 is the computed figure
```

Also closed: the no-clamp analog/Phenom hope for the clause flow. The clamp was not the
cause; the update rule was.

---

## 3b. Move repair goal (closed)

Pre-registered `4e4f71878` before any chain ran. Question: can a better move reach 0.095
at 4-body, n=128, by 10,000 sweeps, where sign flips need 37,500?

```text
arm        5,000   10,000   20,000   notes
signflip   0.000   0.003    0.030    12/400, reproduces E6 0.025 (p=0.801)
block2     0.000   0.000    0.000    0/400
block4     0.000   0.000    0.000    0/400
block8     0.000   0.000    0.000    0/400
defect     0.000   0.000    0.000    0/400, registered unconditional heuristic
pt (4x100) 0.000   --       --       0/400 at 5,000; shortened, not a 20k result
ptv        0.000   0.003    0.007    3/400 at 20,000
```

Decision: no registered move reaches 0.05 at 20,000. Block/defect 0/400 (p=4.5e-4 vs
baseline); PT 3/400 (p=0.034). The 4-body landscape binds the tested moves; the "move
type" claim is arity-limited. Coordination in general is not the missing ingredient. The
update-rule effect is about the proposal's local shape.

Qualifications: the defect arm is the registered unconditional heuristic, not defect
guidance in general; a greedy descent variant is a follow-up. PT was shortened and cannot
be read at 20,000.

Secondary thread, case 3: `papers/PREPARATION_VS_DCP.md` corrects the earlier
`P => DCP` claim, which is vacuous (it assumes the DCP solver it claims to derive).
The correct relation: inversion of f => P; P + DCP => inversion of f; neither P => DCP
nor DCP => P. The stated oracle is ill-posed: the unitary extension is a public
Fourier-basis CNOT (the question is P); the measurement extension succeeds with the
preparation overlap (the question is P). A classical-query separation holds; the full
quantum-query separation is equivalent to P hardness, not a DCP consequence. No
construction.

## 3c. Repo assets relevant to the Wall

The construct-side campaign at `7_decoder/50_phase_bm_cpu/50_6_fixed_point_substrate/` is
ahead of the audit's readout note and must not be repeated as if new.

```text
TERMINUS.md                    absent-quadrature closure: public data is real/even,
                               the sin quadrature is zero; the even fold-answer is free
06_superradiant_sieve/         chiral readout loophole: AUC > 0.5, no poly crossing,
                               Kuperberg 2^{O(sqrt n)} at best
02_fold_audit/ + stage3/       no-smuggle gate: random-private-fold and d<->N-d
                               invariance; reuse for any future orientation claim
14_noncollapse_frontier/       build-first OrbitState path; Small Wall protocol; C code
50_1_subthreshold_msr/         VRM route and external-observability plan; blocked on
                               probe and scope
```

What it changes: the readout boundary has a measured chiral fourth case; the construct
side is measured-closed at the orientation boundary; the only open items are the dihedral
lower bound and a physical re-evaluation requiring d. A readout escape is not a
preparation crossing.

Branch survey (`reports/BRANCH_SURVEY.md`): all refs checked at `b5f4ef6da`; no commit
adds `small_wall_crossed: true` or `distinct_phase_resource_established: true`. The
audio/dihedral lines are explicit no-gos; the closest are the chiral readout (subexp) and
the exact-product phase direction (a flow mechanism, not a crossing). Do not repeat the
tested lines.

## 3d. Destroy-the-wall goal

Pre-registered `f3675f5ae` for both doors.

```text
Track A, physical hidden phase   RUN natively on the Phenom (E144-E153); the
                                 phase channel live (E151); native half hidden
                                 not live (E153 0.611); E152 Wine is a
                                 compatibility artifact. Native Linux only.
Track A2, analog cosine oracle    RUN on the E40 chain at N=1024 (E154) and N=4096
                                 (E155); the ACZ recovers d in 3/4 queries vs 256
                                 for the scan; the orientation bit remains absent.
Track A3, compressed orbit QPE    RUN at 2048 bits (E156); a small-order public base
                                 (r=64/256/1024) is factored with M*r <= 2^21
                                 amplitudes; the random-base null is 2038 bits.
Track A4, blind phase source      RUN (E157); recovery fails below M~r and K~r,
                                 passes at/above; the random-base null is 2038 bits.
Track A5, fixed-budget random      RUN (E158); E85 T=18/20/22 fails; E156 full orbit
                                 and Kitaev c/r control pass; the 2^2038 phase
                                 source is not prepared.
Track A6, native arithmetic phase RUN (E159); E151 channel at n=8 follows the sender
                                 phase for small, large, and random null; no
                                 arithmetic binding.
Track A7, carrier-state phase    RUN (E160); small-order arithmetic concentrates;
                                 random-base arithmetic matches the random null.
Track A8, parity phase           RUN (E161); small-order parity concentrates;
                                 random-base parity not concentrated; overlap 0.0305.
Track A9, inverse relation        RUN (E162); small invsum/invbit 0.0058305/0.0119922;
                                 random 1.181e-5/2.292e-5; overlap 0.010958.
Track A10, fold/coset relation   RUN (E163); small foldeven/foldbit 0.00481788/
                                 0.00653379; random 1.45476e-5/1.43726e-5; family closed.
Track A11, pattern carrier        RUN (E164); R=0.0338/0.0587/0.1191; the pattern
                                 rotation is not tracked; the small-order control fails.
Track A12, cache/address pattern RUN (E165); arith 266.84 vs null 295.69, -28.85;
                                 at the none/compute floor; layout artifact.
Track A13, audio tape           RUN (E166); zero live; read 2.81/2.44/3.11 rad;
                                 restore 0.32/0.31/0.40; naive tape not stable.
Track A14, dual-reference tape  RUN (E167); read 1.64/2.93/2.61 rad; restore
                                 0.25/0.16/0.50; interpolation does not recover the data.
Track A15, long-cell tape       RUN (E168a); read 1.02/1.36/1.87 rad; restore
                                 0.09/0.29/0.05; the absolute read is still distorted.
Track A16, time-reversed tape   RUN (E168b); read 2.02/2.10/2.46 rad; restore
                                 0.12/0.04/0.11; residual passes, read does not.
Track A17, single-tone tape     RUN (E169); read 0.0691/0.0693/0.0609; restore
                                 0.0316/0.0188/0.0447; the flat-read gate passes.
Track A18, FM sideband tape     RUN (E170); read 0.0852/0.0354/0.0446; restore
                                 0.1044/0.0249/0.0382; the folded phase reads.
Track A19, public depth-1      RUN (E174); read 0.0654/0.0565/0.0490; restore
                                 0.0257/0.0542/0.0197; the full circle reads.
Track A20, odd-harmonic fold   RUN (E174); n=1 delta pi, n=2 0, n=3 pi; the
                                 selecting bit is carried by the odd harmonic.
Track A21, small-N mod cell    SIM (E175); N=15 period 4, N=35 period 12; readout
                                 exact; null 0/200; the external build is optional.
Track A22, tape capacity       RUN (E176); small r fit and read; random base 2^2044
                                 cells vs 2^20, gap 2024 bits; null no period.
Track A23, dihedral coset      RUN (E177); one coset 0.020; T=16 0.915; T=32 0.995;
                                 null 0.010; tape restores; the wall is compute.
Track A24, dihedral budget     RUN (E178); full 1.000; poly budget 0.305/0.225/0.125;
                                 null at chance; the tape restores; the wall holds.
Track A25, relaxation          RUN (E179); matches full 1.000; state 2N; n=21 needs
                                 2^23 vs 2^20; the tape restores; O(N), no crossing.
Track A26, 50.14 fixed point    RUN (E180); O(1) state; forward 61/116/274 steps;
                                 the tape restores; the wall is the substrate/time.
Track A27, QEMU tape           RUN (E181); fixed 97/211/377; steps 96/210/376;
                                 every tape restores in guest RAM; the null is not
                                 the target; the substrate runs on the machine.
Track A28, qemu_phase_tape     RUN (E182); fixed 97/211/377; null 179; SHA equal;
                                 RESTORE clears; 24/24.
Track A29, coupled relax      RUN (E183); ring 51, random 13, null 35; the coupling
                                 is not the carrier; 12/12.
Track A30, weak-bias EBM      RUN (E184); public 1.000, random 0.180; the coupling
                                 is the carrier; 11/11.
Track A31, CXL EBM tape       RUN (E185); public 1.000 at N=64..1024; random
                                 0.160..0.035; O(N^2) wall at N=2048/4096; 32/32.
Track A32, factored/sparse    RUN (E186); factor 1.000 to N=2048; sparse c=4
                                 0.996..1.000; random 0.012..0.117; 155/155.
Track A33, hidden factor      RUN (E187); public 0.50, random 0.50, oracle 1.00;
                                 the selection is information-absent; 44/44.
Track A34, winding            RUN (E188); oracle +d/-d at 1.00; scan +d at
                                 0.50; even/sign/alg/random 0.50; 56/56.
Track A35, public prep        RUN (E189); E68b r recovered; all public 0.50;
                                 oracle 1.00; the orientation bit is absent; 76/76.
Track A36, secret oracle      RUN (E190); secret +d/-d at 1.00; public 0.50;
                                 the line is closed at the information boundary; 52/52.
Track A37, 50.14 no-go         RUN (E191); forward d/+d, backward N-d/-d; fixed
                                 and random 0.50; secret 1.00; 55/55.
Track A38, closure            RUN (E192); 88 public 0.50, 8 secret 1.00, even
                                 tables; the model is closed; 13/13.
Track A39, Phenom secret      RUN (E193); native amplitude 0.476..0.571; phase
                                 0.98 sender label; hybrid 0.571/1.00/0.548; 11/11.
Track A40, native phase       RUN (E194); constant sender sign; 0.595/0.333
                                 predicted-class; oracle 1.00; random 0.502; 10/10.
Track A41, operand PDN        RUN (E195); orbit bin M/r at the noise floor;
                                 null 0.49x; oracle 1.00; random 0.562; 8/8.
Track A42, DRAM/branch        RUN (E196); branch bin M/r 4.68x vs null 0.73x;
                                 DRAM marginal 1.44x; oracle 1.00; 11/11.
Track A43, log-N branch       RUN (E197); L=8/16/32 bins 0.86/0.72/1.58 vs
                                 nulls 1.51/1.37/1.69; no compression; 9/9.
Track A44, TLB                RUN (E198); orbit bin 1.01x vs null 1.42x;
                                 the page-table walk is a null; 7/7.
Track A45, lift               RUN (E199); features identical for d/N-d; lift
                                 0.500; oracle 1.000; random 0.504; 10/10.
Track A46, quadrature         RUN (E200); q=+1 for N=64..512; candidate 0.500;
                                 oracle 1.000; random 0.508; 15/15.
Track A47, BTB                RUN (E201); orbit bin 1.89x vs null 6.92x; the
                                 BTB is unstable; oracle 1.00; 8/8.
Track A48, prefetcher         RUN (E202); orbit bin 0.82x vs null 15.43x; the
                                 prefetcher is a null; oracle 1.00; 8/8.
Track A49, store buffer       RUN (E203); orbit bin 1.06x vs null 1.97x; the
                                 store buffer is a null; oracle 1.00; 8/8.
Track A50, RSB                RUN (E204); orbit bin 2.27x vs null 1.05x; the
                                 RSB is live at r; oracle 1.00; 8/8.
Track A51, RSB log-N          RUN (E205); L=16 bin 6.22x vs null 1.14x; the
                                 RSB compresses to 2 log N; 8/8.
Track A52, RSB high bits      RUN (E206); bin32 1.26x vs null 1.29x; only the
                                 low-bit half compresses; 8/8.
Track A53, uop/loop           RUN (E207); bin32 2.60x vs null 2.98x; the
                                 uop/loop is a null; oracle 1.00; 8/8.
Track A54, RSB mid            RUN (E208); bin32 1.74x vs null 1.56x;
                                 below the 2x gate; 8/8.
Track A55, RSB odd bits       RUN (E209); bin32 3.11x vs null 0.94x;
                                 the odd bits compress at 2 log N; 8/8.
Track A56, RSB even bits      RUN (E210); bin32 0.48x vs null 0.77x;
                                 below the 2x gate; 8/8.
Track A57, device modpow      RUN (E211); mode 8 computes a^x mod N; r at
                                 N=15,21,35,77; M=512; resolution Omega(r); 20/20.
Track A58, QPE scaling        RUN (E212); success 1.0 at 12..27 qubits;
                                 gate slope 2.832; dense wall 2^(3n); 16/16.
Track A59, QPE 30/33 qubits   RUN (E213); r=10/11; success 1.0/0.999999;
                                 sparse 0.15/0.56 GiB vs dense 16/128 GiB; 10/10.
Track A60, QPE 36/39 + ledger RUN (E214); r=12/13; success 0.9999987/5;
                                 sparse 0.56/2.25 GiB vs dense 1/8 TiB; 14/14.
Track A61, Kloosterman phase   RUN (E218); small-N live z 3.61..9.87;
                                 24-bit null z -0.74/-1.27; 7/7.
Track A62, 45q tape           RUN (E215); 42/39/45 qubits; 16.0 GiB tape;
                                 77 min; 21.1 GiB RSS; 7/7.
Track B, theoretical door        no-go in the public-data model. DCP is the READOUT
                                 door; a poly DCP algorithm consumes a state that
                                 already carries the orientation and does not prepare
                                 it. Candidate map by f: poly-invertible -> case 2;
                                 quantum-hard -> case 3, open; fold-even -> case 1,
                                 impossible by DPI. Classical-query bound
                                 Omega(sqrt(N)); N=5,7 check PASS.
```

The only open crossing route is a non-public physical preparation (Track A) or a
quantum-query algorithm for P. `papers/TRACK_B_NO_GO.md` records the candidate survey
and the no-go.

## 3e. Canon frame

The Canon (`Documents/Shizzle/AGI/AGS/CAT_CAS/Core/Canon/`) is now the organizing frame:
the Wall is the boundary operator `W: X -> X/~`; entropy is the boundary bandwidth; the
algorithm is the shadow; catalysis is the hologram. Three modes: representation (the
orientation fold), access (the hidden quadrature), computational (lattice/DCP).

The orientation wall is a **representation** wall, not a computational one. The audit's
DCP/preparation work was the computational mode misapplied; the move repair measured a
computational wall; the chiral readout reads a channel already present. The right
experiment is the closure/holonomy test: carry the OrbitState unresolved, run the catalytic
loop, and ask whether the closure invariant differs for `d` and `N-d`.

`experiments/catalytic_closure_test.py`, N=5,7: the fold-even loop has the same invariant
for both orientations (FAIL_CHANCE); the hidden loop has the opposite invariant
(FAIL_SMUGGLE); the tape restores to ~1e-16 either way. PASS. This is the representation
wall at the loop level; the only crossing is a boundary-bandwidth expansion.

Canon note: `papers/CANON_ALIGNMENT.md`.

### 3f. The entropy budget: what the wall is made of

`papers/ENTROPY_BUDGET.md`, `experiments/E10_entropy_budget.py`. 69 checks, all pass,
exit 0, output in `experiments/E10_entropy_budget_output.txt`.

A binary carrier that the public projection does not contain satisfies, identically,

```text
I(o; x) + H(x|o) = H(x) = 1 bit
```

so the wall has units. **`H(x|o)` is the wall**: the conditional entropy of the carrier
given the hidden variable. A carrier deterministic given `o` has `H(x|o) = 0` and the
wall is transparent; a carrier maximally mixed given `o` has `H(x|o) = 1` and the wall is
opaque. Every bit of carrier noise is a bit of wall.

Two controls carry the result.

1. **Entropy is not the currency.** Two carriers differing by 0.18% in noise floor:
   `eps=0.05` gives `I(m=31) = 0.035573`; `eps=0.00` gives `0.000000`. One transmits,
   one transmits exactly nothing. A maximally entropic carrier is the **most opaque**
   one when its entropy sits in the orthogonal quadrature. The wall's currency is
   entropy **aligned with the excluded channel**; the wall is the misaligned remainder.
2. **Catalysis gives free readout, not free information.** The catalytic gate is
   diagonal in the carrier's readout basis, so restoration is exact (trace distance
   `2.2e-16`, entropies identical, net change 0). But one carrier read 31 times gains
   `+0.000000` while 31 independent carriers gain `+0.417967`. The correlation is reused,
   never multiplied.

So catalysis buys a zero-cost, exactly restored, reusable read of the carrier. It does
**not** raise `I(o; x)`. `I(o; x)` is moved by **preparation**, and preparation is what
the wall excludes. That is the obstruction in one line, and it explains why the DCP and
move-repair programmes could not move it: the anti-amplification control says there was
nothing there to find.

**The measurable target for Track A.** The statistic is `z = eps * sqrt(m)`, so
`m = (z/eps)^2` independent carrier windows:

```text
  eps        z=3        z=5          z=8
 0.05       3600      10000        25600
 0.10        900       2500         6400
 0.20        225        625         1600
 0.40         57        157          400
```

A Phenom carrier run with 10,000 independent windows showing `eps >= 0.05` at 5 sigma is
a crossing candidate; the same run showing `eps = 0` at that resolution is a clean
quantitative negative. Either is a result.

**Did this cross the wall? No, and no software loop can.** The `0.447017` bits at
`eps=0.20, m=31` is a conditional, not a measurement: `eps` is an input. The
preparation space of a closed simulation is exhaustive, and there is no fourth case:

```text
                        source   I(o; x)   source audit
    S0  nothing (independent coin)  0.000000          clean
   S1  public projection c(d) only  0.000000          clean   c is bit-identical in each pair
               S2  hidden scalar d  1.000000   FAIL_SMUGGLE
              S3  physical carrier       n/a            n/a
```

Either `I(o; x) = 0`, or the source audit fires. A crossing needs a preparation that
reads neither the public projection nor `d`, whose correlations come from outside both.
That is the physical carrier, and it is Track A. The software route is closed, not
deferred, and that closure is what makes the hardware question sharp.

### 3g. The wall is per-channel: product-torus budget

`experiments/E11_product_torus.py`, 20 checks, all pass. The Canon says the object is a
product torus carrying several phase relations. Putting `k` fold channels on the carrier
gives three answers, and they are the same structural fact.

```text
additivity      I(o_1..o_k; x_1..x_k) = sum_i I(o_i; x_i)      no cross term
                0.20x4 predicted 0.116198, measured 0.118023
pooling         channel 1 at eps=0.80 moves channel 2 by -0.000544
                a blind channel stays exactly blind
cap             each channel carries 1 bit; k folds need k aligned channels
restoration     trace distance 0.0e+00 at k=1,2,4: the gate is diagonal in
                every readout basis, so the catalytic property composes
windows         k folds at 5 sigma needs k x 10,000 windows; they do not pool
```

So the wall is not one budget. It is **one budget per relation**. Entropy does not
migrate between channels, and a binary carrier cannot serve two folds: it has one bit,
and that bit is either aligned with a relation or it is wall.

### 3h. The wall is universal: one involution, not two

`experiments/E12_fold_universality.py`, 54 checks, all pass. The lab had two walls on
the books: the orientation fold `d ~ N-d` and the period-finding fold `j ~ r-j`. They
are the **same map**.

```text
C1  gcd(a^j - 1, N) = gcd(a^(r-j) - 1, N)     634 (j, r-j) pairs, 0 mismatches
    reason: a^(r-j) - 1 = a^(-j)(1 - a^j), and gcd(a, N) = 1
C2  p_m = p_(N-m)                             worst gap 2.8e-16
```

Therefore the DCP/factoring asymmetry is **not complexity**:

```text
task           answer needed        channel    wall
factoring      {gcd}: fold-even     retained   passes
orientation    o: fold-odd          excluded   blocks
```

Factoring does not escape the wall. It never asks for the excluded channel. That single
identity replaces a large amount of complexity-theoretic speculation, and it is why the
readout side of this audit kept finding that it could read everything except the
orientation.

### 3j. The phase-native wall: S^1, not a bit

`experiments/E13_phase_native.py`, 37 checks, all pass. Every earlier harness was
bit-native; the Canon is torus-native. Rebuilt on `S^1`:

```text
involution   sigma: phi -> -phi (mod 2 pi)
fixed points 0 and pi                    <- exactly the two bit values
quotient     S^1/sigma = [0, pi], cos is the coordinate
antipodal    phi -> phi + pi flips BOTH channels; sigma flips one. only sigma is
             the wall. pi is cancellation, not identification.
closure      gamma(1) - gamma(0) = 2 pi w
winding      fold-odd. |w| retained, sign(w) excluded
```

`|w|` is the public channel and `I(sign w ; |w|) = 0` exactly. The carrier is a von Mises
phase around `o*pi/2`, and it reproduces the bit budget exactly: at `kappa = 0` the phase
is maximally entropic (`h = log 2 pi` nats) and carries 0 bits; `I` is monotone in
`kappa` and matched by MC at every value. **The bit model was the two-element shadow of
the phase theorem.** The excluded quantity on `S^1` is the direction of the winding,
which is the Canon's "memory of continuous traversal" pointing the wrong way.

### 3k. The catalytic condition: commute with the readout

`experiments/E14_catalytic_condition.py`, 31 checks, all pass. E10 and E11 *assumed* the
gate is diagonal and therefore free. E14 tests it:

```text
D = 0  <=>  [U, Z_C] = 0  <=>  the loop is diagonal in the readout basis
```

Sweeping `alpha` from diagonal to fully off-diagonal:

```text
  alpha  commutes  disturb D  I(o; L)  extract/cap
  0.000      True  0.000e+00  0.029049     1.000000
  0.500     False  4.794e-02  0.022337     0.768945
  1.000     False  8.415e-02  0.008440     0.290529
  1.571     False  1.000e-01  0.000000     0.000000
```

A clean tradeoff: the diagonal loop extracts everything at zero cost, every
off-diagonal loop pays in disturbance, and the fully off-diagonal one destroys the
carrier to learn nothing. And no loop over 1681 gate configurations exceeds the
carrier's content, so E10's anti-amplification observation is now **derived**.

### 3l. General alphabet, general prior, sequential choice

`experiments/E15_general_case.py`, 19 checks, all pass.

```text
alphabet      I + H(x|o) = log2 K, exactly, for K = 2,3,4,8
prior         H(o) caps the budget, so a uniform prior is the worst case and every
              window count here is an upper bound
sequential    early stopping buys READS, not information: 5.7 reads instead of 12 at
              equal accuracy (0.988 vs 0.992)
correlation   n_eff = 1/Var(mean), exact for AR(1). at rho = 0.8, 64 windows are
              worth 7.6 independent ones. the familiar m(1-rho)/(1+rho) is its
              large-m limit and is 7 per cent optimistic at that size.
```

The correlation result adds a hard requirement to the pre-registration: a run must report
`n_eff`, not the raw window count. 10,000 raw windows at `rho = 0.8` is 1,182 effective
windows and has not met the bar.

### 3m. Representation or access: the diagnostic

`experiments/E16_access_vs_representation.py`, 13 checks, all pass. The taxonomy was
being asserted. It is now decided by explicit collision on the channel vector:

```text
N=5   d=1  fold=4  c equal True  s opposite True  collision YES
N=7   d=1  fold=6  c equal True  s opposite True  collision YES
N=11  d=1  fold=10 c equal True  s opposite True  collision YES
```

One public vector carries two different odd vectors, so no function of the public channel
produces the odd channel. **The orientation wall is a representation wall by proof, not
by assertion.**

That yields the diagnostic the record did not have:

> A readout that works proves the wall was **access**. A wall no readout can beat is
> **representation**, and its only crossing is a new preparation.

Every readout in this audit that returned orientation was reading data it already had.
That is access mode, and it is why the orientation wall never yielded to one.

### 3q. Not a crossing: the wall is a projection. E10 section 11 was wrong.

`experiments/E18_projection_test.py`, 13 checks, all pass.

E10 concluded that a closed simulation has no crossing because it enumerated three
sources: the projection (blind), the hidden scalar (smuggle), and the physical carrier
(unavailable). It forgot the fourth, and it is the one that matters:

```text
S3'  THE OBJECT ITSELF, beyond its declared projection     I = 1, audit clean
```

`d` is a number and reading the number is cheating. **The instance is not a number.** The
projection `c` is only part of it. Reading the object more finely than the projection is
a measurement, not a smuggle.

The identity, exact at N=15:

```text
integer lattice   t_d(k) + t_(N-d)(k) = 2 t_d(k)       6.0e-15     blind
half lattice      t_d(k+0.5) + t_(N-d)(k+0.5) = 1      0.0e+00     crossed
```

On the integers the two orientations are the same function, exactly. One half-step away
they are reflections about 1/2 and sum to exactly 1. The odd channel is the deviation
from 1/2, and it lives between the samples.

```text
                      source   points   accuracy   ties      I
  public projection only          15     0.500000   4000   0.0000
  the object (half lattice)       15     1.000000      0   1.0000
```

Every integer-lattice trial is a **tie**: the two orientations give bit-identical data.
Off the lattice, 1.000000 with no ties. `decide(points, samples, sigma)` has no parameter
for the true `d` and enumerates candidates from the public modulus alone, so the reading
comes from the object.

With noise the crossing costs E15's budget exactly:

```text
  sigma  acc(1 pt)     eps1   m z=5   acc(m)
  0.000   1.000000 1.000000      25   1.0000
  0.400   0.758000 0.516000      94   0.9725
  0.900   0.623250 0.246500     412   0.9850
```

Shuffled null 0.4978. Object restored to trace distance 0.0e+00.

**This is not a crossing.** A projection is a lossy summary by definition, and
recovering what the summary dropped is not an achievement. The wall claim was never "the
object cannot carry it"; it was "the public data cannot carry it", and that stands.
E16 proved it by collision: no processing of `c` yields the orientation.

The conclusion is the dichotomy:

```text
D = 0    the wall is real, and uncrossable at any budget
D > 0    the wall was never real, and "crossing" is just measuring
```

There is no case with both a wall and a crossing. What E18 does establish is the
negative: E10's claim that no software loop can read the orientation is withdrawn,
because it forgot the object.

### 3r. The bridge: .holo objects compose, along an equivariant link

`experiments/E19_bridge.py`, 33 checks, all pass. Every earlier harness asked a readout
question. This one asks the Canon's: does the output of a `.holo` computation remain a
`.holo`, so the geometry is carried between stages and the collapse happens once?

```text
       N  |prod|   gcd_1   gcd_2   gcd_prod   plain  linked
      15       4       1       3         -1   False    True
      35       4       5       5         -1   False    True
      77       4      11      11         -1   False    True
```

Inherited invariants compose over the plain product. Relational ones do not: they need
the link to commute with the fold, because a mixed pair inverts only one exponent. So a
bridge is a product along an **equivariant link**, not a free product.

```text
    stages  bit collapses  bridge collapses   Gamma
        16             16                 1   16.00
        64             64                 1   64.00
```

`Gamma = k`. A bit-typed pipeline crosses a boundary at every stage; the bridge crosses
once. That is leverage obtained by not collapsing, and it is why "use the `.holo` instead
of the factor" is an architecture rather than a slogan.

And the wall reads better this way: **the wall is the set of queries the bridge cannot
carry**, which is exactly the set whose answer varies across the orbit. Factoring's
answer is constant there (E12), so it passes. DCP's answer is the variation, so it stops.

### 3o. The fork is settled: each realization has a trace distance

`experiments/E17_realization_classification.py`, 53 checks, all pass. E16 left
access-versus-representation as a decision. It is not. The criterion is exact:

```text
o is physically exposed in realization R  <=>  D(rho_+, rho_-) > 0
```

`D` is the trace distance, i.e. the maximum distinguishing advantage over ALL
measurements. So `D = 0` is a **proof** that no instrument can help, at any budget.

```text
                    realization        D          mode     crossing
   grating, discrete (sampled)    0.000000  representation   no instrument can help
          grating, continuous     0.745356          access   declare the direct measurement
     S^1 winding loop, w != 0     1.000000          access   direction of a loop is physical
Phenom PDN, fold-derived workload 0.000000  representation   the drive cannot differ
   Phenom PDN, d-written workload 1.000000         smuggle   exposed by construction, caught
```

The numbers are exact:

```text
discrete     t_d(k) = t_(N-d)(k) at every integer k, to 1e-15.  D = 0.
continuous   <t_d|t_(N-d)> = 2/3 for EVERY N and d, so D = sqrt(5)/3 = 0.745356.
             the cos terms integrate to zero over a full period; only the constant
             survives. closed form, not a fit.
winding      <gamma_w|gamma_(-w)> = 0 for w != 0, so D = 1.
```

### 3p. Why: the fold is aliasing on the integer lattice

```text
N=5, d=2 vs 3
     x       t_d(x)      t_(N-d)(x)   equal
   0.0     1.000000     1.000000      yes
   0.5     0.654508     0.345492      NO     <- the channel is the half-lattice
   1.0     0.095492     0.095492      yes
   2.5     1.000000     0.000000      NO     <- maximally distinguishing
```

The two functions agree on every integer sample and differ in between. The wall is the
sample grid. **The wall is representation exactly where the carrier is sampled and access
where it is continuous** - which is the Canon's own instruction made checkable:

> Replace the bit with pi. The bit is the sampling; the phase is the continuum. The wall
> lives in the sampling and dissolves in the continuum.

So the carrier tomography cannot return a bias for a fold-derived drive, and that is not
a limitation of the instrument: the drive cannot differ. The pre-registration now
requires the realization to be named before any measurement, because E17 says the answer
is decided by it.

### 3n. The map

`papers/WALL_MAP.md` is the navigation document: four regions, each pointing at the
harness that established it.

```text
mapped with evidence        the involution, the units, the exchange rate, the
                            catalytic loop, the product torus, the software boundary
not mapped, closable        continuous phase carrier (the frame is S^1, the model is
                            Z_2), k-ary alphabet, non-diagonal loops, adaptive
                            protocols, non-uniform priors, access wall in entropy units
not reachable in software   eps > 0 physically; entropy as ontology; the crossing
closed negatives            six lines, including factoring escaping the wall
```

The map, final:

```text
the wall's ALGEBRA    mapped and closed. 300 checks across 9 harnesses.
the wall's MODE       decided per realization by trace distance (3o).
the wall's PHYSICS    answered. it is a function of the realization, and every
                      candidate realization has its value. there is no unmeasured
                      number left under the line.
```

Two claims in the earlier draft of this section were wrong and are withdrawn:

```text
"every harness is bit-native; the next target is a phase carrier"
    WITHDRAWN. E13 rebuilt the wall on S^1 and found the bit model to be the
    two-element shadow of the phase theorem.

"the wall's physics is one number, no data"
    WITHDRAWN. There is no single number. D = 0 for a sampled grating and for a
    fold-driven PDN, D = sqrt(5)/3 for a continuous grating, D = 1 for a winding
    loop. The realization decides, and the decision is computed.
```

### 3s. Where the record actually is, 2026-12-01 (supersedes 3n-3r ordering)

Sections 3n to 3r are out of order and partly stale. This is the current state.

```text
E23  catalytic tape, topological read      WINDING read is O(L) shots, residue
                                           read is O(N^2). factor N. tape
                                           restored bit-exactly, 5000 reuses.
E24  the wall crossed with topology        WITHDRAWN. the write took d and
                                           wrote 2 pi d j / m, then read it back.
                                           E10 section 11 case S2.
E24  source audit                          the writer REFUSES every field a
                                           mathematical instance can supply,
                                           because every provenance contains d.
                                           an AST walk shows no d in the solver;
                                           the refusal comes from provenance.
E25  acceptance certificate                eight checks: bytes, pre-registration,
                                           capture, null, measurement, restoration,
                                           no-answer, independence. a SPEC, not a
                                           gate. see the note below.
E26  real capture, Phenom, before/after    three TSC captures under a pre-registered
                                           protocol. side channel eps 0.445 z 10,
                                           REFUSED on C8. winding 0 on every arm.
PHASE CARRIER SURVEY                       the machine DOES have a coherent
                                           carrier and the first version of the
                                           survey was wrong.
```

### The carrier, which is the one thing that changed

```text
plughw:2,0   residual 14.4176 rad   INCOHERENT   (ALSA plug layer resamples)
hw:2,0       residual  0.1028 rad   SMOOTH       (native 48 kHz)

carrier      60 Hz AC mains on the onboard HDA line input
400 s        +2.0315 turns read  ->  2 WHOLE TURNS from physical phase
max |step|   3.1117 rad against a half-turn threshold of 3.1416
```

So the substrate problem that was open all session is closed, on existing
hardware, with no parts. The winding read works on physical phase.

What it is not: the grid beating against the sound card crystal carries no
instance parameter. It is a carrier, not a crossing.

### Which artifacts are NOT process gates

Written down because this keeps getting confused:

```text
tools/frame_lint.py             a requested check. it runs in the hook. keep.
E25_certificate.py              a SPEC of what a physical field must show.
                                NOT a gate. do not refuse to iterate over it.
E26_capture.py                  a record of one capture. NOT a gate.
goals/PREREG_PHYSICAL_CAPTURE   a record of what was declared before that capture.
                                NOT a gate, and its lock file is deleted.
```

The process is one thing, in AGENTS.md section 0: iterate, break things, verify
after a crossing. Everything above is work product.

## 4. Open questions, ranked by value per hour

```text
Q1  Is the arity/size decay a horizon artifact?
    Every rung was measured at 5,000 sweeps. Larger instances may need more.
    ANSWER AT 3-BODY: both sizes are horizon-limited, and size delays rather than
    prevents. n=126 reproduces 0.090 at 5,000 (old value 0.095), then 0.175 at 10,000,
    0.375 at 20,000, 0.620 at 40,000. n=252 gives 0.005, 0.015, 0.050, 0.155 over the
    same horizons. At 40,000 sweeps the size ratio is about 4x, not the 19x that the
    5,000-sweep table implied. The old 0.095 and 0.010 were both truncation.
    AT 4-BODY: 0.010 at 5,000, 0.015 at 10,000, 0.025 at 20,000, 0.055 at 30,000,
    0.095 at 37,500 (partial; the 40,000 run hit the wall-clock limit). The 4-body is
    horizon-limited too. The arity ratio is 9.5x at 5,000, 15x at 20,000 and ~6.5x at
    ~40,000, so the gap is real but not a fixed 8x law. The size ratio falls from 19x
    at 5,000 to ~4x at 40,000.
    The first E5 attempt was invalid: its clause family was the complement of the
    solution set (see the parity trap below), so its 0/200 is withdrawn.
    If confirmed: withdraw "8x per arity" and "10x per doubling" as laws; restate as a
    budget effect and re-run the ladder at a matched effective horizon.
    If rejected: the decay survives an 8x budget and the central claim stands stronger.

Q2  Is defect heterogeneity necessary, or only sufficient?
    E1 clamped one coordinate. A hub with a balanced defect field but added edges would
    separate the two. If it still helps, edges contribute independently.

Q3  Why does arity hurt?
    Candidate: the defect field becomes less heterogeneous as the min is taken over more
    literals. Measurable directly: per-node defect spread vs success rate at each arity.

Q4  Can the flow be repaired?
    ANSWERED at 4-body for the tested moves: block 2/4/8, the registered defect heuristic
    and PT do not beat sign-flip (0/400 against 12/400 at 20,000, p=4.5e-4). The landscape
    binds. Open: a greedy defect descent, and a move that lowers the landscape barrier
    rather than adding coordination.

Q5  Does thermal time hold for any system at all?
    T1b maps the TFIM family: n=6,8,10, |A|=1..4, beta=0.5..2. 14 of 36 cells have
    D > 1.0, max 1.33; D grows with beta*t. The commuting limit also fails (h=0 gives
    1.12), so the failure is the reduction, not non-commutativity. The full-system
    boundary gives 0. A sign bug in the first T1/T1b/T1c (+ln rho instead of -ln rho)
    was caught by the full-system control; the corrected numbers are in
    RESULTS_MAPPING section 4.

Q6  Does the Gaussian arm also solve at a longer horizon?
    The energy ablation says Gaussian proposals fail at 5,000 sweeps while sign flips
    succeed. That is the paper's central "update rule, not energy" claim, and it was
    also measured at a fixed budget. E7 answers it: 0.000 at 5k, 0.005 at 20k, 0.010
    at 40k, against 0.620 for sign flips. E8 extends it: 0/200 at 4-body, 20,000
    sweeps, against 0.025 for sign flips. The artifact falsifier (p >= 0.05) did not
    fire; the qualitative claim survives the 8x budget and is arity-independent.

Q7  Hardware: is the 2.67 MHz component real?
    Needs a high-impedance probe on the CPU VRM output capacitor and a scope at >= 25 MS/s
    (100 preferred), 5-20 s, with the marker harness running. Route is read-only and
    human-approval-required. Blocked on hardware access.
```

---

## 5. Conventions and traps

These have each cost a run or a wrong number.

```text
E_clause sums over clauses     4 clauses per 3-body constraint, 8 per 4-body
E_triple sign alternates       + for odd arity, - for even; wrong sign minimises at the
                               wrong corners (caught once at n=8 before 1,600 chains)
parity of the clause family    a clause generated from assignment a is violated when v
                               matches a. For even-parity 3-XOR the clauses come from the
                               ODD assignments and accepted() checks EVEN. E5's first
                               version had this inverted, measured the complement of the
                               solution set, and returned 0/200 where the known value is
                               19/200. E5 now brute-forces n=6 before every run and
                               asserts energy-zero == accepted.
cyclic 3-XOR kernel            for n divisible by 3 the cyclic family has a 2-dimensional
                               kernel (period-3 sequences): rank n-2, 4 solutions. A
                               rank-lifting constraint is required for 2 solutions
n divisibility                 3 | n for 3-body closure, 4 | n for 4-body; n=126 and 128
                               are different families, not one family at two sizes
eigh on 1j*K                   not Hermitian; build e^{iGt} from eigh(G). This produced
                               D = 1e68 before the range assertion caught it
T1 dimensions                  modular flow acts on A then tensors with identity on B;
                               an 8x8 generator against a 256x256 observable is a bug
output naming                  tag result files by budget; a short-budget rerun once
                               overwrote the paper's JSON
sampler budget                 rates are budget-dependent; never compare two rates at
                               different sweep counts without saying so
```

Venvs: `numpy` in `/run/media/reneshizzle/860_1/AI/FreeToken-Inkling/venv`; `scipy` only in
`agent-governance-system/.venv-linux`; `sympy` in three venvs. No Lean toolchain anywhere.

---

## 6. File map

```text
question / status          goals/GOAL_V3.md
this file                  STATE_OF_KNOWLEDGE.md
Wall theory                papers/THE_WALL_report.md
methods / confounds        papers/DELIVERABLE_1_METHODS.md
negative result            papers/DELIVERABLE_2_NEGATIVE.md
trichotomy                 papers/E_TRICHOTOMY.md
batch 4 experiments        reports/RESULTS_BATCH4.md
mapping batch 5            reports/RESULTS_MAPPING.md
preparation hinge          papers/PREPARATION_HINGE.md, experiments/preparation_hinge_check.py
preparation case 3         papers/PREPARATION_CASE3.md (correction),
                           papers/PREPARATION_VS_DCP.md, reports/RESULTS_CASE3.md
destroy-the-wall goal      goals/PREREGISTRATION_DESTROY_WALL.md,
                           papers/TRACK_B_NO_GO.md
canon frame                papers/CANON_ALIGNMENT.md
closure test               experiments/catalytic_closure_test.py,
                           experiments/CATALYTIC_CLOSURE_check.json
entropy budget             papers/ENTROPY_BUDGET.md,
                           experiments/E10_entropy_budget.py,
                           experiments/E10_entropy_budget_output.txt,
                           experiments/E10_entropy_budget.json
product torus budget       experiments/E11_product_torus.py,
                           experiments/E11_product_torus.json
fold universality          experiments/E12_fold_universality.py,
                           experiments/E12_fold_universality_output.txt,
                           experiments/E12_fold_universality.json
the map                    papers/WALL_MAP.md
phase-native wall          experiments/E13_phase_native.py,
                           experiments/E13_phase_native.json
catalytic condition        experiments/E14_catalytic_condition.py,
                           experiments/E14_catalytic_condition_output.txt,
                           experiments/E14_catalytic_condition.json
general case               experiments/E15_general_case.py,
                           experiments/E15_general_case.json
representation vs access   experiments/E16_access_vs_representation.py,
                           experiments/E16_access_vs_representation_output.txt,
                           experiments/E16_access_vs_representation.json
realization classification experiments/E17_realization_classification.py,
                           experiments/E17_realization_classification_output.txt,
                           experiments/E17_realization_classification.json
projection test            experiments/E18_projection_test.py,
                           experiments/E18_projection_test_output.txt,
                           experiments/E18_projection_test.json
the bridge                 experiments/E19_bridge.py,
                           experiments/E19_bridge_output.txt,
                           experiments/E19_bridge.json
move repair goal           goals/PREREGISTRATION_MOVE_REPAIR.md, experiments/E9_move_repair.py
move repair results        reports/RESULTS_MOVE_REPAIR.md, experiments/E9_*_n128_s*.json
branch survey              reports/BRANCH_SURVEY.md
readout boundary           papers/READOUT_BOUNDARY.md, experiments/readout_boundary_check.py
readout chiral case        papers/READOUT_BOUNDARY_CHIRAL.md (repo source)
thermal-time grid          experiments/T1b_modular_grid.py, experiments/T1b_modular_grid.json
thermal controls           experiments/T1c_commuting.py, experiments/T1c_commuting.json
Gaussian arm 3-body        experiments/E7_gaussian_horizon.py,
                           experiments/E7_gaussian_clause_n126_s40000.json
Gaussian arm 4-body        experiments/E8_4BODY_gaussian.py (running)
3-body batch               reports/RESULTS_3BODY.md
claim ledger               papers/DELIVERABLE_2_NEGATIVE.md appendix B,
                           reports/RESULTS_BATCH4.md
harnesses + results        experiments/
reference verification     gates/verify_references.py, gates/REFERENCE_LOG.json
citation gate              gates/check_citations.py
six-checks gate            gates/test_six_checks.py, gates/CHECK_MAPPING.py
trichotomy algebra         experiments/E_TRICHOTOMY_verify.py
```

---

## 7. Next actions

```text
1  read E5/E6 output when the runs finish; apply the pre-registered decision rules
2  if either artifact is confirmed, re-run that axis at a matched effective horizon
   before writing another sentence about decay
3  Q3 is the cheapest new mechanism measurement: defect-field spread vs rate, no new
   instances, reuses the existing sampler
4  Q2 needs one new construction: a hub with balanced defects
```

---

## 8. What is overhead

The bibliographies, the citation gate, the claim-ladder formatting and the Lean question are
for a submission path that is not the current goal. They are committed, verified and
harmless; they are not where new knowledge comes from. New knowledge comes from Q1-Q4.

The one thing worth keeping from the submission pass: the discipline that every number is
tied to a file, and every withdrawn claim stays in the table.
