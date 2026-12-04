# Three Observers, No New Reference

- **Branch:** `codex/catalytic-quantum-universal-verification`
- **Date:** 2026-11-29
- **Status:** seventh pass; tests the three "new observer" proposals: a
  non-Hermitian exceptional point, spontaneous symmetry breaking, and the
  multiway-graph topology, on N = 15, 21, 35
- **Claim ceiling:** measured spectra, gaps, chiral areas, and readout costs.
  No claim that these are the only possible observers; no `P = BQP`, no
  `P = NP`.

## 0. What was asked

The previous pass showed that CTCs, retrocausal weak values, and catalytic
tapes all fail at the same even-projection wall. The remaining question is
whether a different *observer* can generate the odd reference that the public
data lacks. Three candidates:

- **D. Non-Hermitian / PT-symmetric observer.** Can an exceptional point (EP)
  act as a topological odd observable? Does the phase of the eigenvalue
  splitting encode `d` vs `N-d`?
- **E. Spontaneous symmetry breaking.** Can a reflection-invariant catalyst
  have two degenerate ground states, one for each orientation, and can an
  infinitesimal perturbation or a measurement history select the correct one?
- **F. Multiway-graph topology.** Can a topological invariant (winding,
  homology, adjacency eigenvalue) of the branching graph distinguish the two
  branches without presupposing `d`?

Short answer: no. Each observer is real, and each does something genuine, but
none creates the odd reference. The EP amplifies a fold-blind contrast; the
double well selects a branch by `sign(h_z)`, not by `d`; the graph's chiral
invariant cancels globally and requires a choice of cycle. The wall is not a
property of the Hermitian observer; it is a property of the public data.

## 1. Experiment D: the exceptional point

### D1. The 2x2 PT dimer

At the dominant gain site, the local non-Hermitian dimer is

```text
H(gamma) = [[ i*gamma, kappa ], [ kappa, -i*gamma ]]
```

with eigenvalues `+/-sqrt(kappa^2 - gamma^2)` and an EP at `gamma = kappa`. The
sweep (`kappa = 1`):

```text
gamma      |dE|     phase    cond(V)   overlap
0.00     2.00000    0.0000  1.000e+00 1.000e+00
0.50     1.73205    0.0000  1.732e+00 1.000e+00
0.90     0.87178   -0.0000  4.359e+00 1.000e+00
0.99     0.28213    0.0000  1.411e+01 1.000e+00
1.00     0.00000        --  8.056e+15 1.250e+00
1.01     0.28355    1.5708  1.418e+01 1.000e+00
1.10     0.91652   -1.5708  4.583e+00 1.000e+00
1.50     2.23607   -1.5708  2.236e+00 1.000e+00
2.00     3.46410   -1.5708  1.732e+00 1.000e+00
```

The EP is sharp: `cond(V)` jumps from `14` at `gamma = 0.99` to `8.1e15` at
`gamma = 1`. The splitting phase is `0` below the EP and `+/-pi/2` above it. That
is the PT-symmetry-breaking order parameter, a binary phase transition, not a
function of `d`.

### D2. Direct `d` vs `N-d`

The public even profile is identical at the two sites:

```text
N=15: g_even(d)=0.500672328, g_even(N-d)=0.500672328, |diff|=1.1e-15
N=21: g_even(d)=0.485915135, g_even(N-d)=0.485915135, |diff|=4.4e-16
N=35: g_even(d)=0.510764856, g_even(N-d)=0.510764856, |diff|=4.4e-16
```

The hidden odd profile is antisymmetric:

```text
N=15: g_odd(d)=+0.498453138, g_odd(N-d)=-0.498453138, sum=-3.3e-16
N=21: g_odd(d)=+0.507985854, g_odd(N-d)=-0.507985854, sum=0.0
N=35: g_odd(d)=+0.490430353, g_odd(N-d)=-0.490430353, sum=-8.9e-16
```

The 2x2 dimer at the even profile is literally the same Hamiltonian for `d`
and `N-d`:

```text
N=15: |dE|=1.731273774 both, phase=0.000000 both, cond=1.734 both
N=21: |dE|=1.748011992 both, phase=0.000000 both, cond=1.700 both
N=35: |dE|=1.719440912 both, phase=0.000000 both, cond=1.757 both
```

The dimer at the odd profile is `H(gamma)` vs `H(-gamma)`. The two are
isospectral: the splitting magnitude, the phase, and the condition number are
identical; only the right eigenvector swaps. The right-vector overlap between
the two orientations is `0.000000`.

### D3. The full NxN operator

With the public even profile, the full Hatano-Nelson operator is byte-identical
for `d` and `N-d`:

```text
N=15: max|H(d)-H(N-d)|=0.00e+00, max|eig diff|=0.00e+00
N=21: max|H(d)-H(N-d)|=0.00e+00, max|eig diff|=0.00e+00
N=35: max|H(d)-H(N-d)|=0.00e+00, max|eig diff|=0.00e+00
```

With the odd profile, the operator differs (`max|H(d)-H(N-d)| ~ 1`) and the
spectrum differs (`max|eig diff| ~ 0.81`). That is the smuggle: the odd profile
is built from `sin(2*pi*k*d/N)`, the missing quadrature.

### D verdict

| Claim | Status | Evidence |
|---|---|---|
| The EP is a real amplifier | **Yes** | `cond(V)` `14 -> 8e15` at `gamma=1` |
| The EP splitting phase encodes `d` vs `N-d` | **No** | phase is `0` or `pi/2`, same for both |
| The public even operator is fold-blind | **Yes** | byte-identical `H` and spectrum |
| The odd operator distinguishes | **Yes**, but smuggle | `max|eig diff| ~ 0.81` |
| The EP creates the odd reference | **No** | it amplifies whichever profile is present |

The EP is a genuine topological amplifier of the gain/loss contrast. It does
not create the contrast. The public contrast is even; the EP amplifies it
equally at `d` and `N-d`. The odd contrast exists only if the hidden sine is
inserted by hand.

This closes the one hinge left open by `49_12_noether_winding`: that report
found the public winding needs `N`-resolution and named "an exceptional point's
sqrt-divergence without knowing `d`" as the untested crack. The EP divergence
is real, but it diverges on the even profile, so it cannot resolve the
orientation.

## 2. Experiment E: spontaneous symmetry breaking

### E1. The double well

The LMG / Curie-Weiss magnet with `L` spins:

```text
H = -(J/L) M_z^2 - h_x sum_i sigma_x^i - h_z sum_i sigma_z^i
```

For `L=8`, `J=1`, `h_x=0.5`, the ground state is the symmetric cat:
`m = <M_z>/L ~ 1e-13`, and the gap to the first excited state is `5.0e-3`.
The double well is real.

### E2. Gap vs `L`

```text
L    dim          gap  log2(gap)
6     64   9.83221e-03     -6.668
8    256   1.28652e-03     -9.602
10  1024   1.62016e-04    -12.592
12  4096   1.99401e-05    -15.614
```

The gap shrinks by a factor of `~2.8` per two spins (`~1.49` bits per spin).
It is exponentially small in `L`, as expected for a double well. In the
thermodynamic limit the two branches are degenerate.

### E3. The infinitesimal field selects a branch, not `d`

With the transverse even coupling (reflection-invariant):

```text
N=15: hz=0: m(d)=-2.8e-13, m(N-d)=+2.7e-13, overlap=1.000000000
      hz=+1e-6: m=+0.002795 both
      hz=-1e-6: m=-0.002795 both
      hz=+1e-3: m=+0.888808 both
      hz=-1e-3: m=-0.888808 both
```

The sign of the magnetization is `sign(h_z)`, and the value is identical for
`d` and `N-d`. The ground states are the same state; the overlap is
`1.000000000`.

With the longitudinal even coupling (reflection-breaking but `d`-even), the
magnetization is nonzero but still identical for the two orientations:

```text
N=15: g_even=0.05007: m=0.960031 both
      g_even=0.10013: m=0.962366 both
      g_even=0.20027: m=0.966413 both
```

With the longitudinal odd coupling (the smuggle), the magnetization flips:

```text
N=15: g_odd=0.04985: m(d)=+0.960020, m(N-d)=-0.960020, diff=1.920041
      g_odd=0.09969: m(d)=+0.962347, m(N-d)=-0.962347, diff=1.924693
      g_odd=0.19938: m(d)=+0.966380, m(N-d)=-0.966380, diff=1.932761
```

The odd coupling correlates the branch with `d`, but it uses the hidden sine and
explicitly breaks the reflection. It is the external odd reference.

### E4. The quench

Starting in the symmetric ground state and quenching through the double-well
regime, the projection onto the two lowest quench states is `0.939792, 0.000000`.
The branch probability is `0.500000` by parity. The measurement history selects
a branch, but the selection is `50/50` for both `d` and `N-d`.

### E verdict

| Claim | Status | Evidence |
|---|---|---|
| The double well is real | **Yes** | gap `5e-3` at `L=8`, shrinks with `L` |
| An infinitesimal field selects a branch | **Yes** | `m = sign(h_z) * m0` |
| The selected branch encodes `d` | **No** | `m(d) = m(N-d)` for even coupling |
| A `d`-even longitudinal bias encodes `d` | **No** | `m` identical for both |
| A `d`-odd bias encodes `d` | **Yes**, but smuggle | uses `sin(2*pi*k*d/N)` |
| The quench selects the correct branch | **No** | `50/50` by parity |

Spontaneous symmetry breaking is real. It selects a branch, not the branch
correlated with `d`. The "Ruliad foliation" is a choice of `h_z`, i.e. an
external odd reference.

## 3. Experiment F: the multiway graph

### F1. The graph

For `N=15`, `a=2`, the functional graph `x -> 2x mod 15` has cycles

```text
length 1: [0]
length 4: [1, 2, 4, 8]
length 4: [3, 6, 12, 9]
length 2: [5, 10]
length 4: [7, 14, 13, 11]
```

with `V=15`, `E=14`, `b0=5`, `b1=4`. The graph topology is independent of `d`.

The branchial graph `(k, x) -> (k+1, a x)` has `16` vertices, `16` edges,
`4` components, and `4` cycles. For a deterministic map, every state has one
predecessor and one successor; the branching is trivial. There are no
"unwritten branches" in the graph.

### F2. The public weights

For `d=1` and `N-d=14`, the public weights on the main cycle are identical:

```text
d=1:   [0.9135, 0.6691, -0.1045, -0.9781]
d=14:  [0.9135, 0.6691, -0.1045, -0.9781]
max|c(d)-c(N-d)| = 1.25e-16
```

The public adjacency spectrum is identical:

```text
d=1:  [-0.5, -0.5i, +0.5i, +0.5]
d=14: [-0.5, +0.5i, -0.5i, +0.5]
```

The Laplacian spectrum is identical:

```text
[-1.39296, -0.10453, 0.66913, 1.32836]  for both
```

The winding number of the public real weights is `0` for both. The complex lift
`z_k = exp(2*pi*i*a^k*d/N)` also has winding `0` for both: the orbit polygon
does not enclose the origin. The determinant phase is `pi` and `-pi`, which is
the same complex number `-1`.

### F3. The chiral area

The invariant that does distinguish the two orientations is the signed
(symplectic) area of the complex polygon, i.e. the Berry phase:

```text
cycle              area(d)   area(N-d)
[0]                0.00000     0.00000
[1, 2, 4, 8]       0.96825    -0.96825
[3, 6, 12, 9]     -0.00000     0.00000
[5, 10]            0.00000     0.00000
[7, 14, 13, 11]   -0.96825     0.96825
total              0.00000     0.00000
```

The main cycle's area flips sign, and the second 4-cycle's area flips with it.
The total over the full graph cancels to `0`. The orientation is the *relative*
sign between the two 4-cycles, not a global invariant of the graph. To compute
the relative sign, you must know which cycle is the "main" one, a choice the
public graph does not make.

### F verdict

| Claim | Status | Evidence |
|---|---|---|
| The graph topology is independent of `d` | **Yes** | cycles, Betti, spectra identical |
| The public weighted spectrum distinguishes `d` | **No** | identical to `1e-16` |
| The winding number distinguishes `d` | **No** | `0` for both |
| The chiral area distinguishes `d` | **Yes**, on a chosen cycle | `+/-0.96825` |
| The global chiral area distinguishes `d` | **No** | cancels to `0` |
| The branchial graph has unwritten branches | **No** | disjoint union of cycles |

The multiway graph is the right picture of the dynamics, but its topology is
the same for both orientations. The only chiral invariant lives in the complex
lift, and its global value cancels. The orientation is the relative sign of two
cycles, which requires an external choice of cycle.

## 4. The ledger

| Observer | What it reads | Readout cost | Breaks the no-go without `d`? |
|---|---|---|---|
| D. Exceptional point | gain/loss contrast | `O(N)` for the full operator; `O(1)` for the dimer | **No**, phase is `0`/`pi/2`, same for both |
| E. Spontaneous symmetry breaking | branch magnetization | `O(L^3)` exact diagonalization | **No**, branch is `sign(h_z)`, same for both |
| F. Multiway graph | chiral area / winding | `O(N)` graph, `O(N^2)` spectrum | **No**, global area cancels, relative sign needs a cycle choice |

All three observers do something real:

- the EP amplifies the gain/loss contrast by `~1e15` at the EP;
- the double well has an exponentially small gap and a genuine branch;
- the multiway graph has a genuine chiral invariant on each cycle.

None creates the odd reference. The EP amplifies an even contrast; the double
well selects a branch by an external field; the graph's chiral invariant
cancels globally and needs a cycle label.

## 5. What this adds to the prior work

- `03_nonhermitian_sensors/REPORT_NONHERMITIAN_SENSOR.md` already found
  `6/6 FAIL_CHANCE` for non-Hermitian sensors, including PT symmetry. D adds
  the EP-specific test and the reason: the EP phase is a PT-breaking order
  parameter, not an orientation readout.
- `49_12_noether_winding` found `NOETHER_WINDING_NEEDS_N_RESOLUTION` and named
  the EP sqrt-divergence as the last untested crack. D closes it: the
  divergence is real, but it diverges on the even profile.
- `49_10_topological_exploit` found `REFRAME_CORRECT_EXP_LIVES_IN_THE_INVARIANT_DOMAIN`:
  the global invariant is real and info-cheap in samples, but its domain is
  `2^n`. F explains why: the graph's chiral invariant is a relative sign
  between cycles, and the global sum cancels.
- `50.6 TERMINUS.md` found `CONSTRUCT_SUBSTRATE_FRONTIER__MEASURED_CLOSED_AT_THE_ORIENTATION_BOUNDARY`.
  E is the thermodynamic restatement: the double well has two branches, but the
  branch is not correlated with `d`.

## 6. What would change the verdict

- **D:** a non-Hermitian operator built from public data whose EP splitting
  phase (not just the eigenvector) is different for `d` and `N-d`. The public
  even operator is byte-identical, so this requires a public odd profile, the
  missing quadrature.
- **E:** a reflection-invariant coupling that produces two degenerate ground
  states with different `d`-dependent magnetizations. The transverse even
  coupling gives the same Hamiltonian; the longitudinal even coupling gives the
  same magnetization; the odd coupling is the smuggle.
- **F:** a graph invariant computed from the public real weights that
  distinguishes the two cycles. The public weights are identical, so any such
  invariant must use the complex lift or a cycle label.

## 7. Reproduction

```text
python3 exp_d_pt_ep.py       # D: EP sweep, direct d vs N-d, full operator
python3 exp_e_ssb.py         # E: double well, gap vs L, bias, quench
python3 exp_f_multiway.py    # F: cycles, Betti, spectra, chiral area
```

NumPy and SciPy only. Results in `exp_d_pt_ep_results.json`,
`exp_e_ssb_results.json`, and `exp_f_multiway_results.json`.
