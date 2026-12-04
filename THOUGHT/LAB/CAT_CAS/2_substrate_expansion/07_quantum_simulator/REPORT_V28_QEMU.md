# V28: Is the QEMU the Phase Machine?

- **Branch:** `codex/catalytic-quantum-universal-verification`
- **Date:** 2026-11-29
- **Status:** twenty-ninth pass; three premises of the V28 proposal tested
- **Claim ceiling:** measured commutators, Hilbert dimensions, and a correct
  classical simulation of Shor phase estimation. No quantum hardware is
  involved and none is claimed.

## 0. The proposal

The V28 proposal: the V11 dual-rail carrier (96x96 density matrix) is a
non-abelian quantum system running on classical silicon. Since it holds a
coherent state polynomially (V14) and the cross-Kerr is non-abelian (V1), it
can perform the phase estimation that Shor's algorithm uses to sample the
spectrum.

Three premises carry the argument:

```text
A  the cross-Kerr interaction is non-abelian
B  the V11 carrier can hold the state phase estimation needs
C  simulating phase estimation beats the classical O(N^1.5) spectral method
```

All three were tested. A and B are false, and C is false by a measured factor.

## 1. Cross-Kerr is non-Gaussian, but it is abelian

The generator of a cross-Kerr interaction is

```text
H_ij = K * n_i * n_j
```

which is diagonal in the multi-mode Fock basis. Two such generators therefore
commute. Measured on a truncated 4-mode space with cutoff 8 (dimension 4096):

```text
max |[n0n1, n2n3]| = 0.000e+00
max |[n0n1, n1n2]| = 0.000e+00
abelian: True
```

The commutators vanish identically, not approximately. Every cross-Kerr
unitary commutes with every other, so the group generated is abelian.

This matters because the argument needs a non-abelian structure to escape the
character ladder of V26. Cross-Kerr does not supply one. **Non-Gaussian is not
the same as non-abelian**: a cross-Kerr gate is nonlinear and entangling, but
its Hamiltonian is diagonal, so it is a commuting phase interaction.

The V26 obstruction was that `(Z/N)*` is abelian, so every character is a
1-dimensional representation and the ladder closes. A diagonal interaction
cannot change that. To leave the abelian world you need a generator that does
not commute, such as a beam-splitter or a squeezing term, and even those do not
give you the modular group.

## 2. The V11 carrier is a single qudit, not a register

```text
V11 Hilbert dimension: 96 (6.58 qubits equivalent)
V11 density-matrix cells: 9216

N       t   Hilbert dim   density cells   dim shortfall
15      8           256        6.554e+04             2.7
21     10          1024        1.049e+06            10.7
35     12          4096        1.678e+07            42.7
77     14         16384        2.684e+08           170.7
91     14         16384        2.684e+08           170.7
143    16         65536        4.295e+09           682.7
2021   22       4194304        1.759e+13         43690.7
```

A 96x96 density matrix is a **96-dimensional Hilbert space**, which is a single
96-level system, not a 14-qubit register. For `N=91` phase estimation needs a
`2^14 = 16384`-dimensional space; the V11 is short by a factor of `170.7`. For
`N=2021` it is short by `43690.7`.

So the `96x96` figure cannot be scaled by "just using the density matrix
better". The carrier is dimensionally two orders of magnitude too small for
the smallest instances in this branch, and four orders too small for the
largest.

This is consistent with the repo's own scaling table in
`REPORT_QEMU_SCALING.md`, which records the V11 device as `fixed 96x96` with
the note `No, but dual-rail qudit` in the `Hits 2^N?` column, and which lists
the `N-mode cross-Kerr (global)` readout as `combinatorial`.

## 3. Simulated phase estimation works, and costs more

The full Shor circuit was simulated honestly: Hadamard layer, controlled
modular exponentiation, inverse QFT, measurement, continued-fraction readout.

```text
N    t      amps   prep s    fft s         dens  factor
15    8       256   0.0000   0.0091    [1, 2, 4]       3
21   10      1024   0.0001   0.0002    [2, 3, 6]       7
35   12      4096   0.0004   0.0010   [4, 6, 12]       7
55   12      4096   0.0004   0.0013 [4, 5, 20, 37]      11
77   14     16384   0.0017   0.0148 [5, 10, 15, 30]       7
91   14     16384   0.0010   0.0054   [4, 6, 12]       7
```

It works. Every instance factors correctly. This is a faithful implementation,
not a shortcut.

But the cost, against what the branch already has:

```text
N    QPE amps     QPE work   FFT M_min      rho   QPE/FFT   QPE/rho
15        256    2.048e+03   6.067e+01        2      4.22 1.478e+02
35       4096    4.915e+04   2.192e+02        2     18.69 1.832e+03
77      16384    2.294e+05   7.243e+02        3     22.62 5.793e+03
91      16384    2.294e+05   9.331e+02        3     17.56 5.461e+03
```

Simulating phase estimation is `4.2x` to `22.6x` **more** expensive than the
classical spectral method of V25, and `148x` to `5793x` more expensive than
Pollard rho.

So premise C is false by measurement. The QEMU route is not a shortcut past
`O(N^1.5)`. It is slower than the method it was meant to replace.

## 4. The conceptual error: representation is not the bottleneck

This is the part worth keeping.

The state after controlled modular exponentiation is

```text
(1/sqrt(2^t)) * sum_x |x> |a^x mod N>
```

Its Schmidt rank across the register cut is the number of distinct values of
`a^x mod N`, which is the order `r`:

```text
N    r   Schmidt rank
15   4              4
35  12             12
55  20             20
77  30             30
91  12             12
```

So the state **is** polynomially representable, with `r <= N` terms. The V14
result is correct: a compact representation exists. That is exactly why Shor
can be simulated classically at all for small `N`, and why this experiment
could run.

But writing that representation down requires evaluating `a^x mod N` for every
`x`. That is `2^t` modular multiplications, which is the classical work.

```text
representation:  polynomial   (r terms)
preparation:     2^t terms    (one per x)
```

The quantum advantage lives entirely in **preparation**, not representation.

A quantum device prepares `sum_x |x>|a^x>` with `O(t)` gates and does not
evaluate the terms. A classical simulation must evaluate every term. So a
simulation of the quantum algorithm can never be cheaper than the classical
algorithm it is meant to beat, and in fact it is more expensive because it
also carries the register overhead.

That is the precise content of the repo's earlier finding in
`REPORT_QEMU_SCALING.md`:

```text
The QEMU is the observer. The phase is the input.
```

The QEMU can **hold** the phase once it is given. It cannot **create** it from
public data. V28 assumed the bottleneck was holding; the bottleneck is
preparing.

## 5. Verdict

| Premise | Result |
|---|---|
| Cross-Kerr is non-abelian | **False**, commutator is exactly `0` |
| Non-Gaussian implies non-abelian | **False**, diagonal generators commute |
| V11 holds the state for `N=91` | **False**, `96` vs `16384` dimensions |
| V11 holds the state for `N=2021` | **False**, shortfall `43690.7` |
| Simulated QPE factors `N<=91` | **True**, `6/6` correct |
| Simulated QPE beats `O(N^1.5)` | **False**, `4.2-22.6x` worse |
| Simulated QPE beats rho | **False**, `148-5793x` worse |
| The phase can be created on classical silicon | **No**, it must be input |
| The branch's `hardware absent` gate was right | **Yes** |

**V28 cannot be built as specified.** This is not a matter of effort or of
finding a better compiler. Three premises are false: the interaction is
abelian, the carrier is dimensionally too small, and the simulated cost is
higher than the classical alternative. Making the compiler better cannot fix
any of the three.

What is true and worth keeping: the simulated circuit is correct, the state is
polynomially representable, and the entanglement is low (Schmidt rank `r`).
The missing resource is coherent preparation of the superposition, and no
classical device has it.

## 6. What would actually be needed

The user's question was "what do we need?" The measured answer is sharper than
"a sublinear sampler":

```text
a physical device with >= 2*log2(N) coherent qubits
  and controlled modular exponentiation
  and an inverse QFT
```

For the instances in this branch:

```text
N=91    needs 14 qubits
N=143   needs 16 qubits
N=2021  needs 22 qubits
```

A 22-qubit fault-tolerant machine factors `N=2021` with `O(1)` shots. That is
the entire gap. It is a hardware gap, not an algorithmic one, and it is why
`P = BQP` for factoring remains open rather than settled by classical work.

There are two honest routes:

```text
1  build the device (22+ logical qubits, coherent control)
2  find a genuinely sublinear classical sampler for the global transform
```

Route 2 is the one V25-V27 tested from four directions and did not find. Route
1 is outside what this lab can do.

What is **not** a route, and should not be recorded as one, is a classical
simulation of route 1. Simulating a quantum algorithm costs at least as much
as evaluating its superposition term by term, and that is precisely the
classical method we already have.

## 7. Reproduction

```text
python3 v28_qemu/exp_v28_qemu.py
```

Results in `v28_qemu/exp_v28_qemu_results.json`.

All computations are classical simulation on CPU. No quantum hardware, no
emulated quantum advantage, and no claim of either.
