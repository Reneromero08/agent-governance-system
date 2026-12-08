# The phase source: the n+1-qubit Kitaev path

**Status:** the state-compression route is closed by E91 (volume law; the exponent/work
Schmidt rank is `r ~ 2^(n-1)`). The remaining phase source is the n+1-qubit circuit.
No quantum hardware is present on this bench; this file specifies the path and the exact
resource boundary. It is a specification, not a run.

## The circuit

```text
work      n qubits, initialized to |1> (a superposition of the r eigenstates of U).
ancilla   1 qubit.
U         |y> -> |a y mod N>.

for k = 0 .. T-1:                 T = 2n
    H on the ancilla
    controlled-U^(2^k) on the work register
    phase correction (classical, from the bits already measured)
    H on the ancilla
    measure the ancilla             -> bit b_k of the phase c/r
```

The classical precomputation is `a^(2^k) mod N` for `k = 0..T-1`, `O(T n^2)` bit work.
The classical post-processing is E90: `x = sum b_k 2^(T-1-k)`, continued fractions with
denominator bound `N`, the order, the factor. E90 verifies this at `n=2048` in seconds.

## Resources at n = 2048

```text
coherent qubits    n + 1 = 2049 (work 2048 + phase ancilla 1)
scratch            O(n) qubits for the modular multiplier, borrowed and restored
measurements       T = 4096 ancilla readouts; R repetitions per bit for error
                   reduction (R = 1 in the ideal case)
gates              T controlled modular multiplications; each is O(n^2) Toffoli-
                   equivalent with schoolbook multiplication, so O(T n^2) = O(n^3)
                   gates; O(n^2 log n) with fast multiplication
classical          a^(2^k) mod N: seconds in C/GMP; the E90 continued fraction: ~2.3 s
state              2^2049 amplitudes; the tape has 2^20 cells, a gap of 2^2029
```

The n+1 count is the Kitaev register; the modular multiplier's scratch qubits are the
catalytic part: borrowed, used, uncomputed, restored. The coherent footprint is still
linear in n, and the state is exponential.

## The bench boundary

```text
tape              2^20 cells; the unknown-order oracle fits only w=19 work qubits (E81)
RAM window        w=27 work qubits (2^28 amplitudes, 8 GB; E84); w=28 did not complete
n=2048            n+1 = 2049 qubits; 2^2029 times the tape
quantum hardware  none: the bench survey finds no FPGA, no MCU, no quantum device
```

The hardware survey (section 6f, `goals/HARDWARE_SURVEY.json`) lists the EVO4, the HDA
codec, and no quantum substrate. The n+1-qubit path cannot be run on this bench.

## What would count as a run

A real device with:

```text
1  2049 coherent, error-corrected logical qubits (or a fault-tolerant machine with
   ~2n-3n physical qubits and the modular multiplication circuit);
2  coherent controlled-U^(2^k) for k = 0..4095, with the powers precomputed;
3  single-shot or repeated ancilla readout;
4  the E90 classical post-processing, already verified at full scale.
```

The output is the order and a 1024-bit factor of a 2048-bit `N`. The E90 post-processing
is ready; the phase source is the missing device.

## The next action

The next action is not another tape experiment. It is a quantum backend with the qubit
count above. Until one is provided, the phase-source attempt is blocked at the hardware
boundary, and the record says so.
