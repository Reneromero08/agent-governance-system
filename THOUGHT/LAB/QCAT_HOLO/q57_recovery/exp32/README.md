# 📌 Experiment 32 · The diary after loss

Research-Gate: diagnostic finite study for qch-recovery/002. STOP_LOCAL_TUNING.

[Open the interactive diary](explorer.html) · [Exact circuit](DIARY.md) · [All 32 cases](CASES.md)
· [Decoder mathematics](METHOD.md) · [Correction about maximum fidelity](MARGINAL.md)

**Bob can recover an unknown qubit from what survives if the sender
puts enough information there before loss.** The historical four-wire
scramble leaves only one observable in Bob's hands. One added coupling
and a basis change repair that exact circuit. In a second experiment a
receiver compiled from the public gates keeps just three qubits between
emissions. Ordinary sequential factorization matches that memory and
fidelity. This trial found no dependable speed advantage.

The [P0 goal](GOAL.md) is complete. [Roadmap](../../ROADMAP.md) ·
[Coordination](../../../_refactor/handoffs/KBQA-20261226082924.md) ·
[Result](../../../_refactor/handoffs/KBQA-20261226084407.md) ·
[Counterexample](../../../_refactor/handoffs/KBQA-20261226084318.md).

## Why this changes the original result

The original Part 4 score came from reversing the state before the
loss. With Q0 and Q1 actually unavailable, Bob cannot tell |0⟩ from
|1⟩. He can distinguish |+⟩ from |−⟩. His best possible Bell fidelity
is **1/2**. That is an exact ceiling, even with unlimited processing.

After the original scramble, apply H to Q0 and CNOT from Q0 to Q3
before losing Q0 and Q1. Bob now uses Q2 to correct Q3 with a controlled
X and a controlled Z. His output preserves all four matrix units, hence
any superposition and any external reference. The exact fidelity is
**1**. Removing the added coupling drops it back to 1/2. No extra wire
or message is sent. The [proof and cost table](DIARY.md) show why one
new interaction across that fixed cut is necessary and sufficient.
Direct transfer wins on gates if the scramble is optional.

For an intuitive check, open [the offline explorer](explorer.html).
Select |+i⟩ and |−i⟩. The input Y component flips but both outputs are
mixed in the original. Switch to the repair. Bob now sees the sign. The
viewer reconstructs linear maps from the archived channels. It never
provides the chosen input to the decoder compiler.

## A working receiver on fresh codes

The second test is a new model. The sender starts with a diary and half
a Bell pair. Each step emits one qubit and retains two. Bob holds the
other half plus the emissions. The two final interior qubits are lost.
Every new public isometry has independent gate values. Code structure
identifies an eight-dimensional support to keep. The values identify
the basis and the correction. There is no hidden copy of the input.

Bell fidelity is the squared overlap with the original normalized Bell
state after decoding one half. It checks coherence as well as classical
distinctions. The reference never enters the receiver. We checked two
independent withheld pure messages for each code as well.

| Emissions | Mean Bell fidelity | Worst case | At least 99% | Mean with wrong gates | Verification |
|---:|---:|---:|---:|---:|---|
| 4 | 96.4939% | 94.2787% | 0/8 | 23.5512% | Explicit trace and stream |
| 8 | 99.8103% | 99.3794% | 8/8 | 24.9222% | Explicit trace and stream |
| 64 | ≈100% | ≈100% | 8/8 | 25.0000% | Stream |
| 512 | ≈100% | ≈100% | 8/8 | 25.0000% | Stream |

All 32 receivers exceeded 1/2. The long results are within 2e−14 of
one in floating point. Only the original four-wire analysis is exact.
Changing just the hidden output basis shifted Bell fidelity by at most
4.5e−16. Keeping the same wiring and using another encoder's gates
destroyed the effect. Rejected branches return a mixed qubit and stay
in the denominator. The worst of the 64 actual message fidelities
was 96.0290%.

The [explicit trace](simulator.py) constructs independent density blocks
before Bob acts. The streaming check interleaves the source with fixed
operations on already emitted wires. Ordering them this way cannot
change the reduced channel because the operators act on disjoint wires.
On short cases both procedures agreed within 1.7e−15, including the
mismatched receiver. At 64 and 512 the verifier exploits this identity,
without constructing a full survivor density matrix. The [independent
complementary calculation](independent.py) reproduced the output
channels within 8.5e−15 per real or imaginary component. Across all
cases the numerical upper estimate exceeded the achieved score by at
most 8.1e−12. No hardware or interval-arithmetic certification is implied.

### A transferable correction for QCH

A fixed product of the reference and actual hidden marginals can
underestimate attainable recovery. On [an exact flagged example](MARGINAL.md)
the product score is **56.25%** and an optimal receiver achieves
**62.50%**. The distinction also appears on all eight four-emission
codes. Preserve the old product benchmarks and distinguish them from
claims of optimal recovery. This conclusion needs no timing win.

## What it costs

The scoring target was a ten percent reduction in complete cold service
time on **each** panel beyond observed timing variation. All four missed.
A ratio below one favors QR. The protected ratio uses the slowest QR
run and the fastest quality-matched rival run. Required maximum 0.90.

| Emissions | QR median | Fastest matched median | Rival | Median ratio | Protected ratio |
|---:|---:|---:|---|---:|---:|
| 4 | 610 ms | 396 ms | Dense | 1.541 | 3.938 |
| 8 | 1,245 ms | 939 ms | Dense | 1.325 | 2.359 |
| 64 | 527 ms | 548 ms | Schmidt | 0.962 | 2.179 |
| 512 | 688 ms | 883 ms | One-step polar | 0.779 | 1.573 |

These are eight-code services. The simulator switches representation
after eight emissions, so comparing times down a column does not measure
hardware scaling. At 512 the QR median was about 22% lower, but the times
overlapped. The ordinary Schmidt receiver matched QR fidelity within
1.1e−14 and used the same retained space. A single polar step was also
sufficient on the long codes. The timing result rules out promoting this
particular speed claim. It does not rule out a better implementation.

**Per transmitted diary.** One input qubit, one shared Bell pair,
n fresh emission wires, n qubits transferred, two inaccessible interior
qubits, zero borrowed qubits. Count one public 8 by 4 sender isometry per
emission, excluding Bell preparation. Bob retains his half and the first
two arrivals. Each subsequent arrival uses one 8 by 16 contraction on
four wires. The terminal operation is fused. There are n−2 such folds,
n−2 support checks in a unitary completion, and two final syndrome qubits
to discard. Charge one classical failure flag and mixed preparation on
failure. A streaming implementation can reuse the released wire. Each
timed code tests three separate preparations, one entangled and two pure.
The original Bell pair is consumed when its interior half is lost.

**At 512 emissions.** The sender supplies 262,144 raw bytes of public
complex128 isometries. The 510 saved receiver maps take 1,044,480 bytes.
Input and program storage are linear even though the live receiver
retains only three qubits between arrivals. These dense operations still
need synthesis on any physical processor. The simulation assumes ideal
full precision gates up to numerical error. No fault tolerance, channel
latency or physical energy estimate is included.

**Full software bill.** Python 3.14.4, NumPy 2.3.5, single-thread BLAS.
The 42 timed services plus four control workers and the historical audit
took 39.801 s in measured calls, 25.389 s sampled CPU, 76.39 MiB maximum
worker RSS and 653,021 bytes of request and response traffic. Total
trial command wall time was 42.521 s including driver bookkeeping.
A separate 19-process numerical replay matched every distinct answer
byte for byte in 16.120 s total, 76.79 MiB peak worker RSS. The independent
flagged example is outside the trial and took about one second. See
[all repetitions, controls and costs](CASES.md). Timings exclude Git
and report authoring. No speed conclusion relies on a warm kernel.

## Reproduce and audit

From the Lab root, with Python, NumPy and SciPy installed, use

```sh
m=QCAT_HOLO.q57_recovery.exp32
p=QCAT_HOLO/q57_recovery/exp32
python3 -B -m unittest -v "$m.test_receiver"
python3 -B -m "$m.trial" check
python3 -B -m "$m.trial" replay
python3 -B -m "$m.witness"
python3 -B -m "$m.gate_view" | diff - "$p/gate_rows.json"
python3 -B -m "$m.readout" | diff - "$p/CASES.md"
python3 -B -m "$m.viewer" | diff - "$p/explorer.html"
python3 -B -m _tools.research_gate --status | grep '^qch-recovery/'
```

The [plan](PLAN.md) landed at `5aea78c8b`, [programs](receiver.py) at
`5521af5c4` and the only [draw](draw.json) at `d18b88d11` before scoring.
[Raw ledger](runs.jsonl) · [Detailed rows](pairs.json) ·
[Strict field projection](gate_view.py) · [Gate rows](gate_rows.json) ·
[Registered decision](../../../_research/gates/qch-recovery/002.result.json).
The first schema check rejected the extra cost and provenance fields
in the detailed file. The projection copies the required fields verbatim.
No trial, measurement, criterion or verdict changed. A byte-identical
replay can depend on numerical library versions.

The AGS knowledge graph linked [Q57's decoder](../decoder.py) to its
[worker](../worker.py) and [earlier report](../README.md), and linked
[Wave 5](../../wave5/qcat_v5_hyperbolic_holo_stack_suite.py) to its
[QCH context](../../README.md). The historical source, these gate
definitions and the [Wave 8 calculation](../../wave8_meaning_waves/qcat_v8_meaning_waves_suite.py)
were checked directly. The [graph review](../../../_refactor/handoffs/GRAPH-20261226082751.md)
motivated keeping individual controls. These links provide provenance.
The proofs and archived outputs supply the evidence.

**Stop here.** The durable result is a test for what information crosses
a cut, an executable recovery operation and an independent upper check.
The model assumes a known encoder and bounded interior. It supplies
neither a physical wormhole nor a catalytic workspace advantage.
