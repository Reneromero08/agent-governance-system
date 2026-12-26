# 📌 P0 · What can the receiver actually recover?

Research-Gate: diagnostic theorem and verifier integration. The Experiment 32 timing stop remains in force.

[FormalGen](README.md#qch-theorem-library) · [Experiment 32](../QCAT_HOLO/q57_recovery/exp32/README.md)
· [P0 roadmap](../QCAT_HOLO/ROADMAP.md) · [Board](../_refactor/handoffs/KBQA-20261226090512.md)
· [Requests](recovery_cases.json) · [Checked decisions](recovery_receipt.json)

A qubit may be recoverable even when the submitted program reads a
register that was lost. A valid program may still require more operations
than the observer can afford. FormalGen now reports these decisions
separately. The exact classifier covers the original and repaired
four-wire diary circuits. All four theorems are available independently
from the [extended library](formalgen/recovery_library.py).

| Question | Evidence needed for a positive answer |
|---|---|
| Theoretical | A receiver on the whole surviving port can reach the requested Bell overlap. The two supported circuits have a proved ceiling and an attaining witness. |
| Executable | The submitted gate list uses the ordered Q2,Q3 port and attains the threshold on the decoded channel. |
| Resource-bounded | That very program also fits all eight explicit caps. |

A false executable or bounded field can mean that evidence is absent.
The reason list distinguishes a missing witness, a forbidden port, a
failed target and an exceeded cap. An over-budget result concerns the
submitted implementation. It does not prove that every implementation
exceeds the cap.

## Try the live verifier

Run these commands from the Lab root with Python, NumPy and the pinned
Lean 4.37.1 binary. The four theorems and their supporting results
use Lean's core libraries without a Mathlib download.

```sh
m=FORMALGEN.formalgen.recovery
python3 -B -m "$m" --list
python3 -B -m "$m" --show diary.original_ceiling
python3 -B -m "$m" --verify
python3 -B -m "$m" --demo | diff - FORMALGEN/recovery_receipt.json
python3 -B -m "$m" --assess - --require bounded <<'JSON'
[{
  "code": "repaired",
  "target": "1",
  "program": {"inputs": ["q2", "q3"], "gates": ["cx23", "cz23"]},
  "budget": {
    "sender_h": 5, "sender_two": 6, "receiver_two": 2,
    "sent_qubits": 1, "bell_pairs": 1, "receiver_peak_qubits": 2,
    "borrowed_qubits": 0, "retired_qubits": 3
  }
}]
JSON
```

Change `receiver_two` to 1. The achieved score stays 1. Only the budget
decision changes. With `--require bounded` the process returns 2.
With no requirement, exit 0 means the evaluation was verified. Read
the individual decisions. Exit 1 reports an invalid request or failed
certification. Argument parsing errors also use exit 2.

The request is a JSON array. The target is an exact positive fraction
string at most one. Use `null` for an absent program or budget.
The supported gates are CNOT and CZ controlled by Q2 on Q3.
Registers Q0, Q1, a reference (`ref`) or an earlier state (`snapshot`)
cannot be substituted or added. Access is fixed at the receiver boundary.
The classifier treats the theoretical maximum independently of an
incorrect port declared by a particular program.

The cost model counts sender Hadamards and two-qubit operations including
pair preparation, receiver two-qubit operations, sent qubits, shared
Bell pairs, peak live receiver qubits, borrowed qubits and retired
qubits. The latter include two inaccessible interior wires and the
discarded syndrome. Each gate is counted, including redundant pairs.
A new Bell pair is charged on each use. Timing, device noise, error
correction and physical synthesis are outside this discrete bill.
A positive verdict cannot establish speed or catalytic advantage.

## Four kernel results

1. **[Fixed marginal counterexample](formalgen/FlaggedRecovery.lean#L49).**
   `flagged.fixed_marginal_gap` checks the amplitudes for a flagged
   half-erasure, two partial traces, the product of marginals, a positive
   square root certified by a Gram factor and a survivor decoder that
   emits a mixed state on the flag. The squared fixed product overlap
   is 9/16. The decoder achieves 5/8. The associated scalar identity
   gives a gap p(1−p)/4 for the orthogonal flag family. The finite
   certificate uses exact scaled matrices. Its interpretation uses
   the positive square root formula for commuting states. See the
   [witness and the limits of the correction](../QCAT_HOLO/q57_recovery/exp32/MARGINAL.md).
2. **[No receiver beats 1/2 on the historical diary](formalgen/Recovery.lean#L123).**
   `diary.original_ceiling` uses unnormalized integer amplitudes and
   traces Q0,Q1 for all four logical matrix units. The output depends
   only on the input X component. For an arbitrary response over an
   ordered field the proof uses additivity, trace normalization and
   positivity on real Gram inputs against the two X directions.
   These are necessary conditions on the real entries of any quantum
   decoder. The proof works for that larger class. A controlled Z
   achieves the bound. The historical full-state reversal has no place
   in the receiver interface.
3. **[Exact repaired channel](formalgen/Recovery.lean#L92).**
   `diary.repaired_channel` evaluates the historical scramble followed
   by H on Q0 and a single extra CNOT from Q0 to Q3 before loss.
   Bob applies CNOT then CZ from Q2 to Q3. All four matrix units are
   preserved, including both off-diagonals. By linear extension this
   preserves coherence with an untouched reference. A local H alone
   leaves Bob's marginal unchanged. The crossing count applies to this
   fixed scramble and boundary. It is not a global gate minimum.
4. **[Sequential support bound](formalgen/SequentialRecovery.lean#L194).**
   `stream.sequential_support` takes d logical labels and h hidden
   labels at every cut. It constructs orthonormal frames by removing
   projections and normalizing only nonzero residuals. Every vector in
   the column span is represented exactly by at most d × h coordinates.
   Two incoming bit branches can be folded by dot products using public
   frame overlaps. The proof checks the next coordinates and reconstructs
   any next vector in its occupied span. With conjugate symmetry the
   supporting theorem `stream.isometry_on_span` preserves inner products.

The stream theorem is parametric over the explicit `Space` laws, including
normalization, and linear branch embeddings. It uses classical choice
to select frames. The caller must supply the cut columns and justify
their physical interpretation and the next-span condition. For d = 2
and h = 4, eight coordinates fit three retained qubits, with a fourth
during arrival. This says nothing by itself about whether the hidden
system leaked information, which program attains a target fidelity,
or how much classical storage its matrices use. The [32 numerical cases](../QCAT_HOLO/q57_recovery/exp32/CASES.md)
remain separate evidence.

## How a decision becomes a certificate

The [request checker](formalgen/recovery.py) verifies the pinned integer
simulator, which itself checks the historical source digest. Python
computes the survivor matrices, applies the submitted operations, then
proposes the entire 16-entry channel table, divisor, score and bill.
Lean independently recomputes the circuit and verifies the exact claims.
The propositions include the selected program, its port and the caps.
The general implications `diary.execution_requires_program` and
`diary.bounded_requires_execution` prevent a stronger verdict from
appearing without its prerequisites. A lookup or static check cannot
produce a live decision.

| Case in the receipt | Target | Theoretical | Executable | Bounded |
|---|---:|---|---|---|
| Original with CZ | 1 | No | No | No |
| Original with CZ | 1/2 | Yes | Yes | Yes |
| Repair with no program | 1 | Yes | No | No |
| Repair asking for the reference | 1 | Yes | No | No |
| Repair asking for the old state | 1 | Yes | No | No |
| Repair missing the phase correction | 1 | Yes | No | No |
| Repair without a budget | 1 | Yes | Yes | No |
| Repair with a one-gate receiver cap | 1 | Yes | Yes | No |
| Repair within all eight caps | 1 | Yes | Yes | Yes |

## Reuse, provenance and tests

The AGS graph linked the historical theorem loader to its hash in the
[Wave 13 draw](../QCAT_HOLO/wave13_transfer/draw.json). The extension
uses that provider without changing the frozen manifest, catalogue or
module. [Existing EH-11](formalgen/ErasurePoint.lean) checks a different
five-qubit code. No experimental record or peer score is overwritten.

The [catalogue](formalgen/recovery_catalogue.json) has 25 declarations
including the four primary results. Live verification checks each unit,
its binders, proposition and axiom reports, then compiles all three
modules together. Only FormalGen's standard allowlist is accepted.
The [nine-case receipt](recovery_receipt.json) binds the generated proof
and circuit source. Reuse with trusted Lean source via
`RecoveryLibrary().certify(["diary", "stream"], extra)`. The class
also serves the prior QCH modules. User requests can supply data only.

```sh
python3 -B -m unittest -v FORMALGEN.tests.test_recovery \
  QCAT_HOLO.q57_recovery.exp32.test_receiver QCAT_HOLO.wave13_transfer.test_transfer
```

The [tests](tests/test_recovery.py) also reject a forged off-diagonal
entry that leaves Bell overlap unchanged, stale sources, a missing kernel,
an unfinished proof, incomplete cost caps and unauthorized wires.
No new optimization trial was opened.
