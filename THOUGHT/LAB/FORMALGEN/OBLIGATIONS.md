# 📌 P0 · When can a computation forget?

Research-Gate: diagnostic theory, live kernel certification and replay. No optimization or timing promotion.

[FormalGen](README.md#qch-theorem-library) · [Roadmap](../QCAT_HOLO/ROADMAP.md)
· [Board](../_refactor/handoffs/KBQA-20261226091410.md) · [Lean catalogue](formalgen/obligation_catalogue.json)
· [Verification receipt](obligation_verification.json) · [Tests](tests/test_obligations.py)

**Keep only what a future answer or a promised return can still distinguish.**
A program can know the answer and still owe two different tapes. When
that happens it can keep the distinction, pay the debt before merging,
or budget for another source of information. The following check prices
the first choice in clean bits at one boundary.

## P0 · Safe forgetting

Run from the Lab root with Lean 4.37.1 installed.

```sh
python3 -B -m FORMALGEN.formalgen.obligations --demo
python3 -B -m FORMALGEN.formalgen.obligations --assess FORMALGEN/forgetting_cases.json
python3 -B -m FORMALGEN.formalgen.obligations --show forget.minimum_labels
```

The [three histories](forgetting_cases.json) come from the
[Compass sweep](../QCAT_HOLO/p0/OBSERVER.md). The same public state is
reached on all three. Suppose the first returning bit toggled a loan.
The [receipt](forgetting_receipt.json) gives this result when the visible
borrowed bit is zero.

| Initial left | Final controller and cell | Return owed | Clean label |
|---|---|---|---|
| 1000 | 0, 1 | 0 | 0 |
| 0010 | 0, 0 | 1 | 1 |
| 0100 | 0, 0 | 0 | 2 |

The last two histories force different returns. **Three labels need two
clean bits.** Settle the toggle before this cut and only two labels remain,
so one bit suffices. That correction itself can cost work. The sweep uses
a hypothetical loan. Its real read-only input can also supply information.

In [SafeForgetting.lean](formalgen/SafeForgetting.lean), history x gives a
future F(x) and a permutation Pₓ of every possible original tape d. The
visible tape is z = Pₓ(d). At fixed z the unresolved pair is

    (F(x), Pₓ⁻¹(z)).

* `forget.safe_iff` proves a label admits a decoder exactly when equal
  labels at a common z imply equal pairs. F may be a function over all
  legal continuations. Include differences in legality in F.
* `forget.predictive_iff` proves that F alone works precisely when each
  equal-future class uses a single permutation. `change_debt` proves the
  inverse-then-relabel correction for arbitrary permutations.
* `forget.minimum_labels` proves necessity by counting possible decoded
  pairs and sufficiency by indexing distinct pairs separately at each z.
  The maximum dictionary length over z is exact. Counting global pairs
  without conditioning on z can overcharge.
* `forget.checked_minimum` connects the finite check to the bound for
  every candidate label count and rules out every smaller bit width.

### Submit a cut

Give [the checker](formalgen/obligations.py) a nonempty JSON array. Each
row has a `future` array of natural-number answers in a common order
and a `permutation` array mapping each original tape index to its current
index. Both domains are shared across rows. Use `--assess -` for stdin.
A common empty future is legal. A single tape symbol models no dirty bits.

For every row i and current tape z, use `encode[i][z]` as the label.
Look it up in `decode[z]` to recover the future and original tape. The
collision triple gives zero-based row indices and z. A null collision
means the future label suffices. The kernel rechecks both inverse laws,
every indexed decoding, the collision or its absence and both minima.
`--require-predictive` exits 2 on a verified collision. Malformed requests
and failed proofs exit 1. Ordinary successful certification exits 0.

**Boundary of the claim.** Supply all reachable histories, complete future
semantics, one public context and every initial tape for every history.
The checker cannot discover omitted suffixes or hidden side information.
The finite tables can be large. Their enumeration, storage and transition
costs remain chargeable. No running-space or C-Wall 2 speedup follows.

## P0 · Interruption repair

[Interruption.lean](formalgen/Interruption.lean) models the byte operations
of the [borrowed square](../QCAT_HOLO/p0/RUNTIME.md). Two low bits are
arbitrary. The next two track XOR debt. All six upper bits start clean
and count toward the runtime bill.

* `interrupt.every_cut` proves that repairing after any prefix, including
  the empty and complete prefixes, returns the exact starting byte. The
  modeled abort path discards its private target.
* `interrupt.complete_table` proves the successful program restores the
  byte and XORs exactly the tags selected by both predicates over any
  finite row list. The predicates must repeat consistently. A unique
  matching row is a separate obligation of the caller.

The model assumes exclusive access, an atomic byte replacement and a
handler that finishes. A low-bit-only update breaks the proof, as
`torn_update_fails` demonstrates. The Python regression reconstructs the
three histories above and checks all 108 interruption cases for those
jobs. The original runtime replay covers 42,080 interruptions, 26,832
nonempty repairs and 4,128 normal loans. The direct lookup still wins.

## P1 · Compass survival

[CompassSurvival.lean](formalgen/CompassSurvival.lean) starts after
[pool discovery and calibration](../CAT_CAS/active/birth_of_a_compass/new_measurements/SURVIVAL.md).
The balance is r + kM, with known residue 0 ≤ r < M and unknown k.
Request r + 1. A refusal establishes the balance before the reply fee.
An acceptance leaves at least M − 1 before that fee. The algorithm
receives no k or upper bound.

For n rounds charging fee f each, plus a final bill t for verification,
communication and service, `survival.sharp_margin` proves

    positive final balance for every k   ⇔   r > nf + t.

This exact threshold charges idle replies and the full promised window.
The Lab schedule uses n = 512, f = 40h and
t = h × (40 × (64 + 256) + tariff(first)) for h members. Shorter actual
service can cost less. `survival.survival_and_discovery` proves that under
this margin, refusal identifies the original amount including prior
spending exactly when k < n. `survival.exact_report` also requires that
the total fit in the message. Otherwise the observer abstains.

Exact affordability before fees, a free refusal apart from its fee,
a correct ledger and stable congruences are assumptions. The proof
does not guarantee survival during calibration. Paying for just the
next reply can reveal a balance while consuming the last credit.
The [independent replay](../CAT_CAS/active/birth_of_a_compass/new_measurements/survival_audit.py)
checks 96 simulated worlds and 2,335,971,821 charged credits.

## P1 · Optimal quantum recovery

[DecoderOptimality.lean](formalgen/DecoderOptimality.lean) implements
[Experiment 32's upper-bound argument](../QCAT_HOLO/q57_recovery/exp32/METHOD.md).
Each column is a conjugated Kraus operator on finite surviving support.
Real and imaginary parts are explicit. The output is a qubit.

* `optimal.weak_duality` sums the positive slack of I₂ ⊗ Y − C on
  unrestricted columns. Trace preservation reduces the summed upper
  form to Tr Y. The matrix score uses the full complex quadratic form.
* `optimal.attained_optimum` proves that a trace-preserving program
  matching this feasible bound is optimal among all finite such lists.
  A plausible numerical match alone cannot discharge either hypothesis.
* `optimal.flag_matrix_optimal` proves the exact half-erasure optimum
  **5/8**. Pass the data levels through and emit |0⟩ on the flag.
  Y has diagonal (1/4, 1/4, 1/8). The slack reduces to a sum of squares.
  The [joint check](formalgen/obligation_library.py) compares all 36
  scaled entries with the earlier [survivor matrix](formalgen/FlaggedRecovery.lean).
  Its mixed fallback also scores 5/8. The fixed marginal score is 9/16.

This proves one exact optimum and a general verification rule. The 32
floating-point estimates remain numerical. The [access and cost
checks](RECOVERY.md) still apply separately to physical program claims.

## Reproduce and extend

The [provider](formalgen/obligation_library.py) exposes 12 selected results
among 34 public theorems. `--show` retrieves a statement. `--verify` checks
each source digest, its full types and axiom reports, all four modules
together and the separate Experiment 32 link. The Wave 13 manifest and
the earlier recovery catalogue remain pinned independently.

```sh
python3 -B -m FORMALGEN.formalgen.obligations --list
python3 -B -m FORMALGEN.formalgen.obligations --verify
python3 -B -m unittest FORMALGEN.tests.test_obligations FORMALGEN.tests.test_recovery QCAT_HOLO.q57_recovery.exp32.test_receiver QCAT_HOLO.wave13_transfer.test_transfer
python3 -B -m QCAT_HOLO.p0.check_runtime --check
python3 -B -W error CAT_CAS/active/birth_of_a_compass/new_measurements/survival.py --check
python3 -B -W error CAT_CAS/active/birth_of_a_compass/new_measurements/survival_audit.py
```

For a trusted new Lean argument, use
`ObligationLibrary().certify(["forget", "interrupt"], source)`.
The lookup chain also includes [prior recovery](RECOVERY.md) and
[Wave 13](../QCAT_HOLO/wave13_transfer/README.md). Only the pinned kernel
can certify a new proof. No numerical experiments are promoted by lookup.
