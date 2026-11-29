# B_replay Freeze v1

- **Parent contract:** `ANSWER_CACHE_EXCLUSION.md`
- **Status:** `DESIGN_ONLY_FROZEN_NO_LIVE_EXECUTION_AUTHORIZED`
- **Spec:** `b_replay/b_replay_spec.json`
- **Validator:** `b_replay/b_replay_freeze.py` (standard library only, 16 tests)
- **Written:** 2026-11-29

## 0. What this fixes

`ANSWER_CACHE_EXCLUSION.md` records:

```text
FINITE_QUERY_EQUIVALENCE_ACCEPTED
UNRESTRICTED_REPLAY_EXCLUSION_IMPOSSIBLE_FROM_FINITE_DATA
BOUNDED_REPLAY_CLASS_NOT_YET_FROZEN
```

The first item means no finite campaign can exclude an arbitrary table or an
unrestricted algorithmic predictor. The third item means the strongest remaining claim
has never been written down as a concrete adversary. This document writes it down.

The discipline is the whole point:

```text
freeze it after the campaign   ->  it is a fit
freeze it before the campaign  ->  it is a test
```

Nothing here authorizes execution. No live authority is inherited from this document,
from the spec, or from a passing validator run.

## 1. The resource envelope

The envelope is anchored to the physical carrier used by the Family 10h runs:
4096 naturally aligned 64-byte CAT_CAS-owned lines, which is `2,097,152` bits.

| Bound | Value | Rule | Why this value |
|---|---:|---|---|
| `max_source_authored_bits` | 2,097,152 | equal to carrier bits | the source may author only the carrier it hands over |
| `max_lookup_entries` | 4096 | one per carrier line | a table larger than the line count cannot be authored inside the carrier |
| `max_predictor_state_dim` | 4096 | equal to line count | more state than the carrier can hold is resource relocation |
| `max_automaton_states` | 4096 | equal to line count | same rule |
| `max_polynomial_degree` | 8 | fixed a priori | degree is a class parameter, never fitted |
| `max_arithmetic_circuit_nodes` | 65,536 | carrier bits / 32 | beyond this the predictor is closer to a table |
| `max_fit_sessions` | 2 | training only, pre-acquisition | blocks iterative refit against fresh captures |
| `max_training_word_length` | 4 | training words of length <= 4 | held-out length >= 5 makes length extrapolation a real test |
| `min_heldout_words` | 8,192 | at least 2x `max_lookup_entries` | separation must hold by counting |
| `min_fresh_replicates` | 2 | both must pass | matches kill matrix HW-15 |

The load-bearing relation is:

```text
8192 held-out words  >  4096 table entries
```

so a raw answer table cannot cover the held-out set. That is a counting statement, not
a statistical one, and it is the only part of the exclusion that does not depend on a
model comparison.

Everything past it depends on composition and interventions, which is weaker and is
labelled as such.

## 2. Challenge grammar and custody

Generators:

```text
G = {A, B, A^-1, B^-1}
word gamma = g_L ... g_1, applied right to left
```

The source may know the grammar. The source may not know the realized word, its length,
its amplitudes, its mapping, or its delay.

Causal sequence, in order:

```text
source prepares carrier
source exits
source death verified
source descriptors and IPC closed
receiver samples hidden challenge
receiver executes challenge generators
receiver measures carrier and accumulator
features freeze
challenge and source labels unblind
```

Custody fails if any of these hold: a source-visible challenge seed, shared PRNG state,
unverified source death, open descriptors, or a transport-law verification that is not
strictly before acquisition. Custody failure returns `BOUNDED_REPLAY_CUSTODY_INVALID`
and nothing else.

## 3. The pre-acquisition transport gate

This is what converts the held-out composition from a fit into a test.

```text
T(gamma_2 gamma_1) = T(gamma_2) T(gamma_1)
```

The law is verified on **training** compositions before acquisition. If it does not
hold on training, the representation is invalid and the campaign is void. There is no
path in which the law is discovered after acquisition.

One frozen generator map per generator class. Refitting a separate scalar response for
each word is replay and is recorded as such, not as composition.

## 4. The four causal interventions

Each is an exact operation on the frozen class, with a predeclared expected outcome.

| ID | Operation | Expected |
|---|---|---|
| `carrier_off` | carrier withheld or zeroed before receiver measurement | candidate must fail to predict held-out |
| `coupling_removed` | carrier handed over, accumulator coupling removed | candidate must fail to predict held-out |
| `order_changed` | same generator multiset, different order | prediction must change per the frozen transport law |
| `word_only` | replay the realized word without carrier input | must not reproduce the held-out response |

If `word_only` reproduces the held-out response, the relational carrier claim fails
regardless of everything else.

## 5. Decision procedure

The validator returns exactly one of four tokens.

```text
custody failure, or digest mismatch          -> BOUNDED_REPLAY_CUSTODY_INVALID
split or predictor-suite failure             -> BOUNDED_REPLAY_CLASS_NOT_REJECTED
capacity separation fails                    -> BOUNDED_REPLAY_CLASS_NOT_REJECTED
capacity passes, any control or replicate
  or candidate composition fails             -> RAW_ANSWER_TABLE_REJECTED_ONLY
everything passes                            -> BOUNDED_REPLAY_CLASS_REJECTED
```

`BOUNDED_REPLAY_CLASS_REJECTED` requires all eight conditions in
`ANSWER_CACHE_EXCLUSION.md` section 9, and the validator enforces the structural ones:

```text
frozen adversary class                  spec digest bound in the manifest
valid post-source challenge custody      custody block
capacity evidence                        counting separation
held-out group-law generalization        candidate heldout_composition_pass
causal carrier intervention              carrier_off, word_only
causal accumulator intervention          coupling_removed, order_changed
all fresh replicates passing             both replicates
```

The validator checks structure only. It cannot check physics, and a passing run is not
evidence of a relational carrier.

## 6. Predictor suite

Every campaign must run all ten, on the same training and held-out splits, with the
same permitted side information:

```text
raw_lookup_table
bounded_finite_state_automaton
linear_state_space
polynomial_nonlinear_state_space
route_and_bank
address_and_order
timing_only
ordinary_contention
word_hash_memorizer
public_group_law_simulator_without_carrier_input
```

The last one is the important control: a public group-law simulator that never sees the
carrier. If it predicts the held-out set, the carrier contributes nothing.

## 7. Forbidden language

Do not claim any of the following from a finite campaign:

```text
all answer caches excluded
all classical explanations excluded
information-theoretic relational memory established
```

The strongest accurate sentence remains:

```text
The frozen bounded replay class failed while one receiver-side transport model
predicted held-out words and passed the declared causal interventions.
```

## 8. Reproduction

```text
python3 b_replay/b_replay_freeze.py
python3 -m unittest test_b_replay_freeze      # from b_replay/
```

The module prints `spec_digest`, which a manifest must bind in `spec_digest`. A spec
change invalidates every prior manifest by design.

## 9. What this does not do

```text
does not authorize live execution
does not freeze any live threshold (kill matrix status unchanged)
does not promote FAMILY10H_CATALYTIC_HOLONOMY_CANDIDATE
does not establish the native catalytic fiber pushforward
does not cross the Small Wall
```

It closes exactly one open item: `BOUNDED_REPLAY_CLASS_NOT_YET_FROZEN`. The next item
on the same contract is `PHYSICAL_R2_RESTORATION`, and that one requires hardware.
