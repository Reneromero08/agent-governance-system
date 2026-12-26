# 📌 Wave 13 · What can a QCH theorem predict before measurement?

Research-Gate: diagnostic negative result for qch-transfer/001. STOP_LOCAL_TUNING.

**Keep the FormalGen library for checking what a claim requires. Use the
direct procedures for these decisions.** On 128 fresh questions, one
hand-selected QCH rule made 121 definite forecasts, all correct. It
deferred seven. The ordinary procedures made exactly the same calls and
deferrals. The cycle draw contained only failures, so it could not establish
that the rule distinguished both classes there. No additional tuning.

[Charter](GOAL.md) · [Frozen protocol](PLAN.md) · [Registration](../../_research/gates/qch-transfer/001.plan.json)
· [Decision](../../_research/gates/qch-transfer/001.result.json) · [Paired rows](pairs.json)
· [All witnesses and costs](scores.json) · [FormalGen guide](../../FORMALGEN/README.md#qch-theorem-library)

## What changed in FormalGen

The [source manifest](library.json) follows the
[master ledger](../MASTER_REPORT_CATALYSIS_IS_THE_HOLOGRAM.md). The 140 named
results comprise 30 CatOS results from v4.44–4.46 and 110 from Waves 1–11.
The [catalogue](catalogue.json) also exposes 140 supporting public theorems.
Of the 140 named results, 118 have explicit binder text. A binder may be a
parameter. Implications inside the proposition can also contain assumptions.

The [library](../../FORMALGEN/formalgen/theorem_library.py) pins the source
bytes, queries the public types and sends the complete public theorem list
through the existing FormalGen Lean 4.37.1 certifier. Two modules need an
explicit natural number binder on three vector constructors under strict
implicit-argument checking. The adapter compares the printed public theorem
types with the originals. The original proofs and seven measured
[mechanisms](../formalgen_mechanisms/) retain their own evidence.
Lookup reads a pinned statement. Certification runs Lean on a trusted new
argument together with its selected source.

**Why the distinction matters.** The [Wave 11 quorum theorem](../wave11_swarm_and_oracle/qcat_v11_swarm_and_oracle_invariants.lean)
bounds the number of surviving residents. Its statement contains no
mapping from residents to modes. In the [actual layout](../wave11_swarm_and_oracle/qcat_v11_swarm_memory_suite.py),
keeping slots 0 through 7 preserves all 28 bulk and middle modes. Keeping
the eight even slots preserves only 14. All eight middle groups must be
represented, each with two choices, giving 2⁸ = 256 complete subsets
among 12,870. The contiguous example holds. This historical example was
known before registration and excluded from the trial.

## The prospective test

The plan was committed at `b52d63a6c`, the implementation including both
sides of the experiment at `5fa28be17`, and the [draw](draw.json) plus
[forecasts](forecasts.json) at `c9d0d8e7f` before opening the [targets](truth.json).
One fresh seed. No trained labels, model search, redraws or parameter tuning.
There were 32 questions per panel. The instruments and their models were
known. The particular cases and their measured outcomes were new. Public
inputs and oracle code were available for inspection. Separate workers and
Git ordering enforce the experiment protocol, with no claim of an external
blind evaluator.

A **yes** means every possible pair requiring different answers has
incompatible observations. A **no** supplies two states and a shared
observation. A **defer** sends the case to the full instrument.

| Panel | Yes | No | Defer | True yes / no | Wrong definite | Count-only misses | Reversal changes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| HFS5 residents | 16 | 16 | 0 | 16 / 16 | 0 | 16 | 0 |
| Compass routes | 14 | 18 | 0 | 14 / 18 | 0 | 4 | 0 |
| Primon gas | 2 | 27 | 3 | 5 / 27 | 0 | 2 | 0 |
| Primon cycle | 0 | 28 | 4 | 0 / 32 | 0 | 0 | 0 |

The count-only rival gets the best constant decision in hindsight for
each number of residents, routes or axes on the definite calls. Both
state order with labels and coordinate order were reversed. All 128
calibration, margin and outcome checks passed, including explicit common
readings for the 89 definite negative calls. Every gas deferral resolved
to yes, every cycle deferral to no. The gate's cycle “failed correctness”
flag records the missing class. The intervention also failed there.
These are finite counts. No population accuracy estimate follows.

* **Storage.** Four new layouts of 24 HFS5 files, 12 survivors per case,
  three to six requested modes. The independent target mounted each
  survivor, audited its root and checked the bytes. In case 0, modes
  1, 7 and 8 survived. Mode 15 was absent. The zero state and a change
  in mode 15 have identical survivor replies. Independence of slot values
  makes single changes sufficient. This is a placement experiment with
  trusted roots and withheld files, with no live device failure.
* **Compass.** The predictor used the conjugation table. The
  [sensor](../../CAT_CAS/active/birth_of_a_compass/compass_world.py)
  composed actual routes and ran every signed frame at all four dirty
  phases. Each call checked byte-for-byte tape return. The question was
  one pair product. Grouping exact replies sufficed.
* **Primon.** Each panel used the fixed [E17 dictionary](../../CAT_CAS/active/birth_of_a_compass/knowability_engine/universal/dictionary.json),
  seven pure states and 21 two-atom mixtures per case. Only rounded
  calibration reached the predictors. The target independently intersected
  closed rational boxes using the saved 68-bit fractional values. The
  benchmark covers this finite dictionary, independent coordinate noise
  and the drawn weights. It cannot certify a continuous physical spectrum.

## Why a tie was possible

For each pair with conflicting answers, take the greatest absolute gap
over coordinates. Let M be the smallest such gap over pairs, less twice
the noise radius. Under independent closed intervals, M > 0 is necessary
and sufficient for recovery. Equality allows a common reading.

A coordinate calibration error of at most e moves each difference by at
most 2e. Taking maxima and minima preserves that bound. The [Lean bridge](Transfer.lean)
uses [Wave 7 GR theorem 10](../wave7_gr/qcat_v7_holographic_gr_derivation.lean)
on the signed margin and its negation. Each panel checks the generic
lemmas and 32 concrete conditional statements in Lean. A positive lower
bound gives yes. A nonpositive upper bound gives no. Otherwise both
sign outcomes fit the integer bound. Lean checks the implication.
The [independent audit](grading.py) checks the extremal pairs, real
coordinate errors and answer labels. Lean has no proof of the Python
instruments or of their physical calibration.

There is a structural reason the direct rival can match this rule.
Checking that every conflicting pair has some coordinate above the
threshold is exactly the test on the minimum of the maxima. The rival
can stop on its first definite collision. With exact data it can often
group equal replies or check membership directly. The theorem supplies
a reusable explanation and an auditable boundary for abstaining. A new
forecast advantage would require information or a constraint absent from
that direct check. Faster proof evaluation alone cannot add a distinction.
No claim of automatic theorem selection, transfer of a physical law, or
discovery of a new empirical mechanism.

## Full bill

Cold subprocess seconds per panel. Live includes acquisition, serialization,
imports, solving, Lean where used, returning the evidence, and actual fresh
fallback processes. QCH also runs the reversal control. The shared column
charges one quarter of the 63.809 s library build to each panel. The
standalone column charges all of it. The native target can skip calibration.
The best conventional route is chosen separately in hindsight per panel.

| Panel | QCH standalone | QCH shared | QCH live | Arithmetic only | Direct | Full target | Shared / cheapest |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| HFS5 | 65.356 | 17.499 | 1.546 | 0.238 | **0.199** | 0.757 | 87.83× |
| Compass | 66.608 | 18.751 | 2.799 | 1.441 | **0.526** | 7.442 | 35.65× |
| Gas | 65.649 | 17.792 | 1.840 | 0.324 | 0.308 | **0.225** | 79.04× |
| Cycle | 65.557 | 17.700 | 1.748 | 0.303 | 0.296 | **0.111** | 159.63× |

Across the draw, one build plus QCH service took 71.742 s (111.271 measured
CPU seconds). The cheapest correct combination took 1.061 s (0.856 CPU
seconds). Giving QCH a free build still leaves 7.933 s. The unproved
arithmetic took 2.305 s and the direct methods with fallback took 1.330 s.
Every panel missed the required 10% saving plus 10% timing reserve.
A single cold run per route includes host contention. No speed estimate for
other hosts or proof systems is implied.

* [Library installation](installation.json) checked 457,013 source bytes,
  published 115,842 index bytes and peaked at 893.45 MiB for the largest
  process. The largest process among the four selected conventional routes
  reached 42.01 MiB. RSS is a high-water mark per process, excluding a
  simultaneous aggregate of all children.
* [Forecast workers](forecast_host.json) recorded 1,204,220 primary
  conflicting-pair comparisons plus the same number for the reversal,
  and 100,541 bytes of Lean source across four applications. QCH worker
  requests and responses together used 142,317 bytes. The selected direct
  routes used 166,637 bytes with the full target traces. The returned
  label lists used 679 bytes across panels.
* [Target workers](target_host.json) recorded 96 files, 258,048 logical
  bytes, 393,216 allocated bytes, 3,072 trusted root bytes and 384 mounts
  covering 1,032,192 logical file bytes. These totals exclude the separate
  smoke test and replay. Compass covered 12,288 hidden frames, 1,179,648
  tape calls and 11,796,480 moves. Each Primon panel used 896 supports and
  1,344 complex readings before fallbacks. Calibration read the 2,144-byte
  dictionary in each Primon panel. The original construction of this
  existing instrument and human development time are outside the service.
* Common experimental work across all competing routes took 10.319 s for
  the forecast stage and 9.322 s to open the targets and run every
  fallback. [Independent grading](grading_host.json) took 2.548 s.
  Those stage totals already include timed worker calls. Do not add them
  a second time to deployment costs. Git, publication of the research
  report and subsequent verification are separate from serving a question.

## Replay

From the Lab root, use a disk-backed managed Scratch environment and one
worker at a time. Set `FRESH` to a new, nonexistent subdirectory in the
managed payload. Verification preserves the registered costs.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -B -m unittest -v QCAT_HOLO.wave13_transfer.test_transfer
python3 -B -m FORMALGEN.formalgen.theorem_library --verify all
python3 -B -m QCAT_HOLO.wave13_transfer.trial --verify
python3 -B -m QCAT_HOLO.wave13_transfer.trial --replay "$FRESH"
python3 -B -m _tools.research_gate --status | grep 'qch-transfer/001'
```

`--verify` reconstructs the public inputs, checks hashes and all witnesses,
recomputes the cost comparison and checks the gate evidence. `--replay`
also runs the four live Lean applications, recreates HFS5 storage and
repeats every independent target and fallback. The replay must match the
saved forecasts and outcomes. The library check separately compares every
source and public theorem with the catalogue.
