# Compass replay results

[Graph guide](GRAPH.md) · Use the [replay guide](REPLAY_GUIDE.md) to check today’s inputs. The results below describe the recorded runs.

## Experiments and checks

### Compatibility review · 2026-12-20

At `075904e45`, all 15 affected study verifiers and all seven registered
strict FormalGen audits passed with the checkout read-only and networking
disabled. Adaptive Memory still failed its recovery criterion. The verifier
confirmed that negative result. This was a replay of the recorded checks,
not a new acquisition or a claim that the tooling is identical.

| Cases | Checks run in each study |
| --- | --- |
| Blind Refinement, Calibration Drift, Moving Reference, Radical Readout, Selective Resolution, Intervention Calibration, Shared World, New Measurements | `python3 -B verify.py --check` |
| Challenge Memory, Timing Inquiry, Commitment Distance, Rule Recall, Adaptive Memory, Online Map, Strategy Audit | `python3 -B verify.py` and `python3 -B ../../../../FORMALGEN/cli.py audit . --strict` |

The [compatibility check](REPLAY_GUIDE.md#start-here) verified all 1,719
historical pins. Four cases still match the original inputs. The other 15
match the separately reviewed environment. The 14 changed evidence records
differ only in receipt hashes. No recorded Python input changed.

#### Seven measurement consumers

The shared reader matches the SHA-256 in all seven tapes again. The Git
verifier handles 16 V15.1/V16 aliases separately. Run this from the Lab
to check the tape libraries, raw record hashes and nested source links
against the committed tree.

```sh
python3 -B -m _refactor.compass_freeze --revision HEAD CAT_CAS/active/birth_of_a_compass/{anonymous_memory,asking_for_help,challenge_memory,commitment_distance,future_questions,steering_inquiry,timing_inquiry}/tape.json
```

Three of these seven are in the second row above. Future Questions passed
`python3 -B run_future.py check` with Lean 4.35.0 on PATH. The remaining
three also pin the auditor in `proofs.json`. Their ordinary checks correctly
reject today's auditor. Replacing the auditor alone fails because the current
package imports a newer API. Use the [historical proof replay](replay_compass_proofs.sh)
from the Lab with an allocated disk Scratch payload in `AGS_LAB_SCRATCH`,
the project Python environment and Lean 4.35.0 on PATH.

```sh
bash _refactor/replay_compass_proofs.sh
```

Asking for Help, Anonymous Memory and Steering Inquiry passed their original
`check` commands with ten FormalGen modules from `c73aa346a` visible only
inside the replay process. The Lab remains read-only. No historical
receipt is regenerated in place.

### FormalGen compatibility check · 2026-12-14

`ags-graph replay --full --json` verified 1,719 historical entries across 19
manifests. Four had matching inputs. The other 15 had 163 changed pins on 12
shared paths. Ten FormalGen modules affected all 15. The CLI affected seven
and the CAT_CAS path resolver affected six. These were 156 supplemental
and seven support differences. No recorded evidence pin changed.

The current coverage scan also found 156 additional supplemental references
across 11 paths, including nine FormalGen modules, the HOLO receipt helper
and the shared environment resolver. Coverage tracks possible dependencies.
It does not prove each path executed.

With FormalGen at `d9aef17d7`, the resolver at `53ceab530` and Lean 4.35.0,
all 15 affected case verifiers exited successfully. The seven registered
strict CLI audits also passed. Adaptive Memory still reports its negative
result. These checks validate compatibility at those revisions. They do
not reproduce every original run or change any historical pins.

To repeat, inspect the report's `cases` with nonempty `differences`.
From the parent of each `entry`, run only the registered `python3 -B verify.py`
or `python3 -B verify.py --check` and, where listed,
`python3 -B ../../../../FORMALGEN/cli.py audit . --strict`.
The check used a read-only checkout, disabled networking and disk-backed
temporary storage. The [replay guide](REPLAY_GUIDE.md) describes comparison
against the original inputs.

### Partial Trust replay · 2026-12-12

The original [scorer](../CAT_CAS/active/birth_of_a_compass/partial_trust/trust.py)
imports `surfaces.py`, which imports the previous experiment's generator.
The chain also makes bare imports such as `beliefs` depend on startup order.
The [independent command](../CAT_CAS/tools/replay_partial_trust.py) reads
the locked source list from `tape.json` and imports only the experiment's
pure scoring functions. The 52 historical Python dependencies stay pinned.
Changes to the shared implementation select a comparison with that baseline.

```sh
python3 -B -m CAT_CAS.tools.replay_partial_trust
python3 -B _refactor/replay_audit.py audit partial_trust
python3 -B -m pytest -p no:cacheprovider -q CAT_CAS/tests/test_compass_replay.py
```

At `65eb7403`, three runs of each scorer in fresh Python processes with one BLAS thread
gave the following local medians. Elapsed time includes imports, scoring
and output comparisons. Lab file counts come from loaded Python modules.

| Scorer | Loaded Lab files | Directories | Elapsed | CPU |
|---|---:|---:|---:|---:|
| Original `trust.replay(write=False)` | 52 | 18 | 11.077 s | 10.794 s |
| Isolated `replay_partial_trust.check()` | 6 | 3 | 7.867 s | 7.755 s |

The isolated replay left the module search path unchanged. Its 2,560
forecast rows (1,396,524 bytes) and report (144,271 bytes) matched the
committed files byte for byte. Timing varies with host load.

The [tests](../CAT_CAS/tests/test_compass_replay.py) also replay 20,480 paid
decisions from the earlier Prior Revision journal. They reuse recorded inputs
and truth labels, reconstruct purchases and posterior summaries, and compare
the serialized journal with the original. Regenerating physical measurements
remains a separate experiment operation.

### Online Map replay · 2026-12-12

The [isolated replay](../CAT_CAS/tools/replay_online_map.py) reads the sealed
sensor journal and uses the shared predictor. It imports no experiment
scripts. Each arm sees the current public panel and its own past observations.
The replay hashes all five forecasts before revealing the first purchased
answer. The [tests](../CAT_CAS/tests/test_replay_online_map.py) check this
order, coupled answers, rounding, window boundaries and evidence drift.

```sh
python3 -B -m CAT_CAS.tools.replay_online_map
python3 -B _refactor/replay_audit.py audit online_map
python3 -B _refactor/replay_audit.py impact CAT_CAS/_lib/compass_replay.py
```

The replay reproduced 12,800 choices over 32 streams. Both journals and
the report matched byte for byte. The [manifest](replay_manifests/online_map.json)
covers the full historical verifier, including both evidence receipts,
all 25 experiment files and the FormalGen CLI and Lean version pin.
Changes to the shared replay library select both Online Map and Partial Trust.
The new driver stays outside the historical manifest.

Local medians at `a31f45fb` from three runs per scorer in fresh Python 3.14 processes
with NumPy 2.3.5 and one BLAS thread include imports and output checks.
The original scorer checks the decisions and report. The isolated command
also checks the redacted journal and blind forecast digest. The timings
exclude measurement generation and Lean verification.

| Scorer | Loaded Lab files | Directories | Elapsed | CPU |
|---|---:|---:|---:|---:|
| Original `online.replay(write=False)` | 54 | 19 | 4.670 s | 4.417 s |
| Isolated `replay_online_map.check()` | 5 | 2 | 4.324 s | 4.088 s |

### Adaptive Memory replay · 2026-12-12

The [isolated replay](../CAT_CAS/tools/replay_adaptive_memory.py) issues
12,800 decisions using the frozen policy and the paid journal. It verifies
the public commitment and action log before opening hidden faces. It then
reconstructs the paid observations for both splits and scores 22 methods.
The action log and report matched `94ee5372` byte for byte. The negative
recovery result is intentional. The policy won 16 of 32 early comparisons
against the parent, below the required 20.

```sh
python3 -B -m CAT_CAS.tools.replay_adaptive_memory
python3 -B _refactor/replay_audit.py audit adaptive_memory
python3 -B _refactor/replay_audit.py impact CAT_CAS/_lib/compass_measurements.py
```

Local medians from three fresh runs per scorer with Python 3.14, NumPy
2.3.5 and one BLAS thread include imports and output checks. Training,
measurement generation and Lean verification ran separately.

| Scorer | Loaded Lab files | Directories | Elapsed | CPU |
|---|---:|---:|---:|---:|
| Original `forget.replay(write=False)` | 60 | 21 | 3.849 s | 3.570 s |
| Isolated `replay_adaptive_memory.check()` | 7 | 2 | 2.871 s | 2.769 s |

The [manifest](replay_manifests/adaptive_memory.json) checks 127 files,
including all 33 experiment files. Changes to the measurement reader select
all four isolated replays. Changes to [map arithmetic](../CAT_CAS/_lib/compass_map.py)
select Online Map, Adaptive Memory and Rule Recall.

### Rule Recall replay · 2026-12-12

The graph traces the [isolated scorer](../CAT_CAS/tools/replay_rule_recall.py)
to 10 Python files in two directories, including the entry point. The
[original scorer](../CAT_CAS/active/birth_of_a_compass/rule_recall/recall.py)
reaches 62 across 22 directories. The [manifest](replay_manifests/rule_recall.json)
checks 131 files against `050c51f4`, including all 28 Rule Recall files.

```sh
python3 -B -m CAT_CAS.tools.check_compass_generation rule_recall
python3 -B -m CAT_CAS.tools.replay_rule_recall
python3 -B _refactor/replay_audit.py audit rule_recall
python3 -B _refactor/replay_audit.py impact CAT_CAS/_lib/compass_recall.py
```

Four independent observers each issue seven forecasts per panel after
warmup. The replay checks the commitment over 143,360 forecasts and the
action log before opening the raw journal. It then reconstructs paid views,
filters compatible rules after each purchase and recomputes all 109 score
groups. Actions and the report match byte for byte. Strict early recall
succeeded in 58 of 64 streams. On shuffled panels, false recall occurred
on 90 of 1,922 forecasts across 42 of 64 streams.

### Active question audits

The [independent query audit](../CAT_CAS/tools/audit_compass_queries.py)
reconstructs decisions from public panels and previously purchased answers.
It checks two 16-site probability vectors per decision, the recall forecast
and the live forecast. It then checks the raw measurements and reproduces
both experiments' score reports and audit receipts byte for byte.

| Frozen experiment | Decisions | Probability vectors | Score groups | Files checked against Git |
|---|---:|---:|---:|---:|
| [Challenge Memory](replay_manifests/challenge_memory.json) | 81,920 | 163,840 | 52 | 147 |
| [Timing Inquiry](replay_manifests/timing_inquiry.json) | 163,840 | 327,680 | 48 | 162 |

Both historical audits import seven names from Rule Recall's `reconstruct.py`.
That import accounts for the same 62 reachable Python files in each audit.
The shared path has three explicit Python files. Fresh imports load five
Lab files including package initialization, across two directories. The
original audits load 74 and 77 Lab files across 23 and 24 directories.
The historical verifiers and Lean checks remain separate.

```sh
python3 -B -m CAT_CAS.tools.audit_compass_queries
python3 -B _refactor/replay_audit.py impact CAT_CAS/_lib/compass_query_audit.py
python3 -B _refactor/replay_audit.py audit challenge_memory
python3 -B _refactor/replay_audit.py audit timing_inquiry
python3 -B -m pytest -p no:cacheprovider -q CAT_CAS/tests/test_compass_query_audit.py
```

The Timing Inquiry audit checks threshold selection and the control coin
against the frozen training totals. To reproduce the fit from the earlier
streams, run `python3 -B train_timing.py` in
[Timing Inquiry](../CAT_CAS/active/birth_of_a_compass/timing_inquiry).

### Commitment Distance

The [independent replay](../CAT_CAS/tools/audit_compass_distance.py) uses the
shared query observer. Its live forecast and stored word allow each threshold
to be scored separately. The graph reaches 9 Python files in 2 directories,
compared with 80 in 25 directories for the historical `audit_distance.py`.
The [manifest](replay_manifests/commitment_distance.json) preserves the
historical verifier and transfer driver at `993fa12c`.

The replay recovered the 491,520 training choices from Timing Inquiry and
searched all 698 candidates. It then used the paid journal to reproduce
430,080 held-out choices. It checked the action digest and forecast
commitment before opening held-out measurements. All 64 stream records,
48 score groups, five paired comparisons with 20,000 resamples, and the
audit receipt matched byte for byte. The fit failed both registered tests
of learned distance. The supplied one-match lead passed its controls.

```sh
python3 -B -m CAT_CAS.tools.audit_compass_distance
python3 -B _refactor/replay_audit.py audit commitment_distance
python3 -B _refactor/replay_audit.py impact CAT_CAS/_lib/compass_query_audit.py
```

### Lean receipts and numerical checks

The [shared checker](../CAT_CAS/tools/audit_compass_proofs.py) pins each
receipt before reading the theorem names. It checks the original verifier
and Lean source hashes, then reruns the [kernel check](../CAT_CAS/_lib/compass_verification.py)
and compares the exact version, dependencies, status and both certificate
hashes. Radical Readout (6 statements), Selective Resolution (25),
Intervention Calibration (14), Shared World (12) and New Measurements (13)
matched all 70 reports. Keep the numerical checks in the impact plan,
including Radical Readout's comparison of Lean literals to the computed
tables. Selective Resolution's full census requires the
[published table in managed Scratch](../CAT_CAS/active/birth_of_a_compass/selective_resolution/README.md#reproduction).
Its SHA-256 and all 1,663,449 rows were checked.

The checker also reconstructs two proof chains from Measurement. Blind
Refinement adds 9 statements in Blind, 8 in Sweep and 4 in Pulse. Calibration
Drift adds 17 in Renewal. Moving Reference checks 18 standalone statements
and pins the boundary result. These bring the total to **126 distinct
statements** across eight experiments. Each composed stage checks its
expanded source hash and the full inherited axiom report before accepting
the new declarations.

Changing `Sweep.lean` or `Pulse.lean` selects
[Blind Refinement](replay_manifests/blind_refinement.json),
[Calibration Drift](replay_manifests/calibration_drift.json) and
[Moving Reference](replay_manifests/moving_reference.json). The last two
depend on the earlier results through recorded hashes. A named receipt
such as `pulse_verification.json` also links its sources to the exact
checker `verify_pulse.py`. Those path links survive a source edit. Only
the replay audit establishes whether the bytes still match.

The import resolver follows paths exported by modules it can locate
statically. Calibration Drift's `certify.py` loads its own `experiment.py`
via `bench.HERE`, despite another file with the same name in Blind
Refinement. Moving Reference's `lab.HERE` leads to the FormalGen package.

```sh
compass=CAT_CAS/active/birth_of_a_compass
python3 -B -m CAT_CAS.tools.audit_compass_proofs
python3 -B _refactor/replay_audit.py impact "$compass/blind_refinement/Pulse.lean"
python3 -B _refactor/replay_audit.py impact "$compass/new_measurements/Measurement.lean"
python3 -B _refactor/replay_audit.py impact "$compass/selective_resolution/results.json"
python3 -B -m pytest -p no:cacheprovider -q CAT_CAS/tests/test_compass_distance.py CAT_CAS/tests/test_compass_proofs.py
```

### Compass measurement generation · 2026-12-12

The [generator](../CAT_CAS/_lib/compass_generation.py) reads only the pinned
Coordinate Invention and Language Growth template journals. It reconstructs
the passive drift, paired emissions, reversible reads and restoration receipts.
The [mapped panel builder](../CAT_CAS/_lib/compass_panels.py) supplies the
same public faces and sign-preserving permutation for Online Map and Adaptive
Memory. Together these load seven Lab Python files in one directory, including
package initialization. The frozen experiments retain their original imports.

```sh
python3 -B _refactor/replay_audit.py impact CAT_CAS/_lib/compass_generation.py
python3 -B -m CAT_CAS.tools.check_compass_generation
python3 -B -m pytest -p no:cacheprovider -q CAT_CAS/tests/test_compass_generation.py
```

The [check](../CAT_CAS/tools/check_compass_generation.py) covers 28,416
panels and 768 receipts across eight acquisitions. It compares the complete
raw journals for Partial Trust, Online Map, both Adaptive Memory splits
and Rule Recall. It also checks the paid projections for Adaptive Memory
and Rule Recall. Prior Revision and Strategy
Audit mix learner state with measurements. For those, the check pins the
whole journal and compares the generated measurement columns in their
original order. A separate integration run passed the regenerated panels
through the frozen policies and reproduced all three combined journals byte
for byte. The Strategy Audit fit and report also matched.
