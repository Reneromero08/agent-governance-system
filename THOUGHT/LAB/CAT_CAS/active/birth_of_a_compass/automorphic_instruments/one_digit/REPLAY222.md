# Replaying the 222–224 Compass experiment

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh primary222.py grade --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose wave readings before seeing the comparison values
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros

The [blind test](BAND222.md), [cutoff study](LOCAL222.md)
and [question costs](DISCLOSURE222.md) use 75 JSON records and a
[36-line journal](t222_integrals.jsonl). This experiment uses
the [existing software setup](REPLAY212.md), including PARI/GP
2.17.3 and Lean 4.35.0. Set `PARI_GP` and `THOUGHT_LEAN_BIN`
to the executables and `TMPDIR` to a writable managed
disk-backed Scratch payload. The [launcher](../compass_cpu.sh)
keeps the low-priority numerical jobs on logical CPUs 8–11 with
one thread per math library. Run these commands in sequence
from this directory. They need no GPU.

## Verification

Checks read the existing records and refuse drift. They
do not replace forecasts. Reverse replay changes evaluation
order where supported, while the committed record order
stays fixed. The direct check repeats both meshes without
using cached answers and checks the original journal.

```bash
set -eo pipefail
export LEAN_NUM_THREADS=1
run_compass222() {
    bash ../compass_cpu.sh "$@"
}

run_compass222 band222.py panel --check --workers 1
run_compass222 band222.py search --check --workers 1
run_compass222 band222.py edges --check --workers 1
run_compass222 band222.py predict --check --workers 1
run_compass222 band222.py extend --check --workers 1
run_compass222 band222.py sparse --check --workers 1
run_compass222 band222.py select --check --workers 1
run_compass222 band222.py queue --check --workers 1
run_compass222 band222.py policy --check --workers 1
run_compass222 band222.py strategy --check --workers 1
run_compass222 queries222.py ask --check --workers 1
run_compass222 radius222.py --check --workers 1
run_compass222 queries222.py profile --check --workers 1
run_compass222 queries222.py clip --check --workers 1
run_compass222 shared222.py freeze --check --workers 1

run_compass222 cutoff222.py archive --check --workers 1

run_compass222 band222.py wave --check --workers 1
run_compass222 band222.py match --check --workers 1
run_compass222 sealed222.py match --check --workers 1
run_compass222 band222.py fourth --check --workers 1
run_compass222 sealed222.py fourth --check --workers 1
run_compass222 band222.py weights --check --workers 1
run_compass222 band222.py fold --check --workers 1
run_compass222 band222.py phase --check --workers 1

run_compass222 band222.py direct --check --workers 2 --gp "$PARI_GP"

run_compass222 sealed222.py deliver --check --workers 1
run_compass222 shared222.py deliver --check --workers 1
run_compass222 sealed222.py respond --check --workers 1
run_compass222 shared222.py respond --check --workers 1

run_compass222 observer222.py supply --check --workers 1
run_compass222 observer222.py choose --check --workers 1
run_compass222 local222.py gauge --check --workers 1
run_compass222 local222.py local --check --workers 1
run_compass222 cutoff222.py study --check --workers 1
run_compass222 observer222.py grade --check --workers 1
run_compass222 cutoff222.py verify --check --workers 1

run_compass222 sealed222.py grade --check --workers 1
run_compass222 sealed222.py questions --check --workers 1
run_compass222 sealed222.py judge --check --workers 1
run_compass222 primary222.py grade --check --workers 1
run_compass222 sealed222.py evaluate --check --workers 1
run_compass222 disclose222.py paired --check --workers 1
run_compass222 sealed222.py verify --check --workers 1
run_compass222 disclose222.py stress --check --workers 1
run_compass222 disclose222.py original --check --workers 1
run_compass222 disclose222.py shared --check --workers 1
run_compass222 disclose222.py geometry --check --workers 1
run_compass222 disclose222.py cross --check --workers 1
run_compass222 disclose222.py single --check --workers 1
run_compass222 disclose222.py pooled --check --workers 1

# Optional regeneration of both saved high-precision digit solves.
# The independent tests below need only their committed outputs.
run_compass222 primary222.py digits --check --workers 1 --gp "$PARI_GP"
run_compass222 confirm222.py --check --workers 1
run_compass222 third222.py --check --workers 1
run_compass222 liberty222.py --check --workers 1
run_compass222 rebuild222.py --check --workers 1
run_compass222 subsets222.py --check --workers 1
run_compass222 figure222.py --check --workers 1

run_compass222 -m unittest -q test_readings222 test_222 test_220 test_reach218 test_218 test_216 test_prefer214 \
    test_replace214 test_fold214 test_shift212 test_cut212 test_rules212 \
    test_choice210 test_game210 test_witness210 test_support210 test_208 \
    test_four208 test_journal208 test_joint208 test_gas_boxes208
run_compass222 -m pytest -o addopts='' -q -p no:cacheprovider \
    ../../../../../FORMALGEN/tests/test_formalgen_integrity.py
run_compass222 ../../../../../FORMALGEN/cli.py audit . --strict
```

## Record order

Git establishes the order of the recorded versions. It cannot
certify an operator's knowledge, a private holdout or an
independent clock. The reference computations were performed
in the same lab.

| Commit | Evidence |
|---|---|
| `cccf364a` | [Original registration](TRANSFER222.md) before generating the panel |
| `49dc49c2` | Catalogue, public integers, initial searches and fits |
| `f05082af` | Baseline forecasts and [extra cutoff prediction](CUTOFF222.md) |
| `f11e0ba0` | One-weight interventions and original requests |
| `69ffeb98` | Enlarged uncertainties, requests and profile forecasts |
| `4df6a00a` | Shared purchases and separate rounding repair |
| `e88cd569` | [Local reader plan](WINDOW222.md) and earlier cases |
| `5615e8e1` | Comparison waves and reciprocal triples on five lists |
| `73470b15` | Fourth-zero predictions |
| `61f3ecbf` | Two coefficient grids and fivefold comparison |
| `1811b104` | Both direct meshes and the journal |
| `6ba5876a` | Restricted replies on three pairs of lists |
| `9ebcde37` | All six decision lists before full disclosure |
| `d75926f4`, `6220e179`, `4a1fdb73` | Baseline, product rules and primary grading |
| `f7e1269e` | Independent scalar diagnostic |
| `52ddb7f1`, `04805608` | Supplied locations and three local predictions per packet |
| `e42465ba`, `d1e9bc59`, `0a9a3ace` | Local scoring, cutoff verification and Lean checks |
| `d71f5ae0` | Disclosure geometry and [projection](THIRD222.md) and [wave](REBUILD222.md) follow-ups |
| `bc521323`, `df270f1e` | Shared costs and interval cross-checks |
| `a60c1ab3` | Extra precision on the disputed cell |
| `6a5c30cf`, `75bb78c7` | Full three-variable projections and six reconstructions |
| `98767d0e` | Supplemental arithmetic checks |
| `2bb1ea0e` | Strict endpoints at 43 and [subset experiment](SUBSETS222.md) |
| `702a8a48` | [All sixteen subsets](t222_subsets.json) |

The [local reader](observer222.py) was sealed before local
scoring. The global comparison and main grades were already
available in the repository at that point. Its inputs were
restricted to the supplied locations, rounded packets and
settings. The three-variable, six-wave and subset studies
were specified after seeing earlier grades on these states.
They cannot improve the score of the original registration.

### Reproduction details

* Use [the profile score](t222_primary.json) for the registered
  primary. The inherited [baseline record](t222_results.json)
  calls its midpoint primary within the old four-list
  comparison. It also contains earlier control tests whose
  targets differ from the current registration.
* Use [radius222.py](radius222.py) for stress questions. An
  inherited path assumed there would be no open questions
  before enlarging the radii. There was one here. The adapted
  version keeps that question and its first enlarged level
  in separate experiments. See [the cost analysis](DISCLOSURE222.md).
* The [direct record](t222_direct.json) has SHA-256
  `82bb359416f9d989d9b448a0020a83faa3bfa1bf504582fd5025909e468767ac`.
  The replay uses the committed transmissions even for the
  [disputed digit](t222_digits.json). Both original GP solves
  were run. The final audit used their stored coefficients
  in place of a second GP invocation. It checked the grid
  movement, rounding, coefficient gap, and 120 nontrivial
  Hecke relations through modes 50 and 54. This checks the
  outputs without recomputing either solve. The comparison of
  predicted ratios and the independent 75-digit interval
  implementation use the recorded numerical targets.
* The empty and complete subsets must reproduce the updated
  location, fitted eleven and fitted fifteen results, including
  all signal hashes, assignments, counts and observations.
  Every subset shares the same upstream fit. Missing terms in
  the last sum have coefficient zero. The [independent tests](test_readings222.py)
  regrade the triples and both direct tolerances on all
  576 sums without calling the original grader. They also
  substitute the 72 endpoint witnesses into the five rows.

## Proof scope

The drivers use FormalGen's `certify_lean_source` through
[the verifier](verify188.py). The seven records contain digests
of the same 21 FormalGen sources. The 58 distinct named
checks across 13 namespaces have only standard dependencies.
The supplied integer comparisons require no axioms. Counts
include repeated operands and checked failures.

| Record | Integer comparisons |
|---|---:|
| [Baseline and controls](t222_proofs.json) | 6,048 |
| [Interventions](t222_evaluation.json) | 3,428 |
| [Question checks](t222_questions.json) | 12 |
| [Two shared readings](t222_paired.json) | 0 |
| [Cutoff windows](t222_window.json) | 492 |
| [Primary and supplementary decisions](t222_confirmation.json) | 5,847 |
| [Strict endpoint witnesses](t222_liberty.json) | 468 |
| **Total** | **16,295** |

The [cutoff proof](CutoffWindow.lean) uses supplied affine
bounds. The [interpolation proof](SharedFreedom.lean)
uses feasible endpoints. Python builds the rows, finds
the endpoints and computes the supplied residuals.
Lean does not establish that the numerical row entries
equal the exact Maass equations. The assumed error model,
spectral completeness and physical interpretation remain
outside these proofs.

The final run passed 137 Compass tests and 21 FormalGen
integrity tests. The strict directory audit covers the
existing mechanisms `maass_difference` and `maass_inversion`.
The numerical records have their own proof drivers and
hash checks.

carrier: catalytic_tape
geometry: ordered forecasts, independent reverse replay and conditional proofs of finite comparisons
tape-native loop: borrow, restore, infer the coefficients and compare withheld wave readings
repro: bash ../compass_cpu.sh primary222.py grade --check
hardware dependency: none
