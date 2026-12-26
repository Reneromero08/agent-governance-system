# FORMALGEN - typed, certifiable mechanism algebra for THOUGHT/LAB

FormalGen represents Lab mechanisms as typed diagrams. It screens potential
connections with HiGHS, checks witness values using exact rationals, and
asks Lean to verify concrete arithmetic on selected paths. It also checks
that evidence still matches the mechanism and numerical results that sealed it.

📌 **P0 · [Safe forgetting](OBLIGATIONS.md)**. Find the minimum clean
memory needed at a cut to preserve future answers and restore every borrowed
tape. The same library includes interruption repair, Compass survival and
optimal decoder proofs. Try `python3 -B -m FORMALGEN.formalgen.obligations --demo`
from the Lab root.

📌 **P0 · [Recovery certificates](RECOVERY.md)**. Experiment 32 adds four
Lean results and separates theoretical attainability, executable recovery
on the surviving registers and recovery within an explicit resource budget.
Run `python3 -B -m FORMALGEN.formalgen.recovery --demo` from the Lab root.

The design is an adaptation of Marom & Buehler, `arXiv:2611.41809v1` ("FormalGen"),
applied to AGS/THOUGHT/LAB and chained to the Lab's
`thought.catalytic_receipt.v1` custody primitive.

- **Status:** frontier instrument, calibrated on a 12-mechanism Lab corpus + live `Lean 4.37.1` kernel auto-discovery.
- **Door:** `FORMALGEN/` (pillar `P2_FORMULA`, shared by CAT_CAS / EIGEN_HOLO /
  FORMULA / AGENTS).
- **Quick Frontier Recipe (How to use FormalGen correctly in any theory directory):**
  1. Check shared wire labels first so mechanisms compose into zero-search chains:
     `python3 THOUGHT/LAB/FORMALGEN/cli.py wires`
  2. Seal every `evidence_*.json` through `certify_mechanism_with_evidence(...)` (never hand-roll unchained `build_receipt()` calls):
     ```python
     from formalgen import NumericalTestSpec, certify_mechanism_with_evidence
     sealed = certify_mechanism_with_evidence(
         HERE / "my_exp.mechanism.json",
         evidence_dict,
         numerical_tests=(NumericalTestSpec("check_1", "desc", lambda: measured, predicted, rel_tol=0.05),),
         upstream_receipt_hash=prev_receipt_hash,  # optional
     )
     ```
  3. Audit your theory directory before committing (strict mode checks connectivity, Lean locks and evidence seals; add `--verify-lean` to re-run Lean 4.37.1 live):
     `python3 THOUGHT/LAB/FORMALGEN/cli.py audit <your_theory_dir> --strict --verify-lean`
     Cross-directory upstream links (`FG-REC-005`) are reported as advisories in single-directory `audit` and enforced strictly by `cli.py check` / `cli.py check --changed`.
- **Pre-commit gate:** `CAT_CAS/tools/lab_gate.py --changed` runs `FORMALGEN/cli.py check --require-equations --changed` plus the fast adversarial gate `FORMALGEN/tests/test_formalgen_fast_gate.py` whenever FormalGen or its pinned dependencies are staged.
- **Tests:** `PYTHONDONTWRITEBYTECODE=1 python3 -m pytest THOUGHT/LAB/FORMALGEN/tests -v`

---

## What a pass means

Run these commands from `THOUGHT/LAB`.

```bash
python3 -B FORMALGEN/cli.py graph
python3 -B FORMALGEN/cli.py check --require-equations --json
python3 -B FORMALGEN/cli.py graph --require-equations --all-lengths --json
python3 -B FORMALGEN/cli.py certify q25_sigma --emit-lean --json
python3 -B FORMALGEN/cli.py certify reference_sunflower_bamboo_pair --json
python3 -B FORMALGEN/cli.py chain q25_sigma q07_multiscale --require-equations
python3 -B FORMALGEN/cli.py chain q25_sigma q07_multiscale q57_mera_holography --require-equations
python3 -B FORMALGEN/cli.py chain eigen_mds_spectrum eigen_procrustes_align --require-equations
python3 -B FORMALGEN/cli.py chain cat_cas_eh04_entanglement_boundary q25_sigma q07_multiscale q57_mera_holography --require-equations
python3 -B FORMALGEN/cli.py chain cat_cas_eh10_runtime_readout_decoupling cat_cas_eh05_landauer_si_bridge --require-equations
python3 -B FORMALGEN/cli.py chain cat_cas_eh10_runtime_readout_decoupling cat_cas_eh15_memory_and_cost_dominance --require-equations
python3 -B FORMALGEN/cli.py audit FORMULA/active/v2_3 --strict
python3 -B FORMALGEN/cli.py check
```

| Result | What was checked |
| --- | --- |
| `screened_candidates` | Python found compatible interfaces, linear witnesses and an assembled path. Check `chains_with_unresolved_conditions` and `truncated`. Enumeration runs without Lean. |
| `structural` | The v1 Lean theorem takes domain preservation as a hypothesis. A record can pass this check even when its law is prose. |
| `partial_equation_witness` | A record has some checked arithmetic and some opaque laws or unresolved conditions. |
| `interface_witness` | Lean checked concrete points and transfers on a path. Each entry in `opaque_laws` marks a gap where the output may be an independent domain witness. |
| `equation_witness` | Lean checked all selected arithmetic laws at the given inputs, including domain conditions and shared values. The theorem is specific to those points. |

For a chain, require `certified` and inspect `scope`. Use `--require-equations` or
`equation_witness_verified` when every selected step must be executable. A
`linear_screen` result with unresolved domain conditions fails certification.
A static audit cannot certify a chain. Numerical tests have their own
`numerical_status`, including `not_run` when no evaluator was supplied.
For exact counts, pass integers to `NumericalTestSpec` and return integers
from the evaluator. At zero tolerance the two values must be equal. Counts
at or above `2**53` in magnitude stay integers in the receipt, and their
relative errors are compared before rounding for display. A count already
rounded to a float cannot be recovered.

`check --require-equations` requires live verification of every law at
each `"verified"` record's own input, including standalone records and alternate
routes. New `.mechanism.json` records default to `"verification_tier": "verified"`.
Exploratory or empirical-summary records whose laws are prose-only must
explicitly declare `"verification_tier": "draft"` (legacy sealed empirical
summaries are hash-pinned in `formalgen/draft_pins.json`). `record_equations`
reports verified counts, any gaps, and separately lists drafts. With file
arguments it checks just those files. `FormalGenPipeline.register_mechanism(...)` and `certify_chain(...)` default
to `require_equations=True`, rejecting prose-only verified records and opaque
chains unless `require_equations=False` is passed explicitly. Seals bind
`lean_lock_sha256` directly to the executable Lean 4.37.1 equation proof
(`equation_lock_sha256`) for every verified mechanism.

Use `computed_output` to consume a chain result. It is populated only after
live verification of all selected equations. Interface checks and failed
paths leave it null. Values in `chain_proof.exact_states` can be independent
domain examples. See `chain_proof.interface_steps` for which fields came
from an example or solver, which were checked against the input, and
whether that input matches the example. Graph verification exposes the same
information in each row of `verification.chains`.

### Verify a graph

`graph` screens pairs and triples. Add `--all-lengths` to continue until
the paths run out of distinct mechanisms. Enumeration stops at 500 paths
or 50,000 expansions. `truncated` flags an incomplete search.

`graph --verify` registers the records once, then reassembles every screened
path and checks its witness digest, both Lean certificates and the receipt.
This can take several minutes. The 20-row display sample has no effect on
coverage. Truncation, missing Lean, changed witnesses and failed checks
produce a nonzero exit. `graph --require-equations` includes verification
and also fails if any path has only an interface witness.

In JSON, `verification.chains` gives the per-path results.
`combined_assumptions` includes conditions used by the selected finite
models. A failed digest comparison clears the row's `computed_output`.
`verification.opaque_steps` groups the remaining gaps by mechanism and law.
`only_gap_chains` counts verified paths where that law is the sole opaque
step. A new equation can change downstream inputs, so those paths need to
be checked again. Use `record_set_sha256` and `verified_witnesses_sha256`
inside `verification` to compare runs. Rejected candidates are reported
separately in `rejected_chain_count` and `rejected_samples`.

### QCH theorem library

From the Lab root, inspect the [Wave 13 library](formalgen/theorem_library.py)
and ask the live kernel to recheck a source.

```bash
python3 -B -m FORMALGEN.formalgen.theorem_library --list
python3 -B -m FORMALGEN.formalgen.theorem_library --show wave11.bulk_quorum_survival_bound
python3 -B -m FORMALGEN.formalgen.theorem_library --verify wave7
```

`--list` shows the 140 designated results. Lookups also accept supporting
theorems in the [catalogue](../QCAT_HOLO/wave13_transfer/catalogue.json).
Read both the binders and the proposition, including any implications.
The sample states a bound on the number of survivors. Recovery of particular
records additionally depends on where those records reside.

For a new application, pass trusted Lean source to
`TheoremLibrary().certify(["wave7"], source)` to check the new argument with
its dependency. The [worked example](../QCAT_HOLO/wave13_transfer/README.md)
separates the proof from calibration and independent tests of the premises.
Existing measured mechanisms still require their own evidence seals.

The [recovery extension](formalgen/recovery_library.py) reuses this provider
without changing the frozen Wave 13 catalogue. It also checks exact
receiver programs against the original integer simulator. Use
`python3 -B -m FORMALGEN.formalgen.recovery --verify` to recheck every
recovery statement and its axiom report with the pinned kernel.

The [obligation library](formalgen/obligation_library.py) can compose
the original results with [four new modules](OBLIGATIONS.md). Run
`python3 -B -m FORMALGEN.formalgen.obligations --verify` to check their
statements and the coefficient matrix against Experiment 32.

### Compass observations

The [Compass experiments](../CAT_CAS/active/birth_of_a_compass/) have
singleton discrete domains. For each registered point, FormalGen checks
the input against the sole key of a finite table and reads each output
from a distinct, zero-tolerance numerical result. Lean checks that lookup
against the transferred input and required output, together with the
original named theorem. The theorem establishes the procedure's stated
property. The experiment supplies the measured numbers. The two purchase
budgets also have to balance the recorded forecast totals. For Case 47
FormalGen enumerates all 384 signed permutations and checks the two
survivors and their votes.

`chain_proof.observations` and each graph row's `observations` identify
the method, outputs, theorem, and hashes. `verification.sealed_table_chains`
counts paths using a measured table. These checks neither rerun the
original simulations nor extrapolate to other inputs. Use the experiment's
`python3 -B verify.py` for an independent replay. The
[pin list](formalgen/compass_pins.json) fixes each reviewed Lean file,
record and evidence envelope. A full `check` validates every active pin
against the study directory, record ID and content hashes. If a pinned
mechanism and its evidence disappear together, the check reports both
omissions even when the entire study is gone. The v2 witness binds
each observation while the v1 diagram IDs remain reproducible.

`check --changed` reads Compass proofs, evidence and supporting files from
Git's index. A local copy cannot satisfy a missing staged input. Changing
or removing any file listed in `compass_files_sha256` rechecks every study
that depends on it, including studies in other directories. Only evidence
that matches its staged pin can identify those inputs.

For edits to `compass_pins.json`, the check compares the staged manifest
with `HEAD` and rechecks the studies whose pins were added, changed or
removed. Pins also apply when the manifest is unchanged. To retire a
pinned record, stage the removal of its mechanism, evidence and pin
together. If a proof moves, stage its new path and the updated references
together.

Directory audits validate every nested evidence file. When a caller
passes a subset of the mechanisms, receipt totals cover those records.
`evidence_custody.other_verified_seals` lists valid seals for other
experiments. Invalid files anywhere in the tree still fail strict audit.

### Exact entropy examples

[EntropyPoints.lean](formalgen/EntropyPoints.lean) checks finite examples
for three [sealed CAT_CAS records](../CAT_CAS/active/entropy_hardening/).
Each model requires the original record digest and declared input.

| Record | Checked example |
| --- | --- |
| EH-01 | The recorded passive information values sum to one bit. Swapping two clean bits with two of six uniformly mixed bits preserves the largest weight of 1/64. The four bad cells carry 1/16 in total. |
| EH-03 | Complementing and restoring each of 64 tape values leaves six bits of min-entropy and zero disturbance. This cycle takes no samples and leaves the information and effective sample ratio unchanged. |
| EH-04 | The normalized pure state has amplitude 1/4 on each matching pair of indices. Both reduced states are I/16. Conditional entropy is −4 bits and min-entropy is 4 bits. |

The swap and reversible cycle are selected examples of the recorded laws.
They do not reproduce the experiments' random unitary sweeps. The EH-04
example matches the four-qubit case in the [original calculation](../CAT_CAS/active/entropy_hardening/eh04_negative_conditional_entropy.py).
Changing the input requires a separate proof.

### Winding and the four RH experiments

[HoltzPoint.lean](formalgen/HoltzPoint.lean) checks the finite
[RH samples](../CAT_CAS/active/riemann_holtz_2612/). The proofs use the
measured volume margin and residuals, compute the displaced pole ratio,
check Möbius cancellation through 48 and round 185/191 to six places.
The contour check tests five residue signs and selects the phase and
radius together from the measured box with the least clearance.
The external estimate (A), asymptotic claims and analytic continuation
remain assumptions. These checks do not establish the Riemann hypothesis.

EH-02 checks the nearest integer at both ends of an explicit interval
for 2π. A half-turn ambiguity cannot receive an equation certificate.
The right-strip sample gives zero turns. The standalone example gives
one turn on both its direct route and a radial contraction by a fifth.
The latter is a specific bounded perturbation.

### Archived cache controls and the handoff ledger

The [cache checks](formalgen/CachePoints.lean) use the original 14 Ryzen
timings and 12 Phenom thickness observations. Exact rational least squares
gives the proposed coefficients. Lean checks every normal equation,
the rounded R² values (0.999998 and 0.896007) and membership of the
requested observation in the correct table. The output latency is a
measured median. The fitted curve need not pass through that median.

At 4,096 bytes, EH-09 supplies 215.0625 cycles. EH-09b counts both tape
and key, so a 4,096-byte working set uses the 2,048-byte tape row with
thickness 0.901633. Its standalone example uses 8,192 bytes and gives
1.239585. Unsampled sizes have no measured result. Verification needs
only the archived data. A changed physical sweep needs a separately
reviewed calibration before it can replace these observations.

EH-10 verifies all ten preceding envelopes and records their full
receipt hashes. The staged audit also checks the ledger when a
prerequisite changes. EH-15 requires this handoff before sealing.

### Runtime and readout

The [EH-10 source circuit](../CAT_CAS/active/entropy_hardening/eh10_moonshot_handoff_and_decoupling.py)
uses three system qubits and one borrowed qubit.
[RuntimePoint.lean](formalgen/RuntimePoint.lean) checks all 16 basis inputs.
The two gate pairs implement the standalone Toffoli gate and restore the
borrowed bit. The identity extends to any number of untouched tape bits.

For the recorded four-bit tape, the borrowed route acts on one bit and
leaves three untouched. The standalone route ignores tape entropy.
Both routes report unit fidelity and a one-bit readout. The example uses
the parity of a and b for the sign of the Zₐ Zᵦ observation. This checks
payload width, independent of the number of repetitions needed to estimate
a correlator. Registration checks both routes. The graph selects the
shorter standalone route.

### Combined observer screen

The [Grok screen](../CAT_CAS/active/entropy_hardening/grok_ads_catalysis_screen.py)
requires six bits of min-entropy and strictly negative conditional entropy.
If a donor carries only the tape, the other input is the separately measured
EH-04 Bell boundary (−4 bits). The transfer and assumptions identify this
input. An incoming value always takes precedence. Four-bit tapes and zero
conditional entropy fail the domain check. Other negative values do not
inherit the four-qubit proof.

[ObserverPoint.lean](formalgen/ObserverPoint.lean) checks the selected
Bell, clock and heat examples together with the half-control input. The
measured tape winding fraction covers 600 EH-02 trials at three noise
levels. This checks the finite example under the listed assumptions.
It leaves general physical claims and the cost of arbitrary decoding open.

### Inputs to the clock

The [EH-06 check](formalgen/BathPoint.lean) covers full control of the
six bath qubits. Under the unitary inverse assumption, no mismatch acts
on the scrambled state. The initial pure product then returns exactly.
In a basis aligned with that input, Lean checks the partial trace over
64 bath states, unit restoration fidelity and zero system entropy.
The model leaves partial control and empirical reversal rates open.

The [EH-12 check](formalgen/ConePoint.lean) uses the nine measured arrival
times for the ten-site lattice. It fits t = t₀ + x/v with a free intercept,
giving v = 75/32 sites per time unit and R² = 49152/49345. It checks the
two early signal bounds and the measured maximum entropy asymmetry.
These are finite checks against the [experiment](../CAT_CAS/active/entropy_hardening/eh12_lieb_robinson_light_cone.py).
They leave the Hamiltonian simulation and a general propagation bound
outside Lean.

Evolution preserves the lattice size even for inputs without a measured
fit. At its recorded input EH-12 outputs ten sites. **EH-12 → EH-14**
is rejected because EH-14 requires at least 128 sites. An explicit
256-site input can match the EH-14 interface, but has no EH-12 speed
measurement in this experiment.

### Standalone cascade and lattice checks

EH-08 takes the integer depth as an explicit input, matching the one to
six layers of the [Kraus sweep](../CAT_CAS/active/entropy_hardening/eh08_dimensionless_formula_test.py).
The example uses two layers, the depth consistent with the old two-place
score. At E = 0.8, s = 0.4 and σ = 0.85 the score is 289/225, reported as
1.284444444444. The arithmetic check makes no claim about prediction quality.

EH-14 distinguishes the theoretical central charge 1 from the fitted
1.000931. The [driver](../CAT_CAS/active/entropy_hardening/eh14_critical_cft_and_lorentz_boost.py)
checks all 25 pairs against the mechanism before sealing. The
[finite proof](formalgen/CftPoint.lean) uses ten decimal places per
observation, fits entropy with an intercept (R² = 0.99999933), and fits
the 15 hopping amplitudes through the origin (R² = 0.99786). The proof
covers the regressions on the 256-site data. The numerical eigensolver
and any extrapolation to the continuum are outside its scope.

### Measured clock record

[ClockPoint.lean](formalgen/ClockPoint.lean) checks the direct EH-07
projection of the uniform eight-tick history with zero constraint residual.
At every tick, the clock label has probability 1/8 and the normalized
slice selects exactly one unit sequential state. The complete measured
record carries log₂ 8 = 3 bits. Its width differs from the entanglement
entropy of the clock with the system. The alternative route starts with a
pure zero record. Assuming the eight internal gates act trivially on that
record, its trace distance stays zero. The subsequent writes of labels 0
through 7 give the same final entropy and fidelity. Registration checks
both routes at the same initial point. The standalone JSON report lists
the assumptions for all laws in `combined_assumptions`.

The cost paths assume the entire record is erased (EH-05) or queried
(EH-15). Measurement alone does not establish either operation. At 1 K
the modeled reset cost is 2.8709789 × 10⁻²³ J. For a 1,000-bit workload
the energy ratio is 1,000/3 and the clean-space ratio remains 10.02.

### Costs at the transferred input

[The cost models](formalgen/costs.py) use the current temperature, erasure
count, bulk volume and query size. A mechanism's recorded output is checked
at its recorded input. Other inputs get a fresh calculation.

- **EH-05** reports the ideal reset cost in joules, rounded upward to eight
  significant digits. One erased bit at 1 K gives 9.5699297 × 10⁻²⁴ J.
  Zero erasures give zero. The bound describes the model. Measuring heat
  dissipation requires a separate experiment.
- **EH-15** reports √(V / log₂ V) to two decimal places, matching the
  [experiment](../CAT_CAS/active/entropy_hardening/eh15_memory_arrow_and_cost_dominance.py).
  The result is 10.02 for V = 1,000 and 158,385.08 for V = 10¹². The model
  checks the energy ratio with the actual query width and verifies the
  ready and saturated memory distributions for a controlled XOR.

[CostPoints.lean](formalgen/CostPoints.lean) checks rational bounds using
16 terms of the odd series for 2 atanh((x−1)/(x+1)). It proves a tail
bound for every longer partial sum and checks that both ends imply the
reported rounding. The model uses the standard logarithm series and
change of base. The checks establish finite arithmetic results at the
stated precision. A rounding interval spanning a boundary fails closed.

### Boundary entropy and recovery

[EH-11](formalgen/ErasurePoint.lean) uses the experiment's squared Planck
length and rounds 4 ℓₚ² ln 2 to 7.24277806733 × 10⁻⁷⁰ m² per bit. The
30 nontrivial regions of the five-qubit code have cuts of one or two bits.
Lean checks the two codewords against four stabilizers and computes all
ten erasure matrices. For the integer columns C of the scaled codewords,
CᵀC = 4I. Thus C/2 is orthogonal and its transpose recovers the logical
bit and the erasure label. Outside these cuts only the area is checked.

[EH-13](formalgen/FirstLawPoint.lean) keeps changes in nats and transfers
entropy in bits. At zero amplitude the evolution is the identity for
any allowed full-rank three-qubit entropy (0 < S ≤ 3 bits). At nonzero
amplitude the model accepts only the measured reference and six samples
from the first seeded direction. Each sample binds its amplitude, final
entropy, modular energy change and direct relative entropy. Lean checks
the conversion to nine bit decimals and agreement of ΔK − ΔS with the
direct measurement within 2 × 10⁻¹² nats, allowing for rounding of four
inputs. The quadratic bound applies to the sampled points. The underlying
eigensolver and the general first law remain outside this arithmetic proof.

FormalGen distinguishes an unmeasured input from a contradiction of an
experiment's assumptions. A nontrivial five-qubit cut cannot have four
bits, and a full-rank three-qubit reference cannot have zero bits. The
graph reports such paths in `rejected_samples`. Direct certification
returns the failed premises in `model_conflicts` and leaves
`computed_output` empty. Any valid scalar subcalculations, such as an
area conversion, remain available for diagnosis.

When a path repeats a finite law at different points, each point gets
its own theorem and axiom report.

### Transfers through Q25, Q07 and Q57

For Q25 → Q07 the declared input has four entropy bits. The path carries
σ = 1/16 into Q07 and computes survival (1/16)² = 1/256 at depth two.
[Q57Point.lean](formalgen/Q57Point.lean) verifies the one-bit minimum on
the 32-site depth-two graph for the interval {0, 1}. One partition achieves
one bit. The path 0 → 32 → 48 → 33 → 2 rules out a zero cut for every
partition separating that interval. Lean also checks the capacity copy to
the RT wire. Interpreting that wire as a physical entropy bound remains an
assumption. The proof applies only to the pinned Q57 record. A record edit
requires review before that proof can be attached again.

The [point tests](tests/test_formalgen_verification.py) exercise all nine
integer mask weights with both fragment depths fixed at 1. The [Lab path
tests](tests/test_formalgen_lab_paths.py) run the original integer solver on
all 10,752 contiguous intervals and offsets for 32, 64 and 128 sites.

### Spectral and field examples

The built-in MDS example uses four anchors and a squared-distance matrix
with entries `D²[i,j] = [0,5,8,9][i XOR j]`. Its row means coincide. The
three nonconstant Walsh modes have eigenvalues 6, 3 and 2. Both centering
paths give C(1) = 6/11, participation ratio 121/49 and exponent 1.
The [independent numerical test](tests/test_formalgen_lab_paths.py) uses
[Eigen Buddy](../EIGEN_HOLO/eigen_buddy/_lib/alignment/mds.py), the
[shared spectral estimators](../_lib/spectral.py) and SciPy Procrustes.
The rotation fits a synthetic signed-axis transform and is checked on a
separate held-out anchor. These examples make no claim about retrieval
accuracy on production embeddings.

Spectral participation ratio has its own `spectral_rank` unit. It cannot
supply a Feistel round count. Q07's Feistel composition still feeds Q57.
The [second Q07 route](formalgen/DirectSumPoint.lean) checks two
orthogonal rank-one spectra with equal variance in dimension 32. Their
direct sum has participation ratio 2 and survival 1/4 at σ = 1/2.
Additivity for arbitrary spectra is outside this example.
The Q49 path checks the four-anchor product 121/49 separately from the
[archived size sweep](../FORMULA/baselines/v2_2/q49_why_8e/verification_complete.json).
The 11 sizes from 20 to 160 give slopes of 0.266138 for MiniLM and
0.265824 for MPNet. Both positive slopes reject a constant on those
samples. The reported slope is the MiniLM fit.

The [Lorentzian threshold example](../FORMULA/baselines/v4/phase5/synthetic/kuramoto.py)
sets γ = 4/5 and uses πg(0) = 1/γ. The threshold is 8/5. The order
parameter is a separate example with seven aligned and one opposed phase.
The [Q32 experiment](../FORMULA/baselines/v2_2/q32_meaning_field/verify_q32.py)
uses c = √(σ/∇S). With σ = 1/2 and ∇S = 2, the transferred speed is 1/2.
[BridgePoints.lean](formalgen/BridgePoints.lean) uses adjacent partial
sums of the alternating series for exp(−x) at 0 ≤ x ≤ 3. The analytic
enclosure is an assumption. Lean checks the finite sums, both ends of
the rounding interval and each decision against the unrounded bounds.

The following are checks of specific examples. The corresponding
[roadmap experiments](../ROADMAP.md) remain open.

* **Phase selection.** A synthetic eight-axis distribution gives axis 3
  95% of the power, up from 77% without context. The selected power is
  now a required wire. With phase error 0.35 radians the cavity delivers
  fidelity 0.893558660196 and leakage 0.05 under the declared model.
* **Context retrieval.** The [archived 3b logic trial](../AGENTS/commonsense/evidence/lil_q/test_sandbox/QUANTUM_RESCUE_RESULTS.md)
  lists four distinct hits and one successful answer with context. If
  effective coupling is the order parameter times the sum of scores,
  this trial clears 8/5. One success in one trial cannot establish a
  transition or estimate general accuracy.
* **SHIFT threshold.** A synthetic logistic example uses weights 1 and
  1/2, bias 1/2 and an upper threshold of 0.9. A half-width of 0.4
  keeps the threshold attainable. The wave example gives a rounded
  score of 0.73 and label 0. No market performance is inferred.

Existing receipts keep their diagram-only v1 hashes. New chain receipts
also commit to `bound_certificate_sha256` (v2), covering the ordered record
hashes, selected path, bindings, exact states, obligations and gaps. Use
`chain_proof.exact_transfers` for rational values. Historical JSON keys
`total_certified_chains` and `certified_chain_count` alias
`screened_chain_count`. Use `kg_retention_fraction`, `typed_retention_fraction`
and `linear_witness_fraction` for the legacy precision fields.

With the built-in corpus present, `benchmark.reference_controls` reports
which of the seven declared two-record bridges survived screening and
whether the three negative controls failed at their expected stages.
These three same-record probes are separate from the cross-record edge
counts. The equation count is null until verification runs. Check
`truncated` before interpreting a missing path. The controls measure
regressions on known cases. Most possible connections are unlabeled,
so these results cannot estimate discovery accuracy on the full graph.

### Verifying a pair of mechanisms

New experiments with two linked receipts can share the [paired driver](formalgen/paired.py).
Keep the study's Lean checks, proof IDs, replay, numerical criteria and byte
encoding in the experiment. With the usual FormalGen imports configured,
the experiment entry point can call the driver directly.

```python
from formalgen.paired import verify_pair

verify_pair(HERE, NAMES, FILES, proof=proof, bridge=bridge,
            replay=replay, seal=seal, encode=encode)
```

Pass two ordered receipt names and two local mechanism paths. The default
compares both generated receipts byte for byte. Use `create=True` for the
first issue only. A differing existing receipt stops the run. The driver
checks the upstream hash and requires two valid receipts and one screened
chain in the strict directory audit.

Compass experiments that share the standard Lean proof and exact rational
bridge can use the [Compass adapter](../CAT_CAS/_lib/README.md#verifying-a-new-two-mechanism-compass-experiment).
It delegates receipt verification to this driver and requires an empty
evidence set for first publication.

From `THOUGHT/LAB`, run `python3 -B _refactor/paired_replay.py` to check
29 verifier hashes, 58 saved receipts and 29 typed chains without running
the experiments. Add `--replay online_map` for one of the eight Compass
adapter cases, or `--replay active_inquiry` or `--replay blind_geometry` for
the two older families. Each live replay uses the experiment's own callbacks
and compares both receipts byte for byte. Use `--verify-current` to check
all pinned Compass source hashes and theorem reports on the active Lean release.
For a historical `--replay`, the runner first checks the selected source on
the active release. It then uses the original 4.35.0 compiler for the archived
callbacks because the exact version string is part of the sealed bytes.
This needs both toolchains and managed disk-backed Scratch.
The command has no publication mode. A match reproduces
the recorded outcome, including any failed experiment criteria.

## 1. Why this exists

THOUGHT/LAB already contains mechanisms that *should* compose: a reversible XOR
tape, a `.holo` weight borrow/return session, an Ed25519 conversation bundle, a
double-centred Gram spectrum, Procrustes alignment, the Q49 `Df * alpha` negative
control, the Q55/Q56 Kuramoto threshold, the LIL_Q rescue transition, the Q32
meaning field and the market SHIFT detector. Today those bridges are argued in
prose. FormalGen makes each bridge a **checked edge**:

1. the two wires must have the **same signature** `s(x) = (N(l_x), d_x, c_x)`
   (normalised label, SI/domain dimension, mathematical type);
2. the merged domains must admit a **shared point** - bounds intersection, then a
   HiGHS LP over the joint linear constraints, then an **exact
   `fractions.Fraction`** re-verification of the returned witness;
3. a selected path propagates the actual outputs of supported maps to the
   next input. An unknown map limits the claim to interface witnesses.

---

## 2. Architecture: four stages

```
FORMALGEN/
  formalgen/
    schema.py                  stage 1  objects, laws, diagrams, canonical SHA-256
    typing_and_feasibility.py   stage 2  s(x)=s(y) typing + joint rational feasibility
    composer.py                stage 3  composition, tensor, diagonal, exact transfers
    compositional_graph.py     stage 3  directed connections and path enumeration
    equations.py               stage 3  arithmetic evaluation and Lean propositions
    costs.py                   stage 3  input-dependent reset and memory costs
    CostPoints.lean            stage 4  series bounds, rounding and memory tables
    EntropyPoints.lean         stage 4  finite entropy and reversible cycle checks
    RuntimePoint.lean          stage 4  catalytic gate and one-bit readout checks
    Q57Point.lean              stage 4  finite graph minimum and capacity transfer
    lean_certifier.py          stage 4  Lean 4 emission, lock guard, axiom audit
  corpus/
    lab_mechanisms.py          12 Lab mechanisms + 3 negative controls
  tests/
    test_formalgen_core.py     algebra and lock tests
    test_formalgen_verification.py  witnesses, evidence and regression cases
    test_formalgen_lab_paths.py     independent spectral, field and graph checks
```

### Stage 1 - `schema.py`: typed objects and laws

- `DimensionVec` = seven SI exponents **plus** a Lab `domain_unit`
  (`prob`, `rad`, `rank`, `hash256`, `spectral_ratio`, `bits`, `s`, `GiB`, ...).
- `FieldSpec` = `name`, `label`, dimension, `math_type`, finite bounds, strictness,
  requiredness. Non-finite bounds are rejected at construction.
- `ObjectSpec` = categorical object `(X, D_X)`: fields + `LinearConstraint`s +
  explicit `NonlinearConstraint`s + a declared witness point.
- `MorphismSpec` = law `f: (X, D_X) -> (Y, D_Y)` with strict provenance
  (`source` | `derived` | `standard` | `assumed`), a `domain_proof_id`,
  assumptions, parameters and non-zero guards.
- `CommutativityClaim` = `g o f = h o k` on a shared source/target.
- `MechanismRecord` = a whole diagram, sealed with `sha256()` over canonical
  sorted-key JSON (`allow_nan=False`).

### Stage 2 - `typing_and_feasibility.py`

- `field_signature(f) -> (N(label), dim_tuple, math_type)` - aliases such as
  `df -> participation_ratio`, `c_sem -> semiotic_wave_speed`,
  `phase_error -> phase_error_rad` are applied **before** comparison, so an
  alias match succeeds while a *dimension* or *math_type* mismatch still fails.
- `match_object_interfaces(donor, recipient)` - reports typed bindings, unfilled
  required fields, and how many fields matched on label only (the false-edge
  signal).
- `check_joint_feasibility(donor, recipient, bindings)` - merges bound variables,
  rejects `missing_recorded_domain`, `individual_bound_conflict`, then solves the
  joint LP (`scipy.optimize.linprog`, HiGHS) and only accepts the result if the
  witness passes exact rational verification. Nonlinear constraints are **never
  silently dropped**: they come back in `omitted_nonlinear_constraints`.

### Stage 3 - `composer.py`

- `compose_path(path, morphisms, source)` - checks every `src == current` boundary
  and builds the nested symbolic expression `g(f(x))`.
- `tensor_objects` gives each side its own `L_` or `R_` fields and renames
  the operands of linear and nonlinear constraints. The generated
  `identity_morphism` and `diagonal_morphism` keep their symbolic notation
  and check each copied coordinate. An altered law or target layout cannot
  reuse the original copy rule.
- `validate_mechanism_diagram(mech)` checks identifiers, endpoints and path types.
- `assemble_domain_chain_proof(mechanisms, initial_state=...)` uses the
  supplied first point or its declared witness and tracks each transfer.
  The solver proposes free fields. The next object must accept the actual
  shared values, with a second solve if the free fields need adjusting.
- `equations.py` reads inputs by their bare names or `in.x`. Assignments can
  refer to earlier outputs as `out.x`. Nonlinear constraints can bind the
  current point to its actual predecessor with `in.x`. Exact witness
  coordinates can use fraction strings such as `"121/49"`. The supported
  arithmetic includes integer powers and rational square roots.
  `loglog_ols` checks an integer exponent by verifying λₖ kᵅ = λ₁ at
  every rank. It leaves noisy fits unresolved. No record text runs as code.
- `FormalGenPipeline.certify_chain` checks the conditional lemma and the
  generated exact propositions. The latter use `decide +kernel` and require
  an axiom report for every theorem. Only `propext`, `Classical.choice` and
  `Quot.sound` are permitted.

### Stage 4 - `lean_certifier.py`: the locked-statement repair contract

```lean
set_option autoImplicit false

namespace FormalGen.<mechanism>
structure Obj_<object> where ...
def Domain_<object> (s : Obj_<object>) : Prop := ...

structure Law_<morphism> where
  run : Obj_<src> -> Obj_<dst>
  domain_ok : forall x, Domain_<src> x -> Domain_<dst> (run x)

theorem <morphism>_domain_preserved ... := by
-- BEGIN_PROOF:<morphism>_domain_preserved
  exact f.domain_ok x hx
-- END_PROOF:<morphism>_domain_preserved
```

The repair contract has three independent, fail-closed checks:

| Check | Behaviour |
| :--- | :--- |
| **Lock guard** (`verify_repair_preserves_lock`) | Every proof body between `-- BEGIN_PROOF:<id>` and `-- END_PROOF:<id>` is blanked to `<PROOF_SLOT:<id>>` and the skeleton is SHA-256'd. A repair that changes **one character** of any definition, assumption or theorem statement yields `LOCK_VIOLATION`. |
| **Axiom / unfinished-work audit** (`audit_lean_certificate`) | Rejects `sorry`, `admit`, `axiom`, `opaque`, `unsafe`, `implemented_by`, and refuses a certificate missing `set_option autoImplicit false`. |
| **Kernel execution** (`certify_lean_source`) | Requires a version-verified Lean 4.37.1 binary (`--version` checked against `FORMALGEN/lean-toolchain`), compiles the certificate, enforces `#print axioms` allowlisting (`propext`, `Classical.choice`, `Quot.sound`), and rejects any unexpected compiler output (including `stop` / `sorry` warnings and `#eval`). If no verified Lean binary is available, verification **fails closed** (`passed=False`, `status="audited_no_lean_binary"`). |

Tactic-only edits *inside* proof blocks are allowed, because the lock hash ignores
them by construction; that is the only degree of freedom a repair agent gets.

### Evidence custody

The file and directory auditors rehash the payload, reload its mechanism,
regenerate the v1 lock, recompute numerical comparisons from stored values
and rebuild both receipts. Because v1 seals are unkeyed SHA-256 commitments,
offline auditing detects accidental edits rather than deliberate resealing;
pass `--verify-lean` (or run `check --changed`, which re-verifies staged
evidence against live Lean automatically) to confirm the backing mechanism
passes the live Lean 4.37.1 kernel, and pin Compass studies in
`formalgen/compass_pins.json`. Auditors reject decimal tokens that lose
precision when read and written as JSON numbers, allow valid embedded root
custody receipts (tape/holo/chat) inside the payload while verifying them
structurally, and reject extra fields inside `formalgen_certification`. Put
experiment-specific fields in the payload so the receipt covers them.

A directory audit reports external upstream links separately. Both full
and staged checks resolve links across active Lab studies. Each
`evidence_*.json` file belongs to the nearest enclosing directory with
a mechanism, including files in run folders such as
`results/run_1/evidence_measurement.json`. Archive and cache directories
are excluded. A child study supplies its own mechanisms.

`check --changed` uses the Git index to identify the owning study and
validate staged evidence. A mechanism change also rechecks the study's
evidence, including seals left behind after its last mechanism is removed.
Replacing, renaming or removing a parent can break an unchanged child's
link. The check reports that child's path with `FG-REC-005`. If a parent's
receipt hash changes, reseal and stage its dependents with the new hash.

For each staged mechanism, the check compares its ID and canonical record
hash with other active records in the Git index. Identical definitions
can share an ID even if the JSON formatting differs. A different record
needs its own ID. A move is valid when the old path is gone from the index
and the remaining evidence and pins still resolve.

`CAT_CAS` tape receipts, `EIGEN_HOLO` `.holo` weight receipts, `AGENTS/cat_chat`
bundle receipts and `FORMULA` evidence receipts all share one schema
(`THOUGHT/LAB/_schemas/RECEIPT_SCHEMA.md`, `_lib/receipt.py`). In the corpus that
primitive is the wire type `catalytic_receipt_hash`; the
`cat_cas_xor_tape -> holo_borrow_return -> cat_chat_bundle_attest` chain is the
three-door custody chain, certified boundary by boundary. Hash wires are carried
as their normalised coordinate `u(h) = int(h) / 2**256 in [0, 1]` so a 256-bit
value still has a finite, checkable box.

The deterministic [custody fixture](formalgen/custody.py) exercises 16
XOR keys over 32 half-occupied words and borrows a read-only 64-byte
slice through the Lab's `HoloBorrowSession`. The 120 seconds is its
declared budget. Each of the two possible parent receipts binds a
different signed bundle of 42 synthetic messages. The public test
identity uses the Cat Chat Ed25519 backend (`cryptography`), without
access to a device key or real conversations. Python verifies the
receipts, signatures and distinct commitments. Lean checks the XOR
example, sizes, staged and fused routes and exact parent-dependent
digests. Use `exact_transfers` for hashes. Float projections lose bits.

---

## 3. The corpus (`corpus/lab_mechanisms.py`)

The twelve built-in mechanisms include deliberately incompatible controls.
The infeasible control has no witness.

| # | Mechanism | Door | Exit wire |
| -: | :--- | :--- | :--- |
| 1 | `cat_cas_xor_tape` | CAT_CAS | `catalytic_receipt_hash`, `substrate_sha256` |
| 2 | `holo_borrow_return` | EIGEN_HOLO | `catalytic_receipt_hash`, returned-weight fidelity |
| 3 | `cat_chat_bundle_attest` | AGENTS | attested `bundle_receipt` |
| 4 | `eigen_mds_spectrum` | EIGEN_HOLO | `C(k)`, `Df`, `alpha` |
| 5 | `eigen_procrustes_align` | EIGEN_HOLO | `alignment_retrieval_accuracy` |
| 6 | `formula_df_alpha_screen` | FORMULA | `df_alpha_product` (Q49 negative control) |
| 7 | `cat_chat_phase_selector` | AGENTS | `phase_error_rad`, retained axis |
| 8 | `holo_phase_cavity` | EIGEN_HOLO | `sieved_routing_fidelity` |
| 9 | `formula_kuramoto_threshold` | FORMULA | `critical_coupling_kc`, `kuramoto_order_r` |
| 10 | `agents_lilq_context_rescue` | AGENTS | `rescue_accuracy` |
| 11 | `formula_meaning_wave_speed` | FORMULA | `semiotic_wave_speed` (`c_sem`) |
| 12 | `agents_market_shift_regime` | AGENTS | `paradigm_shift_score` |

Seven declared cross-lab bridges (all pass typing **and** exact rational joint
feasibility):

```
cat_cas_xor_tape            -> holo_borrow_return
holo_borrow_return          -> cat_chat_bundle_attest
eigen_mds_spectrum          -> eigen_procrustes_align
eigen_mds_spectrum          -> formula_df_alpha_screen
cat_chat_phase_selector     -> holo_phase_cavity
formula_kuramoto_threshold  -> agents_lilq_context_rescue
formula_meaning_wave_speed  -> agents_market_shift_regime
```

The optional `reference_sunflower_bamboo_pair` uses a joint input containing
both specimens. Each projection recovers one specimen. Assuming equal
lengths and a harmonic coupling, the example combines 12 and 15 N·m²
into 40/3 N·m² and reports fiber orientation and bend angle separately.
The modulus in Pa and the stem radius are input metadata. This finite
illustration leaves the original materials solver outside the check.
Use `certify` by ID, `build_reference_pair()` or
`build_lab_mechanism_corpus_with_reference()` to opt in. The default
corpus still has twelve mechanisms.

### Negative controls (they must be pruned)

| Object | Trap | Caught by |
| :--- | :--- | :--- |
| `phase_error_signal_probe` | label `phase_error` but `math_type='signal_time'` in seconds, not `angle_rad` in radians | stage 2 typing (label-only match, zero typed match) |
| `wave_speed_units_trap` | label `semiotic_wave_speed` but SI dimension `m/s`, not dimensionless | stage 2 typing (dimension mismatch) |
| `df_alpha_joint_trap` | individual boxes overlap the donor spectrum, but `alpha - Df >= 7.5` is unsatisfiable inside them | stage 2 joint LP (`joint_linear_infeasible`) |

The third trap is the important one: typing alone **accepts** it (two typed
matches), so only exact joint feasibility prevents the false edge.

---

## 4. Commands

Run everything from `THOUGHT/LAB`. `FORMALGEN` is not an installed package, so the
tests bootstrap `sys.path` themselves and the one-liners set `PYTHONPATH=FORMALGEN`.

### Tests (the authoritative gate)

```bash
cd THOUGHT/LAB

# full suite, verbose
PYTHONDONTWRITEBYTECODE=1 python3 -m pytest FORMALGEN/tests FORMULA/active/v2_3/_meta/test_v23_formalgen.py -v

# quiet
PYTHONDONTWRITEBYTECODE=1 python3 -m pytest FORMALGEN/tests -q

# single concerns
PYTHONDONTWRITEBYTECODE=1 python3 -m pytest FORMALGEN/tests/test_formalgen_core.py -k "bridge or negative_control" -v
PYTHONDONTWRITEBYTECODE=1 python3 -m pytest FORMALGEN/tests/test_formalgen_core.py -k "lean or lock" -v
```

### One-liners (there is no installed CLI entrypoint)

```bash
# corpus summary: id, door, internal entry->exit path
PYTHONPATH=FORMALGEN PYTHONDONTWRITEBYTECODE=1 python3 -c "
from formalgen.composer import find_internal_path
from corpus.lab_mechanisms import build_lab_mechanism_corpus
for m in build_lab_mechanism_corpus():
    print(f'{m.mechanism_id:32s} {m.door:10s}', find_internal_path(m, m.entry_object, m.exit_object))
"

# check one conditional Lean skeleton
PYTHONPATH=FORMALGEN PYTHONDONTWRITEBYTECODE=1 python3 -c "
from corpus.lab_mechanisms import get_mechanism_by_id
from formalgen.lean_certifier import certify_lean_source, generate_mechanism_lean
code, lock = generate_mechanism_lean(get_mechanism_by_id('cat_cas_xor_tape'))
r = certify_lean_source(code)
print(r.status, r.passed, lock)
"

# build a zero-search three-door custody chain
PYTHONPATH=FORMALGEN PYTHONDONTWRITEBYTECODE=1 python3 -c "
from corpus.lab_mechanisms import get_mechanism_by_id as g
from formalgen.composer import assemble_domain_chain_proof
chain = assemble_domain_chain_proof([g('cat_cas_xor_tape'), g('holo_borrow_return'), g('cat_chat_bundle_attest')])
print(chain.chain_id, chain.zero_search_assembled, len(chain.transfer_witnesses), chain.bound_certificate_sha256[:16])
"

# check a bridge by hand: typing + joint feasibility
PYTHONPATH=FORMALGEN PYTHONDONTWRITEBYTECODE=1 python3 -c "
from corpus.lab_mechanisms import get_mechanism_by_id as g
from formalgen.typing_and_feasibility import check_joint_feasibility, match_object_interfaces
a, b = g('eigen_mds_spectrum'), g('formula_df_alpha_screen')
donor, recip = a.object_map()[a.exit_object], b.object_map()[b.entry_object]
t = match_object_interfaces(donor, recip)
f = check_joint_feasibility(donor, recip, t.matched_bindings)
print(t.all_required_filled, f.feasible, f.reason, f.exact_rational_verified)
"
```

### Lean kernel for certification

FormalGen requires its [Lean pin](lean-toolchain) to agree with the
[shared library pin](../CAT_CAS/_lib/lean/lean-toolchain). Install that release
with `elan toolchain install "$(cat FORMALGEN/lean-toolchain)"` from the Lab
root if needed. This leaves the global default unchanged. A missing,
malformed or mismatched pin disables certification. Explicit
`THOUGHT_LEAN_BIN` and `LEAN_BIN` overrides must match the pin too.
Keep the original compiler and dependency pins when replaying external
Lean projects. Their compiled modules are specific to that toolchain.

```bash
# From THOUGHT/LAB, check the compiler selected by FormalGen
PYTHONPATH=FORMALGEN python3 -B -c 'from formalgen import find_lean_binary; print(find_lean_binary())'

# with Lean 4 installed, the same certificate is kernel-checked ("lean_kernel_verified")
# pinned toolchain: leanprover/lean4:v4.37.1 (FORMALGEN/lean-toolchain)
```

---

## 5. Honest limitations

- The [original graph study](https://arxiv.org/html/2611.41809v1) used
  32 mechanisms and 295 objects. Its 2,225 papers form a literature collection.
  Our built-in and discovered Lab records use a different corpus.
- HiGHS proposes candidate points. Exact checks reject spurious solutions,
  including fractional integers. A failed candidate can be inconclusive.
  The binding search considers up to 256 alternatives for duplicate signatures.
- The linear screen reports nonlinear omissions. Selected paths check supported
  expressions at one point. A failed path can have another valid starting
  point. Use `initial_state` to test alternatives.
- Equation witnesses leave universal domain preservation, physical assumptions,
  the scientific meaning of wire labels and empirical validation to separate
  proofs or experiments. The Q49 relation `Df * alpha = 8e` remains a negative control.

---

## 6. Provenance

- Method: Marom & Buehler, `arXiv:2611.41809v1` (categorical mechanism
  formalisation, signature typing, joint feasibility, proof-reuse chaining,
  locked-statement Lean repair).
- Mechanism sources are recorded per record in `source_ref`
  (`THOUGHT/LAB/CAT_CAS`, `EIGEN_HOLO/holo`, `EIGEN_HOLO/eigen_buddy`,
  `AGENTS/cat_chat`, `AGENTS/commonsense`, `AGENTS/market_bot`,
  `FORMULA/active/v2_3`, `FORMULA/FORMULA_FINAL_REPORT.md`, `ROADMAP.md` Savant
  Bridges 1/2/4/5).
- Custody: `THOUGHT/LAB/_schemas/RECEIPT_SCHEMA.md` and `_lib/receipt.py`
  (`thought.catalytic_receipt.v1`).
