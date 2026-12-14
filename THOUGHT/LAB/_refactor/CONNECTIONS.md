# Cross-project discovery

Check [Hormigua's Lab board](../HORMIGUA_MESSAGE_BOARD.md) for findings that
have a concrete test in another project. From the Lab directory, run
`python3 -B _refactor/board.py` for headlines or add `--since <commit>` to
catch new posts and replies. Keep the commit hash in the handoff. The two
human-readable impact commands surface at most one matching headline, even
without a graph database. Board notes never change replay JSON or assign work.
Specific experiment tags take priority over a broad project tag. The reader
warns on missing routes and duplicate IDs. Run `python3 -B _refactor/board.py --check`
to validate the tags against tracked Lab folders before handing off a post.

[One-way communication](HANDOFF.md) prices sender readings and retained
messages when the recipient has private information. One matched episode
settles BABB. Run `../../.venv-linux/bin/python -IB _refactor/handoff_study.py --check`.

[What can a reader learn?](OBSERVABILITY.md) connects memory, probe selection
and sender accuracy. A single fourth moment preserves all 230 sparse packet
IDs. Run `../../.venv-linux/bin/python -IB _refactor/observability_study.py --check`.

[Sparse messages](SPARSE_TRANSFER.md) compares 220 pairwise classes with
230 classes using two additional triple correlations at the same eight-bit
price. The [shared statistics](../_lib/clock_signatures.py) and
[exact likelihood pooling](../_lib/likelihood.py) are available to future
readers. Run `../../.venv-linux/bin/python -IB _refactor/sparse_transfer.py --check`.

[Compass reply compression](COMPASS_COMPRESSION.md) tests which measurements
preserve the evidence for each fault. The 507-group detector replayed all
960 sessions exactly. The 34-group detector missed two additional local
faults on fresh panels. New experiments can import `rank_mod` from
[`_lib.modular_rank`](../_lib/modular_rank.py) for exact integer inputs.

[Clock spectra](CLOCK_SPECTRUM.md) tests the Torus note's Fourier idea
against the Lost Origin sensor. Four spacings and a count represent all
eleven-site shapes. Three spacings supply a partial predictive control.
Run `../../.venv-linux/bin/python -IB _refactor/clock_spectrum.py --check`.

For new experiments import `NativeEigen` from [the shared module](../_lib/native_eigen.py).
The original Eigen Buddy script re-exports the same model. Dataset loading
is lazy and only training seeds the generator. The [CPU contract](test_native_eigen_contract.py)
compares two models, their gradients and synthetic token windows against the
hash-pinned FORMULA Q12 baseline. The historical verdict stands.

[N12 and Compass packing](PACKING_TRANSFER.md) separates the price of an
installation from replies spent on individual targets. Replay with
`python3 -IB _refactor/packing_transfer.py --check`. The
[CORTEX and Cat Chat audit](CORTEX_AUDIT.md) records the shared vector
contract and the readers of the old local indexes.

[Decision-focused calibration](DECISION_PROBE.md) tests whether prioritizing
disagreements about the next move helps with individual noisy replies. Run
`python3 -B _refactor/decision_probe.py --check` to reproduce the paired results.

The [frontier replays](FRONTIER_CONNECTIONS.md) cover the anonymous hierarchy
proof, the failure of the two-level cost shortcut and a symmetric control
for deciding when to spend a measurement.

[Decision memory](DECISION_MEMORY.md) connects EIGEN_HOLO's Walsh transform
with Compass frequency and phase transfer. It includes a pair of histories
that agree on every future purchase but predict different next readings.

From `THOUGHT/LAB`, start with the question or file being worked on.
The two CPU probes below need NumPy and read local evidence directly.
Neither imports an experiment or runs a model.

```sh
python3 -B _refactor/connection_checks.py fault
python3 -B _refactor/connection_checks.py joint
```

## Two controls for reusing measurements · 2026-12-14

**Q36 × catalytic phase oracle.** [Q36](../FORMULA/baselines/v2_2/q36_bohm/verify_q36_fabric.py#L142) accepts a positive divisor of the true order in its single-scale score. For base 2 modulo 21 the order is 6. Six grating samples give a unique nonzero-lag autocorrelation maximum at 3. That scores a hit, yet 2³ mod 21 is 8. The [phase oracle](../CAT_CAS/3_physics_complexity/20_catalytic_eigen_shor/20_10_tiny_compress_phase/1_holographic_phase_oracle.py#L108) rejects 3 and accepts 6 and 12. Report divisor hits, modular returns and exact orders separately. This example tests the scoring criteria only.

**Q15 × Compass.** [Test 3](../FORMULA/baselines/v2/q15_bayesian/code/test_v2_q15.py#L556) names a feature `bayesian_posterior` but computes inverse covariance trace. On rows (−½, 0), (0, 0), (½, 0) it returns 4. Doubling every coordinate gives 1. This feature can rank clusters under a fitted threshold. It cannot supply a probability or stopping guarantee. [Compass](../CAT_CAS/active/birth_of_a_compass/phase_confidence/wagers.py#L65) divides each reply weight by its group's mean before rounding the log increment. A common multiplier cancels. Check that normalization and the assumed reply law before using a score for sequential decisions.

Run `python3 -B -m unittest _refactor.test_transfer_controls` for independent
small examples. These checks leave the original experiment verdicts unchanged.

## Ask the graph for something new

Use [the AGS graph build](GRAPH.md) with a fresh `GRAPH` filename in managed
disk-backed Scratch. A graph built before discovery was added needs a rebuild.
Include untracked files to see in-progress experiments. Results mark these
as drafts according to the snapshot.

```sh
F=CAT_CAS/active/birth_of_a_compass
M=CAT_CAS/4_holographic/33_mera_compression
python3 -B _refactor/repo_graph.py discover "$GRAPH" "$F/phase_confidence" --against "$F/hidden_timescale"
python3 -B _refactor/repo_graph.py discover "$GRAPH" "$F/active_inquiry" --against "$F" --kind reuse
python3 -B _refactor/repo_graph.py discover "$GRAPH" "$F/fault_depth" --against "$M"
python3 -B _refactor/repo_graph.py discover "$GRAPH" "$M/2_subspace_overlap.py" --against FORMULA
python3 -B _refactor/repo_graph.py discover "$GRAPH" EIGEN_HOLO --kind reuse --json
python3 -B _refactor/repo_graph.py discover "$GRAPH" CAT_CAS/_lib/lean --kind copy
AGS_DISCOVERY_GRAPH="$GRAPH" python3 -B _refactor/impact.py EIGEN_HOLO/eigen_buddy/_lib/alignment/procrustes.py
```

`impact.py` and human-readable `replay_audit.py impact` show short pointers
for the worked examples without a database. With `AGS_DISCOVERY_GRAPH` set,
other single-file queries can show one new lead. No background process or
change to replay JSON. Use `discover` for up to three results by default,
with `--limit` to adjust. A path and `term@line` on each side show where to look.

| Kind | Evidence | Decision |
| --- | --- | --- |
| transfer | A rule joins different operations. Live discovery skips reviewed pairs unless requested or their evidence changes. | Replay the proposed check before drawing conclusions. |
| related | Shared methods with at least one uncommon signal in the target scope | Compare the underlying assumptions before spending more time. |
| reuse | Matching Python function syntax trees spanning ≥15 lines | Compare globals, callers, and replay pins. EIGEN_HOLO and CAPABILITY share three such functions in their Procrustes modules. |
| copy | Equal SHA-256 on source files ≥512 bytes | Check both paths, including frozen consumers. The shared Lean library and baseline copies are examples. |

The index scans Python, Lean, C/C++, CUDA, Rust and short Markdown notes.
Project groups follow folder conventions. Each direct Compass child is a
separate experiment for discovery. Nested folders belong to that experiment.
Start from a child to find siblings. Start from the parent to look outside
Compass. Repeated matches to the same function count as one suggestion.
Same-name imports can lead through wrappers into shared implementations.
Term matching is heuristic and can miss unfamiliar vocabulary. Add new
method pairs in `connections.BRIDGES` with a control that could disprove them.
Keep speculative links out of dependency traversals. The query rechecks
reported files by hash. A snapshot can miss new consumers. Run `check` and
inspect the paths before any consolidation. A match never authorizes removal.

## Tracing implementations

Run `ags-graph map _research --limit 9` for the research reports and their
drivers. Discovery includes the explicit study list in [connections.py](connections.py).
Maintenance programs, generated data and test fixtures in this folder stay out.

Use `ags-graph trace EIGEN_HOLO/eigen_buddy/proofs/cybernetic_loop.py --kind reuse`
to see the three Q17 copies of `gen_transforms`. The same query on
`EIGEN_HOLO/holo/weights/pipeline/03_adapter/complex_gpt2_compress.py`
connects the compressor's `retrieve` method to the FORMULA v4 complex phase test.
These symmetric links compare names, signatures, constants and function bodies
across experiments. The two programs may still use different globals, weights
or inputs. Keep the historical measurement code intact.

An explicit discovery query can still find identical files and shared
`main` entry points. Routine graph traces omit these common templates.
Transfer suggestions remain hypotheses. The Python signal scanner skips
words printed in console summaries and recognizes array rolls as shifts.
Use `ags-graph research TOPIC --kind memory` for reviewed evidence.

## Two worked connections

**MERA × FORMULA × Compass.** Can we identify the ambiguity pairs using only
the questions? Take the six single-bit [questions](../CAT_CAS/active/birth_of_a_compass/fault_depth/synthesis.py)
at each pivot, retain the 62 real settings, drop empty columns and normalize.
Use [MERA's principal angles](../EIGEN_HOLO/holo/weights/pipeline/02_wormhole/2_subspace_overlap.py)
and sum their squared cosines. Across 465 pairs, all 15 maxima scored 5.
Comparing *after* selection reproduced exactly the 15 pairs in the
[resolution record](../CAT_CAS/active/birth_of_a_compass/fault_depth/resolution.json).
This is a retrospective screen for candidate pairs. The [installation proof](../CAT_CAS/active/birth_of_a_compass/fault_depth/INSTALLATIONS.md)
establishes why the pairs matter.

[FORMULA Q07](../FORMULA/active/v2_3/q07_multiscale/scripts/run_q07_multiscale.py)
provides a control. For summed projectors, participation ratio equals
`r² / (r + 2s)`, where r is the sum of ranks and s the score above.
Direct computation agreed on every pair. Ranking by lowest participation
alone puts (−8, 0) and (0, 8) first because pivot 0 has rank five instead of six.

A separate exact check works because subtraction and XOR have the same
lowest differing bit. On all 64 slots adjacent spaces go from mean cosine
0 to 1 after XOR alignment. Restricting the resulting template to real
settings preserved all 121,086 answers and all 344 policy stops. A global
rank-16 approximation retained 96.05% energy but flipped 1,956 answers and
made 145 stops admit the wrong primary bit in this run. The experiment
already uses bitsets. No performance gain is assumed.

**Anonymous sensors.** The Task Equivalence follow-up hides the ordering of
families, settings and local symbols. The `fault` probe independently simulates
64 relabelings on the same geometry, now including all seven letter classes.
For each family put 1/class size in entries whose two tokens show the same
letter and zero elsewhere. The inner product of two such matrices equals the
sum of squared principal cosines. All 29,760 scores matched `2 + v₂(gap)`,
where v₂ counts trailing zero bits of the distance between hidden family
indices. Scores 2 through 6 grouped 240, 120, 60, 30 and 15 pairs respectively.
Each threshold splits families by another low bit, up to arbitrary ordering of
siblings. Shuffling the tokens of just one family preserved its histogram but
changed the scores in every control. This tests a geometric prediction on
synthetic calibrated symbols. It measures neither paid acquisition cost nor
which tasks admit shared actions.

**EIGEN_HOLO × Joint Sampling.** Adapt the [Walsh transform](../EIGEN_HOLO/holo/weights/pipeline/01_distill/holographic_cybernetic_engine.py)
to integer arithmetic. Multiply the two transformed loss masks per world,
sum by population, then transform again and divide by eight. The resulting
joint losses and the marginals reproduce all 192 cells of the recorded
`joint_sampling/geometry.json`. Only pair (1, 2) has a nonzero difference
spectrum, `[0,0,0,0,4,4,4,4]`. Its inverse explains the observed double-loss
difference of +2 at shift 0 and −2 at shift 4 out of 32 trials each.
This check concerns XOR-shared seeds. It does not establish the wiring
assumptions for a different experiment.

### XOR shift controls

**2026-12-14 · N33 × Q57.** The [N33 identity](../CAT_CAS/baselines/b09_catalytic_register_records/n_stages/n33_bpspace_sketch_and_gfp_crt_wall2/verify_n33_bpspace_sketch_and_gfp_crt.py#L4669)
uses arithmetic modulo three. The [Q57 audit](../FORMULA/active/v2_3/q57_mera_holography/scripts/refute_q57_mechanism.py#L99)
uses joint feasibility, XOR in a round function and shifts of a boundary.
The [second audit](../FORMULA/active/v2_3/q57_mera_holography/scripts/refute_q57_mechanism_v2.py#L271)
also checks feasibility and counts XOR operations separately from its shift sweep.
These operations do not establish a shared XOR seed law. For four seeds,
positions 1 and 2 align at cyclic offset 1 and XOR shift 3. Even with
the right shift, reducing the counts 0 and 3 modulo three loses their
distinction. Require the seed mapping and integer counts before reusing
[the Compass calculation](../_lib/invariants.py).

The live CLI filters this specific method match on either audited script
while the reviewed files and checks still match. Use `--include-reviewed`
to inspect the original suggestion. Other methods remain eligible.

Run `python3 -B -m unittest _refactor.test_connections.TransferTests`.
The unsigned-input regression checks four simultaneous hits. Signed
marginals return zero misses. The two recorded Compass replays produced
byte-identical output before and after the fix.
