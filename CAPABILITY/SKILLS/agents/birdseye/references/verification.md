# Checking Birdseye results

## KV-cache evidence

On 2026-12-14 (Arizona), OpenCode ran `subq/subq-savant-1.4` on 36 complete Lab files at `66dc96e01`. The pack estimate was 75,204 tokens. The two forks asked different questions from the same neutral base. Only research received a follow-up.

| Turn | Fresh input | Cache read | Cache write | Cached share |
| --- | ---: | ---: | ---: | ---: |
| Prime | 75,341 | 0 | 0 | 0.00% |
| Research fork | 6,047 | 75,264 | 0 | 92.56% |
| Architecture fork | 152 | 81,152 | 0 | 99.81% |
| Research resume | 7,214 | 81,280 | 0 | 91.85% |

The two first fork turns together read **156,416 of 162,615 input tokens** from cache. Divide summed reads by summed fresh input, reads and writes. Exclude priming, resumes, reasoning and output from this fork comparison. A fork can reuse more tokens than the original prompt contains because its prefix includes the base answer. A zero write count did not preclude later reads.

Use `--usage` with the saved base ID or pack directory. It checks completed receipts against local OpenCode `step_finish` events. A positive `cache_read` demonstrates reported reuse. A missing counter or zero denominator gives an unknown percentage. Never infer a hit from response time or session ancestry. This single consecutive run established neither a retention window nor cost savings.

For a fresh benchmark, use an authorized representative pack, two different questions and one follow-up. Keep the base unchanged. Verify the fork parent IDs, distinct child IDs, identical first input hashes and unchanged resumed ID against OpenCode's session records. Keep local IDs with the pack. If the report disagrees with the logs, preserve the evidence and investigate before spending another request.

## Check the claim and the proposed test separately

- **Numerical example.** Savant found different cutoffs in HOLO and FORMULA Q07. Its example `[1, 1e-12]` gives a participation ratio near 1 even without a floor. Replaying `[1.1e-10, 9e-11]` in `_lib/spectral.py::participation_ratio` gives 1.0000 with HOLO's `atol=1e-10` and 1.9802 with Q07's `rtol=1e-12`. Match preprocessing too. HOLO takes samples and Q07 takes a matrix. Keep caller-specific conventions when sharing code.
- **Test coverage.** Savant suggested a passing FORMALGEN suite could disprove a dependency. `FORMALGEN/tests/test_formalgen_lab_paths.py::test_eigen_buddy_and_spectral_replay_both_paths` calls Eigen Buddy directly but skips without Lean. Check collection, execution and the specific assertion before interpreting a pass.
- **Contradictions.** The Feral Resident README described an incomplete prototype and also claimed all phases were complete. Cite both statements and check the implementation before changing status. A contradiction alone cannot tell you which statement is current.
