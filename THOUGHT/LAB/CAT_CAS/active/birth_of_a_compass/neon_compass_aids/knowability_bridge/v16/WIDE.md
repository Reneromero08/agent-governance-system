# OP64 at 524,287 active variables

**A native run produced a checked satisfying assignment for a connected formula with 524,287 variables and 524,287 clauses.** Every variable occurs two to four times. The assignment satisfies all the input clauses. The [retained answers](wide_confirm.json) include the full packed witnesses, diagnostic commitments, packet hashes and exact run schedules. The [ledger](wide_frontier.json) links the earlier experiments and records the cost.

[Revision 2](../holo_qemu_unified_4pillar_vm_v10.c#L2974) caps OP11 at 520 variables and 3,200 clauses. On this sparse family the new specimen reaches **1,008.24× the variable count** and **163.84× the clause count**. The nominal triangular dimension rises from 134,940 to 137,438,167,041. Only 7,864,015 pairs participate. The [integrated V16 wide image](RELEASE.md) reproduced the connected limit case in QEMU and the host checked every clause. General problem difficulty and dense capacity remain open.

## Run it from the Lab root

This is a standalone experiment. The default V15.1 image is unchanged. The OP63 and OP64 candidates are separate builds. Both use the same two physical tapes and share memory with legacy phases in their respective builds.

```bash
v=CAT_CAS/active/birth_of_a_compass/neon_compass_aids/knowability_bridge/v16
py="$(git rev-parse --show-toplevel)/.venv-linux/bin/python"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
set -o pipefail
nice -n 15 ionice -c 3 "$py" -B -W error "$v/run_wide.py" --demo limit --retained |
  nice -n 15 ionice -c 3 "$py" -B -W error "$v/run_wide.py" --demo limit --verify -
```

This regenerates the formula and checks the published proof. Replace `--retained` with `--explain` to run the numerical search from scratch. The solver prints a canonical answer to standard output and the execution details to standard error. Other demos are `triple`, `mixed` and `high_cube`. For a DIMACS file use `--dimacs formula.cnf` in both commands with `--explain` on the first. Each clause has exactly three signed literals on distinct variables, terminated by zero. The reader accepts up to 24 MiB and uses seed 151 for files. The [public verifier](wide_verify.py) can check proofs without invoking the C search.

The S641 body starts with four bytes `S641`, then unsigned 32-bit `n`, `m` and the outer seed, followed by `m` signed 32-bit triples. All integer fields are little-endian. The outer HOLO140 packet uses opcode 64 and flags 1. The [builder](wide_build.py) limits `3 ≤ n ≤ 524287`, `0 ≤ m ≤ 524287`, degree at most 16 and `D = 3 Σ d(d−1) ≤ 9437184`. The narrow leaf still admits some higher degrees. Neither format subsumes the other.

## Choosing between OP63 and OP64

For new inputs, [run_k2.py](run_k2.py) chooses a format before solving. Pass a DIMACS file or a named demo. A single invocation allocates only the chosen bank. For example, using the same variables as above, this solves a small instance, verifies it in a second process and reports the selected opcode.

```bash
nice -n 15 ionice -c 3 "$py" -B -W error "$v/run_k2.py" --demo sat --explain |
  nice -n 15 ionice -c 3 "$py" -B -W error "$v/run_k2.py" --demo sat --verify -
```

The router uses OP63 when n ≤ 32,767, m ≤ 33,282, degree ≤ 255 and D ≤ 1,500,000. It first checks the original signed values using 64-bit absolute values, so 65,537 cannot alias variable 1. The remaining inputs must pass the OP64 checks. After dispatch the solver never retries a refusal on the other implementation. The receiver independently chooses the expected packet and rejects a valid answer to a different one.

One serial session can keep both compiled images attached to a single 52,548,800-byte bank. A narrow-only invocation reserves 9,715,680 bytes. A session holds a lock through verification, checks the selected bank boundary, and refuses calls after close. The two numerical routines each start from the new packet and initialized physical tapes. The common bank carries no trusted cross-job answer.

On [eight fresh jobs](check_k2.json), the automatic route achieved **1.190× verified throughput** relative to always using OP64. Four orders ran both methods on every input. The four narrow-compatible jobs yielded 1.532× throughput, and the four wide-only jobs yielded 1.0003×. Every corresponding numerical field, tape effect, assignment and contradiction agreed. Only the two packet bindings, opcode and seal may differ.

| Variables | Clauses | Selected | Result | Median automatic ms | Median OP64 ms |
| ---: | ---: | --- | --- | ---: | ---: |
| 16,635 | 33,270 | OP63 | UNKNOWN, 11 violations | 758.1 | 1,227.7 |
| 32,769 | 32,769 | OP64 | SAT | 452.7 | 449.2 |
| 12,288 | 11,264 | OP63 | SAT | 77.2 | 136.2 |
| 7,002 | 21,006 | OP64 | UNKNOWN, 40 violations | 1,081.9 | 1,085.2 |
| 32,766 | 32,766 | OP63 | SAT | 628.0 | 835.4 |
| 32,772 | 21,854 | OP64 | UNSAT | 524.7 | 523.4 |
| 8,193 | 16,386 | OP63 | SAT | 337.6 | 568.8 |
| 16,644 | 33,288 | OP64 | SAT | 1,216.0 | 1,217.6 |

The 7,002-variable job exceeds the narrow term budget at 1,512,432. The last job exceeds the narrow clause cap by six. Other controls exercise degrees 16, 17, 255 and 256, the 32,767/32,768 index boundary, invalid wide literals, changed answers and a closed session.

The common input is a prepared array of signed 32-bit triples. The timed path includes routing, packet creation, validation, solving, exact tape comparisons, proof verification and canonical answer encoding. One queue produced 1,869,760 packet bytes with selection and 2,431,876 when forced wide. Median callback totals were 4.985 and 5.974 seconds. Median verified totals were 5.075 and 6.046 seconds. Charging an additional standalone reader on both sides still yields 1.182×. The reader was slower for automatic selection, 84.1 versus 57.8 ms. Construction of both images and the bank took 1.508 s, and generating the formulas took 26 ms. These and the warm-up controls precede timing. Peak process RSS was 507,316 KiB. A one-shot CLI call includes startup, one compilation and a preliminary format check. The timings describe a warm native session.

Replay with `nice -n 15 ionice -c 3 "$py" -B -W error "$v/check_k2.py" --full`. The [test](check_k2.py) compares all deterministic fields across the new and retained runs and prints both timing summaries. The two guest candidates remain separate.

## What the result covers

[The generator](wide_inputs.py) draws independent permutations and signs without an assignment. Connectivity is measured by repeatedly contracting all variables in each clause until labels stop changing. The limit input moves three occurrences from degree-three variables to distinct degree-three neighbors. The resulting histogram has 3 variables of degree two, 524,281 of degree three and 3 of degree four. It reaches the term bound exactly. Moving one more occurrence trips admission. The high-cube control has two components, a connected large component and an eight-clause contradiction on variables 524284 to 524286.

| Unseen input | Variables | Clauses | Active pairs | Violations before → after repair | Result | Verified seconds in two orders |
| --- | ---: | ---: | ---: | ---: | --- | ---: |
| Triple cover | 524,286 | 524,286 | 7,864,077 | 2 → 0 | SAT | 21.924 / 23.709 |
| Mixed covers | 524,286 | 480,595 | 6,946,060 | 6 → 0 | SAT | 20.492 / 21.565 |
| Exact limit | 524,287 | 524,287 | 7,864,015 | 5 → 0 | SAT | 21.025 / 23.848 |
| High cube | 524,286 | 349,530 | 3,145,653 | 1 → 1 | UNSAT | 10.603 / 11.134 |

The solver runs all 12 sparse power steps, both 24-step vector searches, orientation, the 16/16 Bethe and BP schedules, an alternate seed if needed and both diagnostic runs. [Bounded repair](sparse_repair.h) checks for a contradiction around the first 16 violated clauses, then allows up to 4,096 search nodes and depth eight if at most 16 clauses remain violated. A SAT result requires an independently checked assignment. UNSAT requires eight distinct clauses covering every sign combination on one triple. UNKNOWN includes the number of unsatisfied clauses in its witness. A cutoff cannot supply an UNSAT result.

These formulas have low density. In particular, when each variable occurs at most three times, every subset of k clauses touches at least k variables by counting incidences. A matching assigning each clause its own satisfying variable therefore exists. The three-cover case is an arithmetic and scale test. The high-cube contradiction is deliberately local. None of the four inputs establishes a harder SAT class.

## Selecting a policy

[Training](wide_search.json) used three smaller formulas and all six orders of three builds. Median total verified times for one pass through the training set were 3.315 s for recomputing every product, 2.251 s for caching raw products when possible and 2.203 s with an additional 1,024-entry destination hint table. The selection rule prefers the simpler cache when it is within 2% of the fastest median. The hint table won by a small margin.

[Confirmation](wide_confirm.py) ran the selected and always-recompute builds on each fresh input in both orders. The two batches took 101.308 and 105.513 s for recompute, 74.043 and 80.255 s for the selected build. The median of the two ratios was **1.341×**. All 16 calls agreed byte-for-byte within each input. Three SAT jobs needed 13 product passes instead of 24. The high-cube job needed 12. The comparison isolates a scheduling gain inside the new solver. Revision 2 cannot take these packets.

The clock starts with the prepared packet, includes host copies, guard buffers, seeded tape construction, hashes, admission, arithmetic, recovery, serialization, byte comparisons and independent proof verification. Receiver time on the limit case was 124.5 and 125.9 ms. The table excludes packet generation (31–240 ms per input), graph and initial format checks (88–125 ms), building both C images (1.29 s together), interpreter startup, input files, and the separate numerical reconstruction. The full confirmation harness took 363.22 s after import. The search harness took 48.52 s after import. These are shared-host measurements with just two confirmation orders.

**The larger solver lost the common-size comparison.** On 12 shared inputs up to 32,767 variables the [previous OP63 build](SPAN.md) spent 2.460 s in callbacks and OP64 spent 3.668 s. The numerical fields, diagnostic effects, assignments and restoration fields agreed. This is one fixed-order pair per input in a regression suite, with different wire widths. It is enough to reject a blanket speedup claim. Keep the smaller implementation for workloads it already handles.

## How it fits

[The row compiler](wide_power.h) visits incident triples at each lower endpoint. For every valid pair of clauses at a common pivot there are six directed terms. Four cross pairs can be new. The other two come from pairs within an original clause. Thus the active set has at most `2D/3 + 3m ≤ 7,864,317` entries. At a given endpoint there are at most 16 occurrences, two pivot choices, 15 alternatives and three destinations. The row holds at most 1,440 commands. A 64-bit triangular rank drives four positional affine jump tables. The low 19 bits of each key store a partner column. The upper 13 store a signed value from −2,559 through 2,559 or an index into a checked spill table.

A row borrows occupied primary words. It stores their previous values, adds the directed terms, reads the differences, walks the commands backward and checks both restoration and a separate reverse sum. The rotating window stays in the first 4,000 words. The final 96 words of each physical tape remain protected. If raw differences exhaust the stream, the solver repeats that round using the known norm and retains normalized values. Norm, roles and raw value tags must agree. Tags detect some faults and have collisions. Final certificate checking is independent of them.

The following finite bounds are [recomputed with integer arithmetic](wide_frontier.py).

* Symmetry gives equal absolute row and column sum bounds. For each pivot degree d from 2 to 16, `(d−1) floor(512/(d+4)) ≤ 375`. Including the two pivots, three choices and 16 occurrences gives at most 36,000 before division by 32. The Euclidean operator norm is at most 1,125. Per-term floor rounding costs at most 1,440 per coordinate. Since `√U < 2805` and initial magnitudes are at most 1,024, the raw norm stays below 3,235,399,200. The maximum coordinate bound using the enforced 131,072 cap is 147,457,440. Squared norms fit unsigned 64 bits.
* Let h be the right shift that brings the integer norm down to at most 65,535. With h zero, the true norm is strictly less than twice the positive denominator, including the zero-vector convention. The normalized norm is below `2 × 65536 + 2805 = 133877`. With h positive the denominator is at least 32,768. The lost fraction of the norm and the coordinate floors give the upper bound `65536 × (1 + (1 + 2805)/32768) + 2805`. For any single coordinate its shifted magnitude exceeds the denominator by at most one when h is positive, so the 131,072 cap also holds.
* Each escape contributes at least `2560²` to squared norm. At most 2,734 escapes can occur, below the 3,072 slots. The byte code uses one byte for [−120,119], two for [−1920,1919] outside that first interval and five otherwise. A normalized stream needs at most `U + floor(133877²/120²) + 3 floor(133877²/1920²) = 9,123,556` bytes, below 10 MiB.

### Peak storage and proof costs

| Reservation | Bytes | Lifetime |
| --- | ---: | --- |
| Key and row arrays | 33,554,420 | Later reused for 27,787,216 bytes of refinement state including a primary preimage |
| Incidence and product arrays | 18,928,632 | Includes 10 MiB stream, 25,600 jump bytes, 24,576 escape bytes, 4,096 hint bytes and a counter |
| Later vector or repair arrays plus clean tails | 16,745,192 | Overlays the product arrays after their last read. Two clean high tails account for 4,162,296 bytes |
| Retained answer | 65,744 | Separate through serialization |
| Shared bank, i386 / native | 52,548,796 / 52,548,800 | Four bytes of native alignment padding. Verified for both layouts |
| Registry plus legacy static arrays, i386 | 53,689,346 | Includes the bank and original router snapshot. Four additional bytes hold the bank address |

[The layout](wide_arena.h) reuses memory across disjoint lifetimes. These rows overlap. Add two physical arrays of 16,384 bytes each, the reserved 262,144-byte stack, the remaining modules, code, alignment, guest layout and up to 6,291,524 input bytes. The largest compiler-reported individual frames are 26,012 and 17,352 bytes for the two generated units. Linked size and stack high water remain unmeasured. High tails are clean storage. The diagnostic array is intentionally disturbed, its effects recorded and then recovered from the trusted seed. The preimage checks cover both physical arrays. This design does not remove the primary backup or support arbitrary unseeded entry.

The native harness uses a separate bank per competing image, packet and output copies, two guard-wrapped arrays plus reference tapes, a 140,000-byte output buffer, generated assembly, LLVM, NumPy and the Python receiver. The limit frame was 131,998 bytes. Peak process RSS was 507,316 KiB in confirmation, 600,916 KiB during [regression](check_wide.json) and 875,172 KiB in the [numerical reconstruction](wide_oracle.json). These are process measurements, excluding separate compiler children. Reconstruction retains 276,814,804 bytes of named power arrays on the limit case, plus temporary arrays during grouping and sorting. The later 48-vector trace there is 100,663,104 bytes.

## Standalone checks and integrated replay

[The independent reconstruction](wide_oracle.py) groups pairs by pivot, ranks from the other end of the triangle and advances the generator with binary jumps across gaps. At the exact limit, 7,618,303 active ranks are at least 2³². The last is 137,438,160,691. It compares every initial, raw and normalized coordinate and each tape image, then every retained weight and all 48 vector iterates including contributions from discarded zeros. The same tests cover the high-cube input. A contiguous implementation of the original cavity math checks the split arrays, pre-repair witness and diagnostic bytes. It shares the original equations. Independent clause checks verify the final answers.

[Regressions](check_wide.py) exercise 39 interleavings with legacy calls at one address, 94 malformed legacy requests, 17 malformed S641 bodies, stale preimages, nested execution, 22 altered answers or framings and all 262,145 values in the allowed signed coordinate range. All 16 injected faults caused refusal with exact physical restoration, including paired omission of an update and its inverse. This is finite coverage.

```bash
nice -n 15 ionice -c 3 "$py" -B -W error "$v/wide_frontier.py"
nice -n 15 ionice -c 3 "$py" -B -W error "$v/wide_frontier.py" --full
nice -n 15 ionice -c 3 "$py" -B -W error "$v/check_live_wide.py" --preflight
```

Default replay checks prior ledgers, both timing schedules, all four large certificates, capacity bounds and provenance. `--full` repeats native regression, reconstruction, the compiler preflight and the exact-limit solve. `--retime` adds the calibration and timing panel, retaining the originally selected method for the fixed comparison.

The [guest plan](wide_guest_plan.json) covers the original 222 streams and 15 guarded streams. Only 12 registry listings have an allowed change, the OP64 descriptor. It also requires 23 solver answers, 21 legacy comparisons, 94 malformed legacy requests, 19 S641 body or header refusals and two nested refusals. [Live replay](check_live_wide.py) requires a current managed disk-backed Scratch payload, the existing reduced-priority launcher and linked segment checks before any candidate boot. The 32-bit compiler preflight passed. The standalone ledger covers native execution. The [V16 release record](v16_release.json) includes the integrated QEMU run with OP60, OP61, OP62 and OP64 registered.

```text
FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: verify scale and certificates for bounded-degree signed triples
BRANCH_STATUS: OPEN
OFF_MOONSHOT: bounded-degree signed triples and explicit proof verification
CARRIER: catalytic_tape
GEOMETRY: 4096 words per physical tape, both clean high tails, one shared phase bank
TAPE-NATIVE LOOP: add the directed terms through occupied words, extract, undo and verify
REPRO: repository Python -B -W error v16/wide_frontier.py --full
HARDWARE DEPENDENCY: Linux x86-64 GCC and libLLVM 21.1 for host arithmetic
```
