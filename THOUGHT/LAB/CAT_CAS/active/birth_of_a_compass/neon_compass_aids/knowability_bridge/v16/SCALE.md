# OP63 and the sparse OP11 solver

**Both fresh 32,766-variable formulas have independently checked satisfying assignments.** Each has 32,766 signed triples. The host ran all twelve OP11 power iterations, both extreme-vector searches and the cavity calculation. The new path also runs a bounded repair when needed. The original guest and registry stay unchanged. The new external module has passed native checks and 32-bit compiler preflight. A linked image and KVM replay are still pending.

There are three different scale measures. The original maximum is 520 variables, 3,200 clauses and 134,940 unordered variable pairs. At 32,766 variables the pair dimension is 536,788,995, or **3,977.98×**. The variable count grew **63.01×**. The highest tested clause count, 33,282, grew **10.40×**. The large pair vector has sparse structural support after the first product. The evidence therefore supports the pair-dimension result for this workload. A general 1,000× increase in problem size remains open.

## Run one formula

[The runner](run_scale.py) uses the native host callback. The verifier rechecks the supplied formula and the packed witness or contradiction independently, without compiling or running the search. The demonstration below sends the large result directly to a second process. It writes no temporary files.

```bash
v=CAT_CAS/active/birth_of_a_compass/neon_compass_aids/knowability_bridge/v16
py="$(git rev-parse --show-toplevel)/.venv-linux/bin/python"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
set -o pipefail
nice -n 15 ionice -c 3 "$py" -B -W error "$v/run_scale.py" --demo large |
  nice -n 15 ionice -c 3 "$py" -B -W error "$v/run_scale.py" --demo large --verify -
```

Replace both `--demo large` arguments with `--dimacs formula.cnf` to try a file. The text format starts with `p cnf n m` and uses signed one-based variables, with `0` after each triple. Blank lines and lines starting with the token `c` are accepted. Only three distinct variables per clause are supported. The parser caps input at 2 MiB. Use `--dimacs -` to read a formula from standard input. The [input checks](check_run_scale.json) include multiline formulas and mismatched answers.

Without the pipe, the runner returns a single JSON envelope. Keep its canonical bytes to verify later with `--verify ANSWER` and the same formula. A successful check checks a reported UNKNOWN as a partial assignment with the stated number of violations. It conveys no decision for that formula. The assignment is in `receipt.witness` as hexadecimal bytes, with variable one in bit zero of the first byte. One means true. For an UNSAT result, the last eight entries in `receipt.values` are zero-based clause indices.

## Outcomes

[The original witness study](check_sparse_solver.json) compared eight jobs directly to the pinned native OP11 callback, down to the assignment, both raw scores, selected residual, diagnostic results and array contents. An additional eight jobs exercised the extended geometry. [Search selection](check_repair.json) used just these sixteen inputs, then locked the policy and generated seven fresh jobs. Each outcome below includes a concrete assignment. An UNSAT result additionally includes eight clause indices. UNKNOWN keeps a scored partial solution.

| Set | Original SAT | Original UNKNOWN | After repair SAT | After repair UNSAT | After repair UNKNOWN |
| --- | ---: | ---: | ---: | ---: | ---: |
| Selection, 16 jobs | 10 | 6 | 13 | 2 | 1 |
| Fresh, 7 jobs | 3 | 4 | 4 | 1 | 2 |

The [native module test](check_scale_guest.json) checks the separate-array implementation against a contiguous control. The following times come from one run per fresh input. The C clock includes admission, power, cavity, proof generation, two-array recovery, SHA-256 and serialization to a memory buffer. Total includes generation, packing, tape setup and [public proof verification](scale_verify.py). A separate contiguous replay and the larger numerical comparison are outside this return path. Timings exclude compiler startup and QEMU.

| Fresh input | Active pairs | Initial violations | Certified outcome | C ms | Total ms |
| --- | ---: | ---: | --- | ---: | ---: |
| 520 variables, 3,200 random clauses | 122,457 | 55 | UNKNOWN | 158 | 180 |
| 16,641 variables, degree 3 | 249,384 | 0 | SAT | 283 | 291 |
| 16,641 variables, 16,641 random clauses | 347,042 | 1 | SAT after one flip | 402 | 511 |
| 16,641 variables, degree 6 | 1,094,270 | 15 | UNKNOWN | 1,006 | 1,021 |
| 16,641 variables, forced contradiction | 347,306 | 1 | UNSAT with eight clause indices | 403 | 512 |
| 32,766 variables, degree 3 | 491,330 | 0 | SAT | 579 | 594 |
| 32,766 variables, 32,766 random clauses | 679,692 | 0 | SAT | 676 | 891 |

The 16,641-variable degree-six training input was repaired with six flips. Its fresh counterpart kept 15 violations after 2,605 visited nodes. The 520-variable hard input exceeded the 16-violation search threshold. These failures remain in the [frontier](scale_frontier.json) and the raw results. The two 32,766-variable confirmations needed no repair. They came from separate regular and random distributions, with no planted assignment.

## Why sparse support is exact

The [reference](../holo_qemu_unified_4pillar_vm_v10.c) expands every pair into a symmetric matrix. Each occurrence of a variable in a signed clause supplies a signed pair of the other two variables. OP11 considers pairs of occurrences at a common pivot. If the four other variables are distinct, each of the three ways to split them into two pairs contributes in both directions. Identical pair coordinates from different occurrences must retain their multiplicity. The denominator depends on the original pivot degree, including skipped overlaps. The arithmetic rounds each product by shifting before adding.

[The compiler](power_pairs.h) constructs those directed updates, sorts by target and assigns a compact index to every distinct target. Every source also occurs as a target because the reverse edge is present. A missing pair has no outgoing contribution and no incoming contribution. Its initial value is irrelevant to the first product. Its later values are zero, so it contributes zero to the norm and to the next product. This proves by induction that preserving the active coordinates preserves every norm, signed shift and normalization, subject to the checked arithmetic bounds.

The starting vector is dense. The compiler composes powers of the original affine LCG modulo 2³² to get the actual value at each used lexicographic position. It advances past the entire original dimension before generating the two subsequent seeds. The [independent checker](power_pairs.py) steps the generator sequentially through every position, groups occurrence pairs by distance in stable pivot order and applies NumPy integer scatter in both directions. It compares the active keys, raw values, normalized values and squared norms each round. At reference sizes it also checks the omitted positions against both original dense arrays. The [power test](check_power.json) covers 168 rounds with 43,282,440 forward contributions, each explicitly reversed.

A row starts with one saved occupied word. The forward pass adds each signed term modulo 2³², reads the difference, then subtracts the same terms in reverse order. Input coordinates are immutable until the inverse finishes. A preimage mismatch triggers repair from the retained word and rejection. The compiler bounds each row's sum of absolute weights by 524,287 and each normalized input magnitude by 131,072. The maximum absolute shift contribution is 4,096 times the weight magnitude. This fits signed 32-bit accumulation under the row bound. Norm addition is checked in 64 bits. Out-of-range data causes refusal. These are single-writer calculations with trusted code, input, plan and retained preimage.

[Stage B](sparse_solver.h) retains the original endpoint order in each Huber-clamped, degree-weighted product, adds both symmetric terms and retains the diagonal shift for the opposite extreme. Both 24-round searches have independent integer comparisons. Across 23 jobs these cover 11,986,704 normalized vector values. A separate contiguous version of the original cavity routine checks selection, ordinary and diagnostic paths. That cavity comparison shares the original numerical equations. The direct check of every signed clause against the packed witness is independent of those equations.

## Asymptotic scope and crossover

Write `n` for variables, `m` for clauses, `dᵢ` for each pivot degree, `D = 6 Σᵢ binom(dᵢ,2)` for the directed upper bound, `E ≤ D` for surviving updates and `U ≤ E` for distinct pair coordinates. For fixed iteration counts, the original two dense pair matrices and vector sweeps take Θ(`n² + m + D`) time and Θ(`n² + m`) words. The original dense matrix sweeps alone force quadratic time even on bounded-degree inputs.

* Building the lists and considering all pairs costs O(`n + m + D`). In-place heapsort and binary searches add O(`E log(E+1)`). Initial random access costs O(`U log(n+1)`).
* Each power round costs O(`E + U`) including inverse replay. Each extreme-vector round costs O(`n + U`). Cavity passes retain their original O(`n + m`) cost per sweep. At fixed search caps even a bounded repair takes O(`n + m`), with potentially large constants.
* The scalable construction needs O(`n + m + D`) words including preimages, solver and both tapes. For bounded degree this gives **O(n log n) time and O(n) words** for the calculation, compared with quadratic time and space in the dense implementation. This is a word-RAM argument with sufficient index and arithmetic width. The shipped prototypes enforce finite bounds. The sequential independent generator scan in the research oracle still takes Θ(`n²`) time. Public certificate checking for the fixed format takes linear time.

This is a restricted algorithmic result. A clean implementation can use the same sparse support. It gives no separation for unrestricted clean space times catalytic space. At high pivot degrees the list can cost more than dense storage. On matched native power tests at 519 variables and degree three the kernel ratio was 7.21×, or 2.37× including setup. At 520 variables and 3,200 random clauses the ratios were 0.410× and 0.098×. These single-input comparisons have no whole-kernel speed implication.

## What a proof means

[The postprocessor](sparse_repair.h) indexes the clauses in the dead pivot workspace. For each unresolved clause it tries a variable flip, ranked by the change in satisfied clauses. It never flips a locked variable twice on the same branch. A cutoff unwinds every attempted flip. Among depths 0, 2, 4, 8, 12 and 16, selection minimized the number of unknowns and then the depth. The selected depth is eight, with a 4,096-node cap. Search is skipped above 16 violations. Up to 16 initially violated clauses are checked for complete three-variable contradictions first.

A SAT result must satisfy every input clause. An UNSAT certificate names eight distinct input rows over the same three variables containing all eight possible sign patterns. Every assignment violates at least one of those rows. Any other unresolved outcome is UNKNOWN. [Controls](repair.py) covered all 256 sign subsets at all eight starting assignments, noncanonical permutations, seven invalid proofs and an inconsistent six-variable input with no single complete cube. The last remains UNKNOWN even after the bounded search exhausts those branches.

Paired omission of a forward term and its inverse **restored the tape and produced a wrong numerical value** on two initial states. The independent arithmetic oracle rejected both. Single omissions in either direction triggered recovery. An intentionally disabled recovery write produced an explicit failed-recovery status. This falsifies restoration as a correctness test by itself. The public verifier checks the final mathematical certificate, packet binding and reported closure. A seal is an unkeyed hash. It cannot by itself establish honest physical execution or accuracy of every internal diagnostic. Native test comparisons also inspect the buffers directly.

## Space, recovery and replay

The [guest extension](scale_guest.h) accepts S631 packets with at most 32,767 variables, 33,282 triples, degree 255 and 1,500,000 directed candidate updates. Each clause must contain three distinct valid signed variables. Eligibility also depends on arithmetic checks. A separate stage-A host study permits up to 65,536 clauses and 2,400,000 terms. These bounds apply jointly.

The [32-bit compiler output](check_scale_guest.json) attributes **40,941,799 B** of static symbols to the extension. This includes two 18,000,000-byte arrays, 1,460,292 B of pivot storage, 3,014,608 B of cavity and eigenvector arrays, 230,136 B of high tails, 199,692 B of literals, 32,767 B of witness and a 4,304-byte answer. The 131,068-byte cavity preimage array is within the solver count. The largest reported frame is 32,800 B, the OP63 entry is 208 B and each recursive search frame is 112 B. The original 262,144-byte stack and 16,384-byte rollback snapshot remain. Static storage here is reserved for the largest admitted plan even when a small case runs.

The physical primary and diagnostic buffers remain 16,384 B each. High variables occupy separate clean arrays, never addresses past the physical tapes. Only the first 4,000 physical words can be used for arithmetic. The standalone ABI checks the seeded entry state, captures the effect of the deliberate diagnostic disruption, regenerates the diagnostic buffer and compares every word of both arrays. A failure after admission regenerates from the trusted seed, verifies recovery and refuses the job. An unexpected initial state is refused without modifying the physical buffers. Four injected faults covering work, protected suffix, diagnostic suffix and a high tail all triggered refusal with exact recovery. Sixteen invalid inputs and 22 altered replies were rejected, including recomputed checksums on invalid proofs.

Host experiments allocate the term and cell buffers to each actual degree bound. For example, the 32,766-variable regular solver uses 18,840,650 B of numerical arrays, input and basic outputs, plus 262,896 B for both extended tapes, and 48 B of extra repair outputs. The optional trace adds 6,291,072 B. Guard arrays, the test wrapper's unused 16,384-byte tape, reference images, original and comparison copies, packed packets, assignments, Python objects, NumPy arrays and temporary gathers remain host costs. Per-input array sizes and clocks are retained in the receipts. The observed whole-process high-water mark was 507,316 KiB in the original runs. That figure includes runtime overhead and cannot be attributed to the kernel.

```bash
v=CAT_CAS/active/birth_of_a_compass/neon_compass_aids/knowability_bridge/v16
py="$(git rev-parse --show-toplevel)/.venv-linux/bin/python"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
nice -n 15 ionice -c 3 "$py" -B -W error "$v/scale_frontier.py"
nice -n 15 ionice -c 3 "$py" -B -W error "$v/scale_frontier.py" --full
nice -n 15 ionice -c 3 "$py" -B -W error "$v/check_live_scale.py" --preflight
```

The first command regenerates inputs and checks all witnesses and certificates against their clauses. The full form also reruns numerical controls, solver selection, fresh jobs, fault tests, callback and compiler checks. It compares deterministic fields while retaining the recorded times for the original study.

With [managed disk-backed Scratch](README.md#reproduce-from-the-lab-root), run `"$py" -B -u -W error "$v/check_live_scale.py" --live`. [The gate](check_live_scale.py) combines the [shared legacy workspace](PHASE.md) with the optional OP63 registry. NE15 and compatibility use their original separate images. Before candidate execution the gate checks the linked load segments against the tape boundary. [Archived control data](scale_archive.json) identifies 12 exact OP42 additions to the 237 replies, including the two guarded router cases. All other bytes must match. The gate then requires 23 native-to-guest proof matches, 18 invalid packets refused before initialization and two refused nested calls. The [plan](scale_guest_plan.json) is independent of the pending live receipt.

```text
FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: verified sparse arithmetic and witness generation beyond the original pair dimension
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite host readouts and a bounded-degree algorithmic comparison
carrier: catalytic_tape
geometry: two 4096-word buffers, clean high tails and one saved row word
tape-native loop: add contributions on occupied words, extract, undo, verify both arrays and check a certificate
repro: repository Python -B -W error v16/scale_frontier.py --full
hardware dependency: none for the ledger
```
