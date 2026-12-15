# Sharing the unused end of the column array

**The 48-group case now fits.** On a fresh formula in the same family, the median verified time fell from 859.7 ms to 755.1 ms. All four solvers returned the same satisfying assignment. The new implementation improved throughput on the full ten-formula panel by **4.07%** over [the first packed compiler](DUPLEX.md) and **19.35%** over the [checked single-bank solver](COMPACT.md). The 256-group case still favors the earlier checked implementation. These comparisons concern native OP63 and leave the default guest untouched.

## Use the solver

The [runner](run_span24.py) checks its sources and the compiled image. Its `displaced` demo is the original 48-group miss, with nine violations. This demonstrates the storage change on the same input. The SAT result above belongs to the new seed.

```bash
v=CAT_CAS/active/birth_of_a_compass/neon_compass_aids/knowability_bridge/v16
py="$(git rev-parse --show-toplevel)/.venv-linux/bin/python"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
set -o pipefail
nice -n 15 ionice -c 3 "$py" -B -W error "$v/run_span24.py" --demo displaced --explain |
  nice -n 15 ionice -c 3 "$py" -B -W error "$v/run_span24.py" --demo displaced --verify -
```

For a [DIMACS input](SCALE.md#run-one-formula), replace both `--demo displaced` options with `--dimacs formula.cnf`. The [original verifier](run_scale.py) also accepts the same formula with `--verify ANSWER`. A checked SAT result has a valid witness. A checked UNSAT result has an explicit eight-clause contradiction. UNKNOWN reports the exact violation count of the returned assignment without deciding satisfiability.

## Comparing the four methods

[The pilot](span_pilot.json) found a small overall gain. All four builds occupied each position equally often. Its second block repeated immediate predecessors and missed others. The receipt retains the measurements and source reconstruction. A [second panel](span_bench.json) uses new seeds. Each of its two four-order blocks balances both position and every ordered pair of neighbors. [Replay](span_frontier.py) checks both conditions, rejects repeated inputs and verifies the original pilot source digest.

All four methods ran eight times on each of ten formulas, giving 320 complete calls on the second panel. Each input had 33,282 clauses and 16,641 variables except the random case at 20,256 variables. Times are medians in ms. T uses the original separate tables, C the checked single bank, P the first packed compiler, and S the new compiler. The ratios are medians of paired verified times. Numbers after UNKNOWN are violations.

| Family | T | C | P | S | P / S | C / S | Outcome |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Regular | 1,014.0 | 1,180.5 | 768.9 | 763.5 | 1.006× | 1.547× | UNKNOWN 10 |
| Random | 1,026.8 | 1,190.5 | 775.5 | 769.0 | 1.007× | 1.553× | SAT |
| 8 groups | 982.8 | 1,031.2 | 783.5 | 787.0 | 0.992× | 1.319× | UNKNOWN 10 |
| 32 groups | 903.9 | 898.7 | 781.7 | 774.0 | 1.009× | 1.169× | SAT |
| 48 groups | 843.5 | 847.6 | 859.7 | 755.1 | 1.138× | 1.120× | SAT |
| 64 groups | 830.6 | 821.7 | 836.3 | 751.9 | 1.118× | 1.093× | UNKNOWN 10 |
| 96 groups | 796.3 | 767.9 | 790.1 | 723.6 | 1.090× | 1.062× | UNKNOWN 11 |
| 128 groups | 782.9 | 738.5 | 753.3 | 706.8 | 1.065× | 1.040× | SAT |
| 256 groups | 735.9 | 645.5 | 667.2 | 675.4 | 0.988× | 0.956× | UNKNOWN 9 |
| 512 groups | 655.7 | 576.5 | 566.8 | 566.4 | 1.003× | 1.022× | UNKNOWN 16 |

All 320 replies matched the other solvers byte for byte on the same input and passed the independent public checks. Median totals for T, C, P and S were 8.608, 8.705, 7.587 and 7.292 s. The paired ratios for S over T, C and P were 1.1824×, 1.1935× and 1.0407×. All eight totals beat all three controls. Ratios against P ranged from 1.0355× to 1.0445×. The five cases that previously fell back for space improved by 1.0816× over P in aggregate. Individual performance still depends on how many isolated pairs survive. At 256 groups there were just 10,741 isolated pairs out of 468,120 coordinates, and even a fitting program lost to C. At 512 groups the original cache suffices.

The clock covers prepared packet to verified answer including setup, checks, planning, every solver stage, both physical tapes and extensions, fault recovery checks, serialization and the public verifier. The callback-only ratios were 1.1857×, 1.1973× and 1.0414×. Formula generation, cross-comparison, research traces and reusable bank allocation are separate. T, C, P and S took 0.559, 0.620, 0.871 and 0.874 s to build. The benchmark process peaked at 507,316 KiB including the Python and LLVM runtimes, host images, buffers and copies. These are separate same-input comparisons. Multiplying ratios across different panels would be incorrect.

## How the storage changes

Each array has `L = 1,099,846` 32-bit words. The old plan holds all active columns and states at the start of the first array, followed by an unused gap. [The new plan](span24.h) starts the packed byte stream at offset `4U` in the complete storage object, immediately after the `U` active entries. Compile-time assertions check the offsets and adjacency. Byte accesses use the whole object's representation. They need no typed word access spanning the two array members.

Write `E` for surviving directed updates, `P` for isolated pairs, `I = E − P` instructions and `H = U − 2P` ordinary outputs. The old short format required `3I + 2H ≤ 4L`. The new condition is `3I + 2H ≤ 4(2L − U)`. In the original 48-group example the left side is 4,518,107 bytes. The right side grew from 4,399,384 to 5,132,332. The active prefix stays readable. A temporary uncompressed row starts at high-array word `max(0, ceil(3I_so_far/4) − (L − U))`. The implementation checks the row end before emission. Each input word yields at most three output bytes, so a write cannot overtake a future unread word. The ordinal, sign, role and termination bits still reconstruct the original instruction checked during execution.

The [legacy reservation](COMPACT.md#space-ledger) is unchanged. This method reuses space in a 9,715,496-byte solver inside a 9,715,680-byte bank. The two 32-bit translation units still have 10,856,230 bytes of static arrays including the stage snapshot. Code, other modules, alignment, a four-byte address, two 16,384-byte physical tapes, the packet and the 262,144-byte stack reservation remain additional. The two high tails are clean space. The linked size and full stack high water remain unmeasured.

## A sufficient bound for every eligible short program

A [separate variant](bound19.h) uses one output byte per ordinary coordinate plus an escape table already reserved for earlier phases. It admits a stronger storage guarantee. The hypotheses are fixed signed triples, `m ≤ 33,282`, `E ≤ 1,500,000`, one common nonzero coefficient magnitude, distinct coordinates per sorted row at most 4,096, and each coordinate's directed degree at most 29. The result concerns storage conditional on these checks. It leaves other shapes on their previous paths.

**Counting isolated pairs.** Every surviving clause pair gives six directed contributions. Four cross between the two clauses. There are at most `3m` distinct noncrossing destinations. Count a crossed endpoint as clean for this argument when it occurs only once and has no internal contribution. Among `2E/3` crossed endpoints let `W` count distinct coordinates that appear only in crossed contributions. Then `W ≥ U − 3m`. At a coordinate with `k ≥ 2` crossed occurrences and no internal contribution, at most `2(k−1)` endpoints are lost. At a coordinate with internal contributions, charge every crossed endpoint to its own occurrence. At most `2(2E/3 − W)` endpoints are lost in total. The crossed endpoints are paired by symmetry. Each lost endpoint can spoil at most one pair. Thus

```text
P ≥ max(0, E/3 − 2(2E/3 + 3m − U)) = max(0, 2U − E − 6m).
```

**Byte bound.** The packed program, state and ordinary outputs require `4U + 3I + H = 3E + 5U − 5P` bytes. Substituting the lower bound on `P` yields a function increasing up to `U = E/2 + 3m` and decreasing afterwards. Its maximum is `11E/2 + 15m ≤ 8,749,230` bytes, leaving at least **49,538 bytes** out of `8L`. The state and instructions alone use at most `5E + 12m ≤ 7,899,384` bytes by the same argument. The maximum temporary row is `4 × 4096 × 29 = 475,136` bytes. Even after rounding the prefix up by three bytes and starting no earlier than the high array, that row fits. The escape records below occupy another existing area of the bank.

**Why one byte is enough.** Signed normalized values in [−131072, 131072] fit in 19 bits. Eleven bits remain in the state word after the two role bits. Those eleven high bits and one low byte store a signed 19-bit raw value. The marker −262144 sends that value and all out-of-range values to a sequential list of verified index and signed word pairs. The 2,048 slots of the inverse program are free while this compiled plan runs. Their 16,384 bytes count toward the bank. After the raw pass the normalization pass reads the list in the same order, checking indices, range and exact consumption.

The initial signed magnitude is at most 1,024, so the first raw magnitude is at most `29 × 85 × 1024 / 32 = 78,880`. In later rounds, let `R = floor(‖y‖₂ / 2^h)` where `h` is the normalization shift. A zero vector stays zero. Otherwise `R ≥ 1`. The integer reciprocal scales by at most `65536 / R`. With `h = 0` the normalized vector has norm below `2 × 65536 + √U` after final per-coordinate rounding. With `h > 0` we have `R ≥ 32768`, and the first shift adds at most `√U` to the shifted norm. The final norm is below `65536(1 + (1 + √U)/32768) + √U`. Both are below 133,000.

The symmetric matrix has absolute row and column sums at most `29 × 85 / 32`. Its Euclidean operator norm is bounded by the geometric mean of these maxima. Rounding each directed term contributes at most 29 per coordinate. Since `√U < 1049` the next raw vector has norm below `29(85 × 133000 / 32 + 1049)`. Each escape contributes at least `262144²` to its squared norm. At most **1,536 escapes** can occur. This is a finite proof for the stated kernel bounds. It neither changes the static bank reservation nor supplies a general clean-space lower bound.

[The one-byte experiment](bound19.json) exercised all 524,288 signed 19-bit source values and all 33,554,432 signed 25-bit raw values separately. Tests cover an exactly full escape table, a further insertion, an invalid index, a missing entry and an extra read. Five traces include the small high-magnitude control and regular groups of 8, 48, 96 and 256. On the seven packed cases of the measured panel, four paired orders produced matching frames. The ordinary output suffix shrank by 174,951 to 538,521 bytes. The median timing ratio was 1.0024×, with one batch below parity. The study counts the full inverse area, keeps the same compiled array sizes and provides no compelling speed evidence. This variant stays separate from the runner and the 56-case guest plan.

## Tests and replay

* [Boundary tests](span_boundary.h) check all 1,099,847 possible live prefix lengths, including zero and the maximum. They verify round trips across the boundary, adjacent sentinel bytes, the tight command and output limits, and five staging positions per prefix. The three alignments occurred 366,616, 366,616 and 366,615 times.
* [Host checks](check_span24.json) alternate 56 answers with legacy calls at one bank address. The legacy set cycles after 39 jobs. The previous 257 capacity cases, two over-limit controls, 94 malformed legacy requests, 16 invalid OP63 inputs and 22 altered answers remain covered. The 38 injected faults include nine new cases for address boundaries, output lengths and command counts. All 38 refused with both physical tapes restored. The independent numerical traces cover all three instruction alignments through twelve product rounds and both 24-step searches. The host check peaked at 567,928 KiB. A finite fault campaign cannot establish universal detection.
* [The 32-bit preflight](span_guest_plan.json) pins the checked build for 56 OP63 frames alongside 222 original cases, 15 guarded cases, 21 paired legacy calls, 94 malformed legacy requests, 18 OP63 refusals and two nested refusals. The earlier [registry allowances](scale_archive.json) still apply. The largest reported registry frame is 32,808 bytes. A live replay is outstanding.

From the Lab root, use the same variables as above. The first command rederives the [frontier](span_frontier.json) from the pinned data. The second rebuilds and reruns the native controls, boundary checks, one-byte study, public demo and compiler preflight. Adding `--retime` also reruns the four-method timing panel. Replay checks deterministic data separately from timings and peak memory.

```bash
nice -n 15 ionice -c 3 "$py" -B -W error "$v/span_frontier.py"
nice -n 15 ionice -c 3 "$py" -B -W error "$v/span_frontier.py" --full
nice -n 15 ionice -c 3 "$py" -B -W error "$v/check_live_span.py" --preflight
```

The subsequent guest command is `"$py" -B -u -W error "$v/check_live_span.py" --live` with [managed disk-backed Scratch](README.md#reproduce-from-the-lab-root) and the original reduced-priority launcher. The native results do not imply guest throughput, universal restoration or a whole-system memory saving.

```text
FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: fit packed OP63 plans in the shared storage and verify their scoring
BRANCH_STATUS: OPEN
OFF_MOONSHOT: opt-in standalone solver
CARRIER: catalytic_tape
GEOMETRY: two 4096-word tapes, one serialized phase bank and charged high tails
TAPE-NATIVE LOOP: compare each reversible sum, verify closure and certify the witness
REPRO: nice -n 15 ionice -c 3 repository Python -B -W error v16/span_frontier.py --full
HARDWARE DEPENDENCY: GCC and libLLVM 21.1 on x86-64
```
