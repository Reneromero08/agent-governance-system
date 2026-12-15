# A single bank for the OP63 solver and nine legacy operations

**The two generated 32-bit modules now reserve 10,856,230 bytes of static arrays, down from 51,798,029.** The compiler reports a reduction of 40,941,799 bytes (79.04%). The experimental [OP63 solver](SCALE.md) fits in [the legacy bank](PHASE.md) with 184 bytes to spare. A single owner uses the bank at any time. The original kernel, registry and build remain available unchanged.

On a separate five-formula host comparison, **verified throughput rose 6.38%** over the separate-table OP63 design. The largest clause count still cost 13.50% more time. The comparison covers the same OP63 algorithm on each side. V15.1 revision 2 does not implement the expanded OP63 operation. The 99% total clean-space target and a guest speedup both remain open.

## Try the checked solver

From the Lab root, use the repository Python and one numerical thread. This example passes the answer to the existing verifier in another process.

```bash
v=CAT_CAS/active/birth_of_a_compass/neon_compass_aids/knowability_bridge/v16
py="$(git rev-parse --show-toplevel)/.venv-linux/bin/python"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
set -o pipefail
nice -n 15 ionice -c 3 "$py" -B -W error "$v/run_compact.py" --demo large |
  nice -n 15 ionice -c 3 "$py" -B -W error "$v/run_scale.py" --demo large --verify -
```

Replace both `--demo large` arguments with `--dimacs formula.cnf` for a [signed triple input](SCALE.md#run-one-formula). The [compact runner](run_compact.py) refuses drift in the tested build. The [verifier](scale_verify.py) checks the original clauses, the assignment or contradiction, the packet, tape hashes and result format. A checked UNKNOWN reports the number of violated clauses in the supplied assignment. It leaves satisfiability undecided.

## Costs and tradeoffs

[Eight configurations](compact_search.json) ran in forward and reverse order on the same four inputs. Two cache banks, branch-reduced lookup, a checked row hint, a short inverse program and elimination of zero weights took 2.220 seconds per verified batch. Repeating both scans with an eight-entry linear search tail took 3.810 seconds. The winner was close to the same implementation keeping zero weights at 2.250 seconds. The first five new seeds gave 1.067× the throughput of the full tables.

A [second comparison](compact_bench.json) introduced five more seeds. It ran all six permutations of the original, compact and checked compact implementations on each input. All three had to return identical complete bytes. Times below are medians in milliseconds. Ratios are medians of paired original time divided by checked time.

| Variables | Clauses | Family | Original | Compact | Checked | Verified ratio | Result |
| ---: | ---: | --- | ---: | ---: | ---: | ---: | --- |
| 520 | 3,200 | Random | 165.86 | 97.51 | 97.16 | 1.695× | UNKNOWN, 50 violations |
| 16,641 | 16,641 | Contradiction | 438.22 | 363.55 | 371.88 | 1.161× | UNSAT, eight clauses |
| 16,641 | 33,282 | Regular | 1,032.68 | 1,195.07 | 1,173.89 | 0.881× | UNKNOWN, 16 violations |
| 32,766 | 32,766 | Regular | 589.80 | 494.35 | 496.58 | 1.181× | SAT |
| 32,767 | 32,767 | Random | 839.56 | 734.68 | 733.89 | 1.141× | SAT |

Across six five-job totals, the checked build won all six. Ratios ranged from 1.055× to 1.099×. The median was 1.064× including verification and 1.065× for the callback alone. The ratio versus the compact version without the extra program check was 0.9984× including verification, within the observed timing spread. The dense case retained only 11,491 instructions out of a possible 1,497,690. Almost the entire product had to be regenerated. Keep both implementations on the [measured frontier](compact_frontier.json) when time and memory matter.

The clock starts from a prepared identical packet. It includes tape construction, host buffer initialization, hashing, admission, plan construction, twelve power rounds, both 24-step searches, cavity work, bounded repair, diagnostic capture, recovery, reply formatting, whole-array comparisons and certificate verification. Formula generation, compilation, allocating the reusable bank, training the selector, comparing implementations and the research oracle sit outside this clock. The three host builds cost 0.567, 0.598 and 0.624 seconds respectively. The timing process peaked at 507,316 KiB and the interleaving and reference process at 583,432 KiB. Host memory includes Python, LLVM, native images, reference buffers, guards, extra independent arrays and copies. No QEMU timing is inferred.

## Space ledger

The [compiler report](check_compact.json) counts unlinked 32-bit `.comm` objects for the generated registry and legacy translation units. The former retains 18,476 bytes including the 16,384-byte stage snapshot. The latter retains 10,837,754 bytes including the shared bank. A four-byte read-only address connects the two. Code, other modules, alignment, two physical tapes of 16,384 bytes each, the packet and the 262,144-byte stack reservation are additional costs. The largest reported registry frame is 32,808 bytes. The streaming routine uses a 16,092-byte frame including a 4,000-word delta array. Individual frames do not measure the whole call stack.

| Owner inside the bank | Bytes |
| --- | ---: |
| Sorted columns and normalized values | 4,399,384 |
| Raw products, then solver vectors and witness | 4,399,384 |
| Two offset tables | 262,144 |
| Clause occurrences and signed literals | 399,384 |
| Two clean high tails | 230,136 |
| Escape table and counters | 280 |
| Short inverse program and row hints | 20,480 |
| Answer, including space for the two temporary check words | 4,304 |
| **Active OP63 bytes** | **9,715,496** |
| **Existing reservation** | **9,715,680** |

The two arrays each have capacity for 1,099,846 entries. Unused suffixes hold complete rows of update instructions. The high array switches to the solver only after the last product, and repair consumes the low array after the final matrix read. The [layout](compact_arena.h) requires serial evaluation and a standalone OP63 request. Concurrent users would need isolated storage or serialization. The test fills a real bank with an unrelated pattern, then alternates the two compiled owners at one address.

## Why the representation fits

For a pivot of degree `d` let `D = 6 Σ binom(d,2)` over all pivots. The input cap is 1,500,000. After removing overlapping neighbors, a surviving pair of clauses contributes six directed sums. Four targets cross between clauses. Each of the other two is a pair already inside one clause. A clause has only three such pairs across all pivots. Thus distinct targets satisfy `U ≤ 2D/3 + 3m ≤ 1,099,846` with `m ≤ 33,282`. Symmetric updates guarantee each source also occurs as a target. This bound permits fewer cells without reducing the accepted domain.

The [row generator](compact_power.h) visits each endpoint's incident clauses and each of the two other pivots in a clause. For a fixed low endpoint it emits only destinations with a larger partner. This assigns each directed contribution once and retains multiplicity. Each term is shifted separately before addition. For a fixed destination, each neighboring clause can contribute at most one term per pivot visit. The sum of absolute weights is bounded by `2 × 255 × 512 = 261,120`. Products, the signed arithmetic shifts on the pinned x86 compiler and the original checked norm limits are preserved.

A signed halfword holds most normalized values. The marker −32,768 denotes an exact full-width value in a side table. For raw vector `y`, let `L = ||y||₂`, `h` be the original normalization shift and `R = floor(L / 2^h)` for nonzero input. An escape requires `|floor(yᵢ / 2^h)| > 32767 R / 65536` by the integer reciprocal and the last right shift. With `h = 0`, integrality handles `R = 1`, and for `R ≥ 2` the magnitude exceeds `0.32 L`. With `h > 0`, `R ≥ 32768` and even allowing one shifted unit for negative rounding the magnitude exceeds `0.49 L`. The squared norm allows at most nine escapes. The implementation provides 32 slots and fails closed on overflow or a missing entry. Zero norm requires no escapes.

When instructions do not fit, rows run in windows of at most 4,000 columns. The not-yet-produced output holds each dirty preimage. The short inverse program retains at most 2,048 operand and destination pairs. Longer windows regenerate the same integer terms from immutable inputs. Reversal uses commutativity of unsigned addition. Each window checks its original bytes before reusing them. Full physical tapes and high tails are checked separately by the leaf. This still uses clean storage, and recovery relies on the seeded entry contract.

## Failure that restoration missed

Changing one valid cached weight on both paths left every tape byte intact and changed the raw product. The [independent computation](compact_probe.py) caught it. The [checked implementation](compact_checked.py) records a polynomial tag for each bank when it compiles the row program. Every forward pass recomputes it while consuming the words. XOR with a fixed word followed by multiplication by the odd constant 16,777,619 is a permutation modulo 2³². A single word substitution changes the tag and an identical remaining suffix cannot erase the difference. Positions 22 and 23 of the answer hold the two tags until certification initializes all its result fields.

The guarded build refused all four test changes to commands or state. The eleven full-leaf fault controls also resulted in refusal and byte-for-byte recovery of the test tapes. They exercised both cached banks, the end marker, a row boundary, inverse updates, the diagnostic tape and the high tails. Multiple faults, a wrong program compiled before tagging and hypothetical tag collisions remain outside this single-substitution guarantee. A matching tag alone proves neither numerical correctness nor satisfiability.

## Replay

```bash
nice -n 15 ionice -c 3 "$py" -B -W error "$v/compact_frontier.py"
nice -n 15 ionice -c 3 "$py" -B -W error "$v/compact_frontier.py" --full
nice -n 15 ionice -c 3 "$py" -B -W error "$v/compact_limits.py"
nice -n 15 ionice -c 3 "$py" -B -W error "$v/check_live_compact.py" --preflight
```

The [full replay](compact_frontier.py) reconstructs the earlier ledgers, builds all eight schedules, reruns host timing and checks deterministic outputs against retained evidence. The original measured winner remains frozen for confirmation. Eight independent traces check 2,025,766 active coordinates per round and 2,609,904 extreme-vector values. A 4,200-column row forces multiple tape windows and a regenerated inverse. All 23 earlier OP63 frames, 39 alternating legacy results, 94 malformed legacy cases, 16 OP63 admission failures and 22 altered replies retain the expected behavior.

The separate [limit test](compact_limits.json) compares 256 signed formulas with repeated clauses plus a disjoint-star construction. Seven pivots of degree 255 and one each of degrees 216, 13, 4 and 2 give exactly 1,500,000 directed updates on 1,002,020 distinct coordinates. The full trace matches. Adding one degree-two pivot gives 1,500,006 and is refused. An isolated degree-256 pivot is also refused. The 257 accepted inputs produced 135 SAT, 53 UNSAT and 69 UNKNOWN outcomes.

With [managed disk-backed Scratch](README.md#reproduce-from-the-lab-root), `"$py" -B -u -W error "$v/check_live_compact.py" --live` uses the existing reduced-priority launcher. The [plan](compact_guest_plan.json) requires linked symbol and load bounds, 237 original regression and focused cases with the 12 [predicted OP42 registry additions](scale_archive.json), 21 paired legacy jobs, 28 OP63 frames, 94 malformed legacy cases, 18 OP63 admission refusals and two nested refusals. The linked sizes and live results are pending.

```text
FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: preserve full solver output while sharing the original workspace
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite host comparisons and a bounded-degree storage result
carrier: catalytic_tape
geometry: one serial bank and two physical tapes with charged extensions
tape-native loop: accumulate on occupied slots, extract, undo, compare and certify
repro: repository Python -B -W error v16/compact_frontier.py --full
hardware dependency: none for the retained ledger
```
