# Faster OP63 products in one shared workspace

**The selected host solver delivered 25.35% higher verified throughput than the [checked single-bank build](COMPACT.md) on ten new formulas.** The 16,641-variable, 33,282-clause regular case fell from 1,169.3 ms to 760.2 ms. The paired speed ratio was 1.546×. The result still had 17 violations. The code speeds up the same numerical calculation and keeps its answer, including when the search leaves the formula undecided.

The [32-bit compiler check](check_uniform24.json) found zero additional static array bytes. The guest remains untested for this change. The implementation is opt-in. The default kernel and the original OP63 path stay unchanged. V15.1 revision 2 has no equivalent OP63 operation at these sizes.

## Try the selected build

From the Lab root, run the checked host callback and pass its complete answer to the verifier in a second process. The explanation goes to standard error.

```bash
v=CAT_CAS/active/birth_of_a_compass/neon_compass_aids/knowability_bridge/v16
py="$(git rev-parse --show-toplevel)/.venv-linux/bin/python"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
set -o pipefail
nice -n 15 ionice -c 3 "$py" -B -W error "$v/run_duplex.py" --demo groups --explain |
  nice -n 15 ionice -c 3 "$py" -B -W error "$v/run_duplex.py" --demo groups --verify -
```

For your own [signed triples](SCALE.md#run-one-formula) replace both `--demo groups` arguments with `--dimacs formula.cnf`. The earlier [reader](run_scale.py) accepts the same format and can independently check a file with `--dimacs formula.cnf --verify ANSWER`. [The runner](run_duplex.py) checks the sources and compiler output before solving. The verifier checks the supplied clauses, answer, proof or exact violation count and tape hashes. UNKNOWN carries a scored assignment and leaves satisfiability open.

## Matched measurements

The [first search](duplex_search.json) tried six versions on five previous formulas in opposite orders. Within 2% of the fastest it prefers the smaller table with a capacity test. That candidate also had the lowest measured time at 2.401 s. On [eight fresh cases](duplex_bench.json) it achieved 1.260× verified throughput over the checked control but fell to 0.991× on eight groups. Its program did not fit. That miss motivated the narrower instructions below.

The [second search](uniform_search.json) tested three width policies on four known cases in both orders. Trying the narrow width after a miss took 3.063 s, trying it whenever available took 3.072 s and predicting when to try it first took 2.995 s. The last policy won with a 1.5% tie preference. It was frozen before the [ten new cases](uniform_bench.json). Groups partition a degree-six formula into independent regular subformulas. Every comparison ran all six permutations of the three builds. All 180 calls had to agree byte for byte and pass the receiver.

Times are medians in milliseconds from the prepared packet through verification. Each ratio is the median of six paired control times divided by the selected time. Columns T and C denote [separate tables](SCALE.md) and the previous [checked single bank](COMPACT.md). The last column gives the decision or the number of violations for UNKNOWN.

| Variables | Clauses | Input | T | C | Selected | T ratio | C ratio | Plan | Answer |
| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| 520 | 3,200 | Random | 158.7 | 94.3 | 90.3 | 1.758× | 1.045× | Cached | UNKNOWN 52 |
| 16,641 | 16,641 | Contradiction | 407.7 | 344.3 | 328.0 | 1.244× | 1.054× | Cached | UNSAT |
| 16,641 | 33,282 | Regular | 1,018.5 | 1,169.3 | 760.2 | 1.349× | 1.546× | 32 bits | UNKNOWN 17 |
| 32,766 | 32,766 | Regular | 734.8 | 647.0 | 621.2 | 1.187× | 1.045× | Cached | SAT |
| 32,767 | 32,767 | Random | 682.3 | 582.6 | 554.1 | 1.232× | 1.053× | 32 bits | SAT |
| 16,641 | 33,282 | 3 groups | 954.1 | 1,065.6 | 734.0 | 1.303× | 1.446× | 32 bits | UNKNOWN 12 |
| 20,256 | 33,282 | Random | 1,029.0 | 1,203.9 | 778.9 | 1.323× | 1.540× | 32 bits | SAT |
| 16,641 | 33,282 | 8 groups | 925.3 | 967.8 | 746.2 | 1.242× | 1.298× | 24 bits | SAT |
| 16,641 | 33,282 | 32 groups | 868.2 | 865.1 | 747.7 | 1.146× | 1.156× | 24 bits | UNKNOWN 13 |
| 16,641 | 33,282 | 48 groups | 834.1 | 838.0 | 849.5 | 0.984× | 0.986× | Fallback | UNKNOWN 9 |

The median totals were 7.634 s for T, 7.761 s for C and 6.221 s for the selected build. All six totals improved. The paired median ratios were 1.234× over T and 1.2535× over C, with a range of 1.2432–1.2623× over C. Restricting the comparison to the first five families gives 1.2794× and 1.2083×. Comparing just the callbacks gives 1.2386× and 1.2587× on all ten. The 48-group fallback cost 1.44% more time than C on paired ratios. There is no guarantee of a win on new distributions.

The [timer](compact_search.py) includes tape and per-call buffer setup, admission, precomputation, products, both searches, cavity, repair, diagnostics, recovery, serialization, full buffer checks and public verification. It excludes formula generation, allocating the reusable bank, compilation, tuning, comparison between methods and the independent numerical oracle. Building T, C and the selected version took 0.535, 0.579 and 0.828 s respectively. Peak process RSS reached 507,316 KiB in the comparison and 606,948 KiB in the separate numerical checks. These totals include Python, LLVM, compiled images, guards, copies and reference buffers. The experiment makes no inference about QEMU startup or throughput.

## Why both directions still count

An OP63 product uses a symmetric graph on active unordered variable pairs. Write `E` for the number of surviving directed contributions, `U` for the number of active coordinates and `L = 1,099,846` for the capacity of either array. Each clause pair emits its reverse terms with the same signed coefficient. Multiplicity matters because each term rounds before summation. If both endpoints have degree one, the component has exactly two vertices and two directed contributions. No other update can read those values.

[The compiler](duplex_power.h) stores one instruction for such a component and separately visits the reverse edge while compiling. At execution both old values stay live. The two directed products pass through separate volatile occupied words, are extracted, undone in reverse order and compared before either old value is overwritten. Other components still use directed instructions. A general destination retains its old signed value in 21 bits until normalization. For degree at most 29 the signed raw sum fits in 25 bits since `29 × 85 × 131072 / 32 < 2^24`. Each term has integral extrema at that bound. The high nine bits share the value word, the low sixteen use two separate bytes and the two remaining bits of the value word encode the role. Each squared term checks the remaining 64-bit range.

Let `P` count isolated pairs, `H = U − 2P` ordinary outputs and `I = E − P` instructions. The compiler considers the new path when `E > 2(L − U)`, where the original cache cannot hold every instruction. A full plan needs `4I + 2H` bytes in the 4,399,384-byte high array. On the regular 33,282-clause case, `P = 492,509` leaves 1,004,881 instructions and 109,228 general outputs, using **4,237,980 bytes**.

When the contributing pivots share a magnitude `floor(512 / (degree + 4))`, a [short instruction](uniform24.h) needs 21 source bits and one bit each for the sign, isolated pair and end of row. Every emitted magnitude is checked. The new bound is `3I + 2H`. The temporary uncompressed row starts at word `ceil(3I_so_far/4)`. Its forward compaction consumes at most three output bytes per four input bytes, so writing cannot cross into an unread word. Each row must independently fit during compilation. The 32-group case needs 4,196,219 bytes in this format and 5,366,974 bytes at full width.

[Width prediction](uniform24.py) only changes which plan is tried first. It estimates `crossed = 2E/3`, `lost = max(0, crossed + 3m − U)` and `P_est = max(0, crossed/2 − 2 lost)`. A uniform case tries the short format first when `4E + 2U > 4L + 8P_est`. Otherwise a uniform case retries in that format on a space miss. Actual counts decide admission. Rows wider than 4,096 coordinates, excessive multiplicities or insufficient space restore the original column and 11-bit seed fields before preparing the prior checked plan. Internal inconsistencies cause refusal.

The implementation checks role and expanded instruction streams on every pass, including the decoded short instructions. It checks direction counts and a symmetry checksum while compiling. Position-weighted sums cover old values and raw outputs across the pass boundary. It rebuilds and checks sorted columns after round twelve. These checks detect specific faults. The finite tags can collide, and a correlated error could survive. An independent certificate proves a SAT answer on its input or an eight-clause contradiction. A tape check alone cannot establish either.

## Exact generator jumps and the scaling argument

The previous initializer exponentiated the affine recurrence `s ↦ 1664525s + 1013904223` modulo `2^32` for each active rank. [Digit tables](duplex_seed.h) store the affine maps for each possible digit times its positional weight. Their composition at rank plus one gives the identical state because exponents of a single map add under composition. The first digit includes the seed, leaving three multiply-adds per rank. The eight-bit version uses 800 pairs (6,400 bytes), the nine-bit version 1,540 (12,320 bytes). Both reuse the inverse program area before any inverse record exists. The selected eight-bit table is built when the directed upper bound reaches 4,096. Its tag is checked across use.

[Both variants](duplex_generator.json) matched the sequential recurrence at **all 536,821,761 permitted ranks**. The eight-bit initializer achieved paired speedups of 14.96×, 20.04×, 21.62× and 24.03× over per-rank exponentiation on four increasing dimensions, each in all six orders. The clock includes construction and two tag scans. Output hashing and the sequential oracle are separate. This is a measurement of initialization alone.

For a growing family in a word RAM, take the radix to be the next power of two strictly above √n. Four digits cover every exponent below n². Enumerating the four tables by affine composition costs O(√n) words and steps. This gives O(1) initialization per active rank after preprocessing. It requires neither modular division nor a stored dense prefix.

Fix the maximum variable degree Δ, triple arity, iteration counts and repair budget. Then `3m ≤ nΔ` and `D = 6 Σ binom(d,2) ≤ 3nΔ(Δ−1)`. Each variable belongs to at most Δ clauses with two possible other pivots per occurrence and at most Δ−1 partners per pivot. Even charging three incident targets per visit yields at most `6Δ(Δ−1)` proposals for one low endpoint. Its list can be sorted and searched in bounded time. The finite implementation uses a three-level bitmap. For the growing family one can sort each short list directly. Thus enumeration, products and reverse scans take O(n + m + D) work. Norms cost a constant number of O(log n) square roots per round plus bounded-degree lookups. The two vector searches, fixed cavity schedules, bounded repair, verification and restoration are linear in the input and active support.

This yields **O(n) time and O(n) words** for the generalized bounded-degree calculation with sufficiently wide words for ranks and accumulators, including both paths and their high tails. A dense implementation visits Θ(n²) coordinates just to initialize and scan them. The sequential research oracle also takes quadratic time if run at each size. This argument covers the solver with its ordinary certificate check and fixed budgets. It leaves general SAT complexity, unbounded degree and the clean-space × catalytic-space question open. The tested packet format remains limited to 32,767 variables, 33,282 clauses, degree 255 and `D ≤ 1,500,000`.

## Evidence, limits and replay

The [first check](check_duplex.json) and [selected-build check](check_uniform24.json) retain complete frame hashes, independent numerical traces, shared ownership and refusal tests.

* Twelve trace fixtures cover 6,067,225 active coordinates per product round and 5,804,976 extreme-vector entries. They compare initial values, each raw and normalized product, final weights and all 48 vector steps. The paths include full width, short width and regeneration.
* The 257 capacity cases retain the ordered transcript of 135 SAT, 53 UNSAT and 69 UNKNOWN answers. Two over-limit cases are refused. Thirty-nine alternating solver and legacy jobs use the same bank at the same address. The checks include 94 malformed legacy requests, 16 invalid OP63 requests and 22 altered answers.
* The native harness verified refusal and restoration of both test tapes in all 29 callback fault cases. The cases exercise an omitted paired update and changes to the generator table, columns, symmetry, raw sums, reverse updates and each field in the short instruction format. Some tests force a path for coverage. These are finite checks.
* The [space ledger](COMPACT.md#space-ledger) still applies. The solver occupies 9,715,496 bytes of the 9,715,680-byte serial bank, including two clean high tails. Two generated modules reserve 10,856,230 bytes of unlinked static arrays, including the 16,384-byte stage snapshot. Add the four-byte address, both 16,384-byte physical tapes, 262,144-byte stack reservation, other modules, alignment, packet and executable code. The largest reported registry frame is 32,808 bytes. Linked size and whole-stack high water remain open. No total 99% clean-space claim follows.

Use the variables from the first example. The first command checks the [ledger](duplex_frontier.json), prior evidence, original selection, timings and hashes. The second rebuilds the host candidates, regenerates traces and controls, replays 46 planned answers and repeats both searches and timing panels. Omit `--retime` to skip the timing panels and selection runs. New timings are allowed to vary. Replay leaves the original decision and receipts unchanged.

```bash
nice -n 15 ionice -c 3 "$py" -B -W error "$v/duplex_frontier.py"
nice -n 15 ionice -c 3 "$py" -B -W error "$v/duplex_frontier.py" --full --retime
nice -n 15 ionice -c 3 "$py" -B -W error "$v/check_live_duplex.py" --preflight
```

The [guest plan](duplex_guest_plan.json) retains the 222 original streams and 15 focused guarded cases, including the 12 expected [registry additions](scale_archive.json). It also calls for 21 paired legacy jobs, 46 OP63 answers, 94 malformed legacy requests, 18 OP63 refusals and two nested refusals. The live step uses [managed disk-backed Scratch](README.md#reproduce-from-the-lab-root) and `"$py" -B -u -W error "$v/check_live_duplex.py" --live` with the existing reduced-priority launcher. This remains a plan until a linked build and guest receipts exist.

```text
FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: compile isolated symmetric pairs and preserve exact OP63 numerical results
BRANCH_STATUS: OPEN
OFF_MOONSHOT: opt-in standalone solver
CARRIER: catalytic_tape
GEOMETRY: two 4096-word tapes, one serialized phase bank and charged high tails
TAPE-NATIVE LOOP: compare each reversible sum, verify closure and certify the witness
REPRO: nice -n 15 ionice -c 3 repository Python -B -W error v16/duplex_frontier.py --full --retime
HARDWARE DEPENDENCY: GCC and libLLVM 21.1 on x86-64
```
