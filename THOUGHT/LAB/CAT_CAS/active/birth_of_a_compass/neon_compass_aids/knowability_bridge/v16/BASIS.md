# A checked witness when refinement skips every proposal

OP22, OP24 and the adaptive low-steering path of OP29 can return **2,768 violations for a witness with exactly 346**. The [guarded V16 build](basis_guard.py) preserves the best scored raw proposal in the existing clean witness buffer. It checks the answer from the immutable clause bytes before any bus update, capsule seal or successful reply. The [native runner](run_basis.py) also counts violations independently in Python. A positive residual is **UNKNOWN**. It does not prove unsatisfiability.

These are opt-in candidates. The historical V15.1 files, guarded OP57 image, default build, ABI and 222-boot reference remain unchanged. The new 32-bit compiler preflight passed. Both linked guest replays remain pending.

## Reproduce the failure and check an answer

From the Lab root with the repository Python and the existing x86-64 GCC and LLVM 21.1 tools, the first pipeline solves the 346-cube example, passes the result to a separate process and prints that process's recount. The final example accepts DIMACS on standard input. Each clause must have three literals with distinct variables. The limits are 3–520 variables and 0–3,200 clauses.

```bash
v=CAT_CAS/active/birth_of_a_compass/neon_compass_aids/knowability_bridge/v16
py="$(git rev-parse --show-toplevel)/.venv-linux/bin/python"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
set -o pipefail
nice -n 15 ionice -c 3 "$py" -B -W error "$v/run_basis.py" --demo cutoff |
  nice -n 15 ionice -c 3 "$py" -B -W error "$v/run_basis.py" --demo cutoff --verify -
printf '%s\n' 'p cnf 4 2' '1 -2 3 0' '4 1 -3 0' |
  nice -n 15 ionice -c 3 "$py" -B -W error "$v/run_basis.py" --op 40 --small --dimacs -
```

Choose `--op 22` (default), `24`, `29` or `40`. The OP29 cutoff demo enables adaptive steering with no live bus. OP40 uses a canonical genesis capsule and the higher cutoff. `--small` selects prefix coding. `--verify FILE` checks a previously saved result with the same input, including packet and tape bindings, assignment, score and any genesis-derived capsule. It cannot authenticate the machine on which the computation ran or prove each intermediate numerical operation. The [receiver controls](basis_answers.json) cover twelve jobs and 144 field, framing and wrong-input rejections.

### Why the old answer was wrong

For any three distinct variables, enumerate all eight sign patterns. Exactly one resulting clause is false under every assignment. Concatenating 346 such groups gives 2,768 clauses and forces a count of 346. No numerical solver assumption enters this proof.

The frozen leaf starts with `best_final = m` and an all-positive assignment. Its raw cutoff can skip every refinement. In that case `m` reaches the reply even when the assignment violates fewer clauses. The general packet and tape checks can pass. The [independent recount](check_live_ritz.py) rejects that result. The [control panel](check_basis.json) binds every packet, both assignments, both scores, diagnostic and primary digests, and the eight logical bus values where applicable.

| Path | Old report | Actual old witness | New report and recount |
| --- | ---: | ---: | ---: |
| OP22, OP24, adaptive OP29 without bus | 2,768 each | 346 each | 346 each |
| OP22 with steering | 3,200 | 400 | 400 |
| OP24, steering level 0 | 3,006 | 376 | 372 |
| OP24, steering level 2 | 3,033 | 381 | 372 |
| Adaptive OP29, steering level 0 | 3,030 | 376 | 369 |

The [generator and assertions](check_basis.py) also test OP22 and OP24 at exactly 345, the higher-cutoff OP29 and OP40 paths, and upgraded OP29. All five controls keep their original bytes. The data establish the fault for the 345 cutoff. They do not establish a failure of the 410 cutoff. Both branches now have the same safety check.

The corrected sentinel is `m+1`. Until a real refinement succeeds in producing a score, each strictly better raw candidate saves the signs used by that specific scoring path. One path orients a vector in place. The other orients the soft signs, which change at the next candidate. Once a refinement has a score, subsequent raw proposals cannot overwrite its witness. If every attempt was skipped, `raw_fallback=true`, `after_bethe_unsat=null` and `final_unsat=k2_best_raw_unsat`. The diagnostic run starts from the retained signs to avoid reading stale state. This changes those erroneous replies and can change their diagnostic tape. The primary work region must still be restored. The existing field in bus slot seven carries only the low eight bits of the residual and the cycle count. Consult the full reply for the exact count.

## What the smaller basis costs

[Seven schedules and two encodings](basis_search.json) competed with the [previous shared bank](PHASE.md). On five training jobs the median verified totals were 5.189 seconds for the previous bank, 5.349 for the bitmap with sparse corrections and 5.720 for prefix coding. The selector chooses the fastest in each family and pays for the larger bank only for a reduction of at least 5% against the smaller one. On [eight unseen jobs](basis_confirm.json) before the extra guards, their verified rates were 0.9812× and 0.9285× revision 2 respectively.

[Seven further jobs](basis_time.json) measured the protected variants and both references. The following totals are medians of four complete orders. Throughput uses the median paired ratio of reference time to variant time. Separate timings on different jobs cannot isolate the cost of adding the guards.

| Solver | Shared bank bytes | Legacy static bytes | Reduction vs revision 2 | Seconds | Verified rate |
| --- | ---: | ---: | ---: | ---: | ---: |
| Revision 2 | Separate arrays | 18,425,908 | 0% | 9.766 | 1.0000× |
| Previous shared bank | 9,715,680 | 10,837,754 | 41.18% | 9.748 | 1.0020× |
| Guarded bitmap | 6,334,296 | 7,456,370 | 59.53% | 9.940 | 0.9815× |
| Guarded prefix | 5,813,528 | 6,935,602 | 62.36% | 10.476 | 0.9320× |

The bitmap variant took **1.88% longer** overall. It slightly beat revision 2 on the two smaller cases and lost on all five compressed cases. At the maximum 520 variables and 3,200 clauses, its rate was 0.9173× and the prefix rate was 0.7656×. On the sparse 453-variable solved case prefix reached only 0.6083×. Keep the dense shared layout available when elapsed time matters. This experiment gives no asymptotic or whole-machine speed claim.

The order balances every position and every ordered predecessor pair. The verified clock includes admission, buffer initialization, the full numerical callback with in-memory serialization, red zones, primary closure, packet bindings, the Python clause recount and capsule verification. Callback and receiver times are recorded separately. Generation, compilation, keeping an extra full answer for inter-method byte comparison and the comparison itself are outside that clock. The [timing record](basis_time.json) reports setup and elapsed time. The native process high-water mark was 507,316 KiB, including the interpreter, imported dependencies, retained jobs and four compiled units. This does not include separate compiler processes. Each job keeps two 16,384-byte preimages, three guarded 16,448-byte arrays, packet and guarded copy, 96 binding bytes and an optional 32-byte bus base. Python also stores parsed data, comparisons and generated source. Guest startup, serial I/O and router recovery are absent from this clock.

The memory column sums the legacy translation unit's 32-bit `.comm` symbols. The [compiler plan](basis_guest_plan.json) keeps the other 1,122,074 bytes of legacy arrays identical across both variants. Registry symbols total 18,476 bytes including the 16,384-byte rollback snapshot. The 262,144-byte stack reservation and both 16,384-byte tapes remain. The largest single legacy frame estimate is 17,392 bytes. The projection frame is 4,640 bytes for bitmap or 4,632 bytes for prefix. A frame estimate does not bound a complete call chain. The reference linked BSS is 19,503,264 bytes. The new linked sizes, alignment changes and peak guest usage await measurement.

## Exact row storage

For `P=n(n-1)/2` up to 67,470, store signed halfwords. Above that threshold each of 36 rows has one byte per position and a side stream. All rows have a checked length and 32-bit checksum. The [layout](basis_store.h) has 29 permanent planes, eight permanent side streams, seven reusable planes plus a full decoded row sharing the matrix, and 28 temporary streams sharing the vector. It uses `29Pmax + 8S + 9Pmax + max(28S, 4Pmax)` bytes with `Pmax=134940`. Deflation can use eight full halfword rows at the bottom of the bank. The tree and permutation operations still share the bank serially.

* [Prefix](basis_codec.h) represents −126 through 125 directly. Four reserved codes identify the other values. The nearer ranges through 509 and down to −510 need one extra byte. More extreme values need two. Each stream charges `S=8+18248` bytes.
* Bitmap stores each low byte and 4,217 mask words. A set bit marks one extra high byte for a value outside −128 through 127. Each stream charges `S=8+4217×4+16640` bytes.
* [The faster loop](basis_pair.h) fuses the previous subtraction into the next dot product. When the low byte is insufficient it reverses the rounded low-byte product, subtracts the rounded full product and adjusts the dot by the actual signed change after 32-bit wrapping. Only then does it apply the current row's high-byte corrections. Both reorthogonalization passes and the final subtraction remain.

For nonzero exact input norm let `h` be the smallest nonnegative shift with `d=floor(norm / 2^h)≤65535`. The multiplier is `floor(16384×1024/d)`. An exception at threshold `a` has normalized value at least `a` or below `−a`. At zero shift it requires input magnitude at least `ceil(a d/16384)`. The squared norm is at most `(d+1)^2−1`. Maximizing the resulting count for all 65,535 divisors gives the first column below. At positive shift the signed shift changes magnitude by less than one from the scaled input. The count is bounded by `((d+1)/(a d/16384−1))²`, decreasing for `d≥32768`.

| Threshold | Zero shift | Positive shift |
| --- | ---: | ---: |
| 126 | 17,160 | 17,044 |
| 510 | 1,088 | 1,034 |
| 128 | 16,640 | 16,513 |

Prefix needs at most the sum of the first two maxima. Bitmap uses the last. Zero input needs no exceptions. The bound assumes the sum of squares did not wrap. Writes check capacity even outside that assumption. The [controls](basis_limits.json) enumerate all signed halfwords, test malformed streams, capacity boundaries and nine dimensions through 134,940, including partial tiles. Independent array calculations compare every projected and extracted coordinate and both passes of orthogonalization, including 16,279 low-word wraps in the reference calculations.

## Destructive projection and recovery

The projection reads a tile of 64 coordinates from all 36 directions before overwriting any of those coordinates. Eight raw projections occupy four byte planes each. Rank zero consumes planes 0, 29, 30 and 31 before the matrix can overwrite the high planes. Ranks 1–7 use planes 1–28 in order. Saving the normalized row at its rank cannot overwrite a later unread projection. After checking all original rows, the first eight checksum slots become available for the raw projections. Extraction rechecks the raw checksum and squared norm before recording the retained row. Checksums can collide. They are fault indicators, with no cryptographic guarantee.

A negative control flipped a low projection bit in the earlier version. The primary tape and public reply remained identical while the diagnostic tape changed. The checked version refused that change. The stage harness compiles the actual transaction body, completion counter and descriptor values with private host arrays. Only OP22, OP24, OP29 and OP40 now require explicit completion among the frozen leaves. The harness ran 58 fault cases per format, covering incorrect lengths, signs, norms and projections, missing and duplicate completion, writes outside the bus mask, work-area changes and a reserved-word change. In all 116 cases the dispatcher refused, restored all 4,096 primary words and matched a clean retry. A late failure can leave a tentative reply and a changed diagnostic tape. Consumers must verify the outer transaction before accepting a result. [Stage harness](basis_stage.py) · [Stage receipt](basis_stage.json)

## Replay the evidence

```bash
nice -n 15 ionice -c 3 "$py" -B -W error "$v/basis_frontier.py"
nice -n 15 ionice -c 3 "$py" -B -W error "$v/basis_frontier.py" --full
nice -n 15 ionice -c 3 "$py" -B -W error "$v/basis_frontier.py" --retime
```

The [ledger](basis_frontier.json) recomputes the scores, selection, timing ratios, capacity bounds, fixture digests, witness counts and workspace totals. `--full` also reruns the numerical controls, receiver, stage tests and 32-bit preflight. `--retime` runs all three panels again and checks their outputs independently of timing noise. It leaves the saved selection unchanged.

With a current managed disk-backed allocation set up as in the [Lab replay instructions](README.md#reproduce-from-the-lab-root), run `"$py" -B -u -W error "$v/check_live_basis.py" --live bitmap_patch` or `--live prefix`. Each [guest gate](check_live_basis.py) requires six image groups, 222 reference matches, 15 guarded OP57 cases, 21 prior pair comparisons, seven direct and two routed cutoff cases, 100 malformed packets, two nested refusals and linked sizes. No new guest result is claimed.

```text
FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: reduce space while preserving the witness, clean recovery and the two integer product paths
BRANCH_STATUS: OPEN
OFF_MOONSHOT: fixed-point workspace study with public solver readouts
CARRIER: catalytic_tape
GEOMETRY: two 4096-word tapes and a shared bank of 36 basis rows
TAPE-NATIVE LOOP: use the reconstructed vector for steering, uncompute and verify each primary word
REPRO: nice -n 15 ionice -c 3 repository Python -B -W error v16/basis_frontier.py --full
HARDWARE DEPENDENCY: Linux x86-64, GCC and libLLVM 21.1 for native checks
```
