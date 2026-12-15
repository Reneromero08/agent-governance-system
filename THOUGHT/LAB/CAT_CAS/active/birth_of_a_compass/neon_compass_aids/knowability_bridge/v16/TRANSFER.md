# Measured updates on occupied tape

The optional native runner covers OP4, OP11, OP14, OP22, OP24, OP29 and OP40. It changes how the solver updates its fields while preserving the earlier witness checks. The 32-bit compiler preflight retains the full 16,384-byte rollback image. The packed-prefix solver also passed the registered and supplemental guest checks with hybrid rollback. The other transfer layouts have native and compiler coverage. [Native runner](run_transfer.py) · [Witness checks](CAVITY.md) · [Compiler preflight](transfer_guest_plan.json) · [QEMU integration](#integration-in-qemu)

## What changed

The previous sweep retained two clean quantities, `H − T − S` and `S − H`. Their sum is `−T`, so the original tape word could be recovered at every variable. The [new loop](transfer.h) keeps the field and the difference between the message total and the field. For each incidence it takes a volatile sample, adds the new message minus the old one, reads the word back and uses the measured difference to advance the field. It latches any discrepancy. One transient word suffices for this operation. All three old messages and inputs are read before the updates, including repeated endpoints.

At the sweep boundary, `S_new = S_old − H_start + H_end`. The checked build compares this result with a second sum using the immutable literals and stored messages. Subtracting the final messages reverses the updates. The existing bit-flip diagnostic remains deliberately sensitive to the initial tape word.

[Substitution tests](check_transfer_steps.json) varied 165 tapes through seven sweeps of a five-variable case. The previous representation exposed all 5,775 tested initial words and yielded 164 different histories. Each new variant had one byte-identical history for the initialized solver workspace and error flag. The [trace test](check_transfer_steps.py) also compared 84 cases per schedule. This is limited evidence for the solver state. It excludes compiler spills, temporary samples, the global rollback copy and other modules.

## Time and space

The [first search](transfer_search.json) compared 12 combinations of split or fused updates, three clause representations and two message widths. The [second search](transfer_tune.json) compared code generation choices. Each round used four training cases and six held-out cases. The [complete panel](transfer_time.json) used 13 further packets, covering one full-size OP4, six hard K₂ cases and six early stops. Values are medians of paired ratios of summed verified times over six balanced orders, relative to revision 2.

| Method | All 13 | Hard K₂ | Early stops | OP4 | Solver arena |
| --- | ---: | ---: | ---: | ---: | ---: |
| Prior dense offsets | 1.576× | 1.610× | 0.929× | 1.717× | 32,976 B plus 40,960 B permanent |
| Dense cached | 1.484× | 1.511× | 0.933× | 1.658× | 73,936 B |
| Prefix cached | 1.500× | 1.528× | 0.935× | 1.665× | 73,936 B |
| Prefix direct | 1.310× | 1.327× | 0.923× | 1.426× | 32,976 B |
| Prefix packed | 1.129× | 1.136× | 0.920× | 1.205× | 29,904 B |

Prefix cached reached 95.3% of the prior dense throughput. All five alternatives lost to revision 2 on the early stops. Timings include admission, buffers, callbacks, diagnostics, packet checks and independent witness verification. Full cross-build byte comparisons, generation, compilation, command startup and guest routing are outside that timer. Peak host process RSS reached 543,600 KiB including multiple engines. See the [ledger](transfer_frontier.json) for the individual ratios and pins.

All three prefix layouts fit the existing 5,813,528-byte shared bank. They remove 40,960 permanent bytes and add one four-byte input pointer. Legacy mutable static storage totals 6,832,298 bytes versus 18,425,908 in revision 2. A smaller arena alone saves no additional bytes in that bank. The 327,680 read-only table bytes, two 16,384-byte tapes, registry, stack frames and host buffers are separate. The largest individual legacy frame in the prefix build is 17,392 bytes.

Bethe messages fit signed 14 bits with magnitude bounded by 6,508. Belief propagation has a known literal sign and magnitude bounded by 9,470. Four clauses therefore use 21 bytes for 12 codes. A [five-variable counterexample](check_transfer_steps.py) reaches 8,512 at zero-based step 23, slot 2. Storing only 13 magnitude bits would yield 320.

## Verification and recovery

All three routed variants refused the 147 native fault cases, restored the tape and passed clean retries. The cases include simulated incorrect reads whose effects cancel by the final check. Both selected implementations matched the earlier ordered digest over one million consecutive native calls, two million Bethe and belief propagation stages and twelve million occupied sweeps. The small adaptive workload checked the primary tape on every call and matched 139 independent samples. These counts describe native solver execution. [Routed checks](check_transfer.json) · [Chain receipt](transfer_chain.json)

### Separate bounded rollback prototype

The [codec](moment_restore.h) stores four moments per 16-bit half modulo 65,537, the eight bus words and a digest of the reserved suffix. It also relies on the caller's existing trusted 32-byte work digest. For each half the error moments are `M_j = a x^j + b y^j`, where `x = 4096 − index`. For two distinct changed positions with nonzero weights, `M_0 M_2 − M_1² = ab(x − y)²` is nonzero. This determines the coefficients of the quadratic with roots x and y. The decoder merges the two halves and rejects candidates requiring more than two non-bus positions.

The [compiler check](moment_layout.json) shows 96 bytes of backup in place of 16,384. The registry's static arrays fall from 18,476 to 2,188 bytes. The individual stage frame grows from 176 to 352 bytes and the scan has a 104-byte frame. The 99.41% saving applies only to the backup. This prototype has a weaker recovery guarantee and remains separate from all timings and endurance runs above.

[Standalone trials](moment_trials.json) passed 8,222 exact restorations. The harness changed the starting tape at each address, first alone and then with a deterministic companion. It also replaced all bus words. Eight negative controls failed recovery as expected. In particular, changes proportional to `[1, −4, 6, −4, 1]` leave all four moments unchanged. Adding one other change even produces a plausible repair. Independent digests rejected both cases in the work area and the reserved suffix. After a rejected proposal, the modified non-bus words stay as observed and the known bus is restored. The caller must abandon that route. A general overwrite of an arbitrary tape cannot be undone from this record.

### Integration in QEMU

The [integrated suite](check_moment_stage.py) used the stage dispatcher with seven solver callbacks and three rollback policies. The [test harness](moment_cases.py) changes selected words on its own tape after a callback returns. The tests check that the dispatcher refuses the stage and that rollback restores the expected words. Each policy replayed 147 earlier cases and then handled 364 new cases on 28 fixtures. The starting tapes included arbitrary words, exact generator output and generator output with one changed word in either the work area or reserved suffix. The native tests compared every primary byte and retried on the same tape after a successful repair.

The hybrid policy checks every non-bus word against the guest's existing generator before calling the leaf. It derives the starting value from the first tape word. On failure it tries the bounded decoder first. If that fails and the entry matched the generator exactly, it regenerates the non-bus area and verifies the work, suffix and saved bus. The one-word-away entries check that this fallback does not overwrite arbitrary tape. Stages still refuse after a detected fault, including when the rollback succeeds.

| Policy | Native tests with incomplete recovery | Registered QEMU serial matches | Linked BSS |
| --- | ---: | ---: | ---: |
| Full snapshot | 0 of 364 | 222 of 222 | 7,909,536 B |
| Two-word decoder | 196 of 364 | 206 of 222 | 7,893,248 B |
| Two-word decoder with generator fallback | 154 of 364 | 222 of 222 | 7,893,248 B |

In 16 QEMU controls, test-only callbacks omitted inverse updates to the guest work tape. Both routers refused the affected stage and withheld the next one. The two-word policy left those 16 tapes partly restored. The hybrid restored each seeded tape. Arbitrary starting tapes still have a two-word recovery limit. In a separate control, the stage refused after the test build omitted one regeneration write. The integration receipt records the control hashes, per-case native results, timing samples and linked sizes. An additional 274 boots across the reference and hybrid verified 61 matched result pairs, nine cutoff cases, 128 expected refusals and 15 guarded OP57 cases. The refusals covered 126 inputs before initialization and two nested cases. For exposed B, the raw path stayed at `[0, 0, 0, 0]` and the selected result was `[790, 152, 29, 6]`. [Integration receipt](moment_integration.json)

The hybrid saved 16,288 bytes of linked BSS. Its individual stage frame grew from 176 to 368 bytes, and its linked text and read-only data grew by 4,688 bytes as reported in the `size -B` text column. Across six native cases, the median elapsed-time ratio to the snapshot was 1.003× on success and 1.043× when recovering one word. These timings cover the native stage body. Both policies in the comparison use the same packed solver. The extra in-guest observer remains a draft.

The fixture descriptions were clarified after the original runs. All three native test builds still generate the C source and assembly pinned in the integration receipt.

## Replay

From this directory use the repository Python with the existing native toolchain. The standalone commands emit the receipts for comparison with `moment_trials.json` and `moment_layout.json`.

```sh
nice -n 15 ionice -c 3 "$PY" -B -W error transfer_frontier.py --full --retime
nice -n 15 ionice -c 3 "$PY" -B -W error moment_trials.py
nice -n 15 ionice -c 3 "$PY" -B -W error moment_build.py
nice -n 15 ionice -c 3 "$PY" -B -W error run_transfer.py --op 4 --layout packed --demo cube
```

Set `TMPDIR` to this turn's managed, disk-backed Scratch payload before running the integrated suite. The reference command rebuilds the pinned guest using QEMU/KVM with serial output and reduced CPU and I/O priority. The commands write their receipts to that payload.

```sh
nice -n 15 ionice -c 3 "$PY" -B -u -W error moment_reference.py
nice -n 15 ionice -c 3 "$PY" -B -u -W error check_moment_stage.py
nice -n 15 ionice -c 3 "$PY" -B -u -W error moment_guest.py --build
nice -n 15 ionice -c 3 "$PY" -B -u -W error moment_guest.py --replay snapshot
nice -n 15 ionice -c 3 "$PY" -B -u -W error moment_guest.py --replay bounded
nice -n 15 ionice -c 3 "$PY" -B -u -W error moment_guest.py --replay hybrid
nice -n 15 ionice -c 3 "$PY" -B -u -W error moment_extra.py
```

```text
FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: verify native occupied updates and track the separate bounded rollback prototype
BRANCH_STATUS: OPEN
OFF_MOONSHOT: full signed-triple solver with witness readout
CARRIER: catalytic_tape
GEOMETRY: two 4096-word tapes, at most 600 variables and 4096 triples
TAPE-NATIVE LOOP: read physical word differences to steer the next field, invert every message and check the original tape
REPRO: nice -n 15 ionice -c 3 repository Python -B -W error v16/transfer_frontier.py --full --retime
HARDWARE DEPENDENCY: Linux x86-64, GCC and libLLVM 21.1 for native checks
```
