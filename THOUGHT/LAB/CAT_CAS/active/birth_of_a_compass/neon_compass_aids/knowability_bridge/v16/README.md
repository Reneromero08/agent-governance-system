# Catalytic QEMU V16

**[V16.0 is verified in QEMU/KVM](RELEASE.md).** Start with [the runner](v16.py) or run `python3 -B v16.py --verify` from this directory to check the [saved record](v16_release.json) offline. The standard and wide profiles both keep full rollback. Each passed the 222 registered cases and 15 focused OP57 cases with only the declared registry additions.

## Experiments behind the release

[Current offline experiments](research.json) include a [million-step reversible chain](REVERSIBLE.md), [seeded rollback and in-place Lanczos restart](WORKSPACE.md) and [sealed OP57 receipts](SEALED_RECEIPTS.md). Run `python3 -B "$v/research.py"` after setting `v` below to verify the 13 prior receipts, 10 new receipts and independent trace. The [release tests](RELEASE.md#what-the-guest-checks-established) cover the integrated reversible chain. The other optional builds have separate evidence.

[Native C experiments](NATIVE.md) add two continuous million-stage checks and a fixed-model queue. The selected callback beat revision 2 by 2.65× on matched host timings. A second study with the full cost of independent verification measured 1.69×. The integrated [guest queue](v16_queue.py) passed all 24 positive batches. The quoted timings are native measurements. Run `python3 -B "$v/native_frontier.py"` to rederive the [combined evidence](native_frontier.json).

[Adaptive routing](OCCUPIED.md) adds two availability maps and checks every borrowed address separately from the numerical transcript. The million-step native runs passed. The selected index uses 1,008 bytes for both maps. The [integrated replay](v16_chains.py) matched both million-stage physical routing traces in QEMU.

[OP56 solver results](OP56.md) show 104.05× verified native throughput on a fresh 36-job high-rank queue and 25.78× on a fresh 12-job queue at the original sizes. The packed solver preserves the reference walk and reduces this module's 32-bit static arrays by 20.77%. [The ledger](flip_frontier.json) includes the sensitivity analysis and limitations. Run the repository Python with `-B -W error "$v/flip_frontier.py"` to check it. The [guest comparison](v16_op56.py) measured a median 25.09× computation speedup and 1.11× complete verified speedup on 12 pairs.

The new occupied-tape update removed the solver’s per-variable copy of initial tape information. The cached prefix version reached 1.500× revision 2 on 13 fresh native packets. Both selected versions matched the million-call trace. The 96-byte rollback prototype passed 8,222 standalone recoveries. With the packed-prefix solver, the hybrid matched all 222 registered QEMU responses and passed the 274-boot supplemental suite. The hybrid can regenerate the guest tape when more than two words differ, provided the entry matched the guest's generator. Arbitrary entries retain the two-word recovery limit. [Native transfer results](TRANSFER.md) · [QEMU integration](TRANSFER.md#integration-in-qemu)

[Checked Bethe and belief propagation](CAVITY.md) moves the running message sums onto occupied tape for seven operations. Verified native throughput reached 1.599× revision 2 on 15 fresh packets and 1.590× on a second panel. The prefix bank reached 1.583× on that panel with 62.70% fewer mutable legacy static bytes and 327,680 additional read-only table bytes. The [runner](run_cavity.py) accepts DIMACS. The [ledger](cavity_frontier.json) includes fault controls. A [separate endurance replay](verify_cavity_chain.py) matched one million consecutive small native solver calls and checked every borrowed word at two million stage boundaries. Guest verification of the standalone cavity builds is pending.

[Compiling repeated pivot pairs](MULTIPLICITY.md) reduces product work from quadratic to linear in the number of repeated clauses on a two-triple family. Verified native throughput reached 115.38× on OP11 and 208.55× on OP22 for those inputs. The full twelve-job panel reached 1.100× and the six fresh-triple jobs reached 1.004×. The [runner](run_multiplicity.py) supports six solver operations, including the witness fix on the dense and smaller banks. The [ledger](multiplicity_frontier.json) records both product paths and the limits of the proof. No new guest timings.

The optional Lanczos build fixes seven silent counting failures in OP22, OP24 and adaptive OP29. The bitmap layout saved 59.53% of legacy static array bytes at 1.88% more elapsed time across seven fresh native jobs. Prefix coding saved 62.36% at 7.30% more time. In all 116 native stage fault cases, the dispatcher refused the stage and restored the full primary tape. The standalone guest replays for these two basis layouts are pending. [Basis report](BASIS.md) · [DIMACS runner](run_basis.py) · [Ledger](basis_frontier.json)

[One workspace for nine operations](PHASE.md) saves 7,588,154 bytes of 32-bit legacy static arrays. The native full solver calls were essentially level at 0.999×. The [phase ledger](phase_frontier.json) includes both product paths, 39 complete jobs and 94 malformed inputs. Guest replay and linked sizes remain pending.

[Expanded OP11 and experimental OP63](SCALE.md) produced checked SAT assignments on two fresh 32,766-variable inputs. This is 63.01× the original variable count, with a 3,977.98× pair dimension on sparse problems. Among 23 native jobs, 17 were SAT, three had explicit contradiction proofs and three remained UNKNOWN. The largest static configuration adds 40,941,799 bytes. Run the repository Python with `-B -W error "$v/scale_frontier.py" --full` to reproduce the [evidence](scale_frontier.json). The 32-bit preflight passed and guest replay remains pending.

Try [the OP63 host runner](SCALE.md#run-one-formula) on a DIMACS formula or the largest demo. A second process can independently check a saved answer without repeating the numerical search.

[The checked single-bank solver](COMPACT.md) fits OP63 into the legacy workspace. The two generated modules reserve 40,941,799 fewer static bytes (79.04%). Verified host throughput rose 6.38% over the separate-table OP63 solver across five new formulas. The 33,282-clause case took 13.50% longer. A paired fault that passed tape restoration now triggers refusal. Try [the compact runner](run_compact.py) or replay the [ledger](compact_frontier.json) and [capacity tests](compact_limits.json). Linked and guest results remain pending.

[Compiling symmetric updates](DUPLEX.md) increased verified host throughput by 25.35% over the checked single-bank solver on ten fresh formulas. The regular 33,282-clause case improved by 1.546×. A 48-group case still cost 1.44% more time. The [selected runner](run_duplex.py) accepts the original OP63 input and proof format. The host harness verified refusal in all 29 callback fault cases. The 32-bit static array total is unchanged. The [ledger](duplex_frontier.json) separates these measurements from the pending guest replay. [Callback checks](check_uniform24.json)

[Reusing the unused column suffix](SPAN.md) resolved the 48-group space miss. The [new runner](run_span24.py) improved verified throughput by 4.07% over the first packed build on ten new formulas. The 256-group input still favored regeneration. The [ledger](span_frontier.json) covers 38 native fault cases and 56 planned guest answers. A separate [one-byte result layout](SPAN.md#a-sufficient-bound-for-every-eligible-short-program) gives a storage bound for uniform programs under the stated limits. Guest verification remains pending.

[OP64 at 524,287 active variables](WIDE.md) reached **1,008.24× the revision 2 variable limit** on one connected sparse formula. The [native runner](run_wide.py) ships with four [independently checkable answers](wide_confirm.json). Caching cut 24 product passes to 13 on three of them. The wider representation cost more time on the 12 shared OP63 cases. [Automatic selection](WIDE.md#choosing-between-op63-and-op64) gained 19.0% in verified throughput over always using the wide solver on eight fresh inputs. The [ledger](wide_frontier.json) covers the 52.55 MB clean bank, verification costs, numerical controls and 16 native fault cases. The [wide guest](v16_scale.py) matched all 23 expected answers including the connected limit case.

## First measured guest candidates

**The verified V16 serial batch took 0.953 seconds for 16 jobs at the median.** Its guarded control took 1.111 seconds. The original V15.1 revision 2 image already handled the same batch in 0.921 seconds, with fewer checks and shorter replies. Batching explains most of the gain over separate calls.

Use the [guarded kernel](../audit_v15_1/GUARDED_FEEDBACK.md) as the reference. The [runner](run_verified.py) selects the unmetered serial variant for independent OP57 jobs. An optional arithmetic variant makes one sparse calculation substantially faster. Its full-packet timings overlap the original range. Neither experiment changes the default V15.1 build, its modular ABI or the QEMU launch options.

## Direct comparison with revision 2

[Six paired trials](revision_comparison.json) used 96 new, signed, coupled N571 inputs in 114 QEMU/KVM boots. The [replay](compare_revision.py) recovers the original OP57 compiler input and Python verifier in memory, checks both against the [revision 2 hashes](../audit_v15_1/hardening_receipt.json), and requires the entire original ELF to match before running it. Each of the six orderings of the three one-boot builds runs once. The individual baseline alternates first and last.

| Build and schedule | ELF SHA-256 prefix | Boot count per trial | Median seconds | Jobs/s at median | Median receipt bytes | V16 serial speed relative to this row |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Revision 2, individual | `435d17f76b2fd044` | 16 | 3.736 | 4.28 | 48,976 | 3.915× |
| Revision 2, OP18 | `435d17f76b2fd044` | 1 | 0.921 | 17.36 | 50,449 | 0.972× |
| Guarded, OP18 | `6e54bb182223fe59` | 1 | 1.111 | 14.40 | 62,480 | 1.182× |
| V16 serial, OP18 | `10dca53670ad7a16` | 1 | 0.953 | 16.79 | 62,480 | 1.000× |

Ratios are medians of paired time ratios. Each measurement includes packet construction, launch, guest computation, serialization, collection, parsing and the corresponding host verifier on that build. Compilation, preparing the common input set and post-run cross-comparisons are outside the clock. All runs use CPU 0 for the guest at reduced priority. Six pairs on this shared machine are preliminary. The serial variant won against the guarded batch in 6/6 pairs and against the revision 2 batch in 1/6.

The batched packets were identical among the three one-boot builds. The two guarded replies matched byte for byte. Comparing individual calls to batches requires removing packet and tape envelope fields after verification. Revision 2 also lacks `guarded_feedback`. All other application fields matched. The guarded path pays for **four additional dense and four additional factored projections**, plus row and sequence commitments. Every selected row is fed back. The unguarded perturbation arms remain separate.

## What improved and what failed

| Experiment | Candidate and control | Held-out median | Interpretation |
| --- | --- | ---: | --- |
| [Group size](batch_receipt.json) | OP18 width 16 vs individual guarded OP57, same ELF | 3.674× | Amortized startup and common checks, 195 boots across selection and confirmation |
| [Work check](stage_receipt.json) | Compare all 4,000 words to the rollback copy vs hashing the work region again | 35.459× | The comparison alone |
| [Stage boundary](stage_receipt.json) | Same change including snapshot and policy checks | 17.553× | Whole stage including output was **0.999×** |
| [Serial transport](serial_receipt.json) | FIFO bursts of 16 bytes vs byte writes, both using the new work check | 1.289× stage, 1.208× wall | Guest TSC includes leaf output. Wall time uses uninstrumented images. |
| [Combined](serial_verification.json) | One V16 serial batch vs separate guarded calls | 3.958× | Measured directly on another six pairs |
| [Gram diagnostics](dispatch_receipt.json) | Adaptive sparse reduction vs original reduction on the serial build | 3.173× sparse, 0.982× dense | Two integer diagnostics only |
| [Whole packets](dispatch_verification.json) | Same arithmetic change, both hosts verify both diagnostic values | 1.016× sparse, 0.991× dense | Four sparse wins and two dense wins in six pairs each |

The search rotates tuning order, records its choice before using fresh seeds, and reverses paired order between trials. The search scripts retain new data in Scratch. Timing does not rewrite this report or promote a build automatically. The [derived frontier](frontier.json) records measurements, uncertainty ranges, hashes and the small set of comparable cost dimensions. Ratios from different experiments cannot be multiplied.

### Restoration and evidence

The [work comparison](compare_work.h) relies on the existing full rollback copy. Before the first stage the input digest describes the initial work words. A successful stage proves all work words equal to their pre-call values, so that digest remains valid by induction. The bus and reserved tail retain their separate checks. Any difference forces failure, computes the observed hash and triggers rollback, even for a possible hash collision. This argument assumes an intact snapshot and no external concurrent writer. Leaf checks and both outer full-tape hashes remain in place.

The [serial code](serial_guest.c) checks the guest FIFO before using bounded bursts. It falls back to the original byte path if the FIFO is unavailable. No timing output goes into delivery images. The [stage](stage_verification.json), [serial](serial_verification.json) and [arithmetic](dispatch_verification.json) builds each matched the verified control's 222 packet/serial pairs and expected exit codes and passed the 15 focused guarded boots. The 222 include 146 native, 34 NE15, 16 inverse-omission, 16 work-suppression, nine contract controls and one compatibility boot. The controls include intentional refusals and pre-initialization failures. This is finite replay coverage. Whole-tape hashes do not prove collision-free behavior on every input.

### Sparse arithmetic and its limits

[Unconditional sparse traversal](gram_rejected.json) first lost the dense-input test. Row, list and adaptive scans retained 87.0%, 79.0% and 85.3% of reference throughput on that diagnostic. The search kept the original routine. [The second search](gram_dispatch.py) counts nonzero entries and returns to the original calculation once the count exceeds one eighth of the matrix. The threshold is 128 at dimension 32. Selection required at least 90% dense speed, at least 1.10× sparse speed on confirmation and five sparse wins in six pairs. The selected method won all six sparse diagnostic pairs.

For a square matrix of order `n` with `s` nonzero entries, computing its rounded upper Gram triangle by the reference loop takes Θ(`n³`) products. For column `i` let `cᵢ` count nonzeros. Scanning for supports costs O(`n²`). The [adaptive reduction](gram.h) evaluates at most `n` dots for column `i` using `cᵢ` products each. A full dot is allowed only when `n < 4cᵢ`. Even the full dense fallback costs O(`ns`) because it requires `s > n²/8`. This gives **O(`n² + ns`) work and O(`n`) extra indices**. For `s = O(n)` this is quadratic instead of cubic for the diagnostic. Each omitted product is zero. The reduction applies the signed shift once per completed dot and counts off-diagonal squares twice.

That algorithmic bound assumes word sizes sufficient for indices, products and sums as `n` grows. The guest ABI is still 32×32. Its signed dot magnitude is at most 2³⁵ and both moments fit in 64 bits. This result leaves the dense worst case cubic and says nothing about the clean-space × catalytic-space barrier. [Native checks](moments.json) compare both moments before the lossy Q8 output, including all 19,683 order-three matrices over −4097, 0 and 4095. All 60,681 comparisons across three variants and five orders agreed. The guest replay includes 127, 128 and 129 nonzeros and the host rejects either altered diagnostic.

### Resource accounting and open targets

* The primary tape and diagnostic tape each occupy 16,384 bytes. The latter starts as an XOR transform of the former. They are correlated. The router uses 16,000 work bytes, eight bus words and 88 reserved words, with a separate 16,384-byte rollback snapshot. No zero-shadow claim follows.
* V15.1 reserves 19,503,264 B of ELF BSS, including the rollback copy and 262,144 B stack. V16 serial and arithmetic each reserve 19,503,296 B. The serial path uses a 64-byte hex buffer. GCC's bounded OP57 frame is 4,880 B in both unmetered arithmetic controls. Its diagnostic callee grew from 56 B to 104 B. These are frame estimates within the stack reservation. The largest static array, `g_k2_Q`, accounts for 9,715,680 B.
* The guest has 128 MiB of addressable RAM. A 16-job packet uses 95,940 input bytes. The host holds payloads, packet bytes, parsed records, independent NumPy matrices and verification buffers. Peak host memory and live clean memory remain unmeasured. The frontier leaves both unknown. The guest experiments here establish no whole-kernel clean-space reduction.
* The current registry retains 57 leaves and two routers. This round establishes neither 256 distinct operations nor 1,000× larger problems, a million-stage chain, 100× verified throughput, a 10× whole-kernel gain, 99% lower clean workspace or universal error freedom. The results concern arithmetic fixtures. They do not establish a language-model result.

The [sealed receipt experiment](SEALED_RECEIPTS.md) now reconstructs the full diagnostic transcript offline. The live gate still needs to measure guest hashing, transport, host reconstruction and refusal. The optional [in-place restart](WORKSPACE.md) removes an extra array in compiler output. Its live checks are pending. The current OP18 batch still boots a guest per group.

## Reproduce from the Lab root

The first command checks the [13-receipt chain](frontier.py) offline. The remaining commands need the repository Linux Python and [baseline dependencies](../audit_v15_1/HARDENING.md#replay-from-the-lab-root). This run used GCC 15.2.0 and QEMU/KVM 10.2.1. Only the mixed regression requires the pinned Neo3000 sources. Use a fresh managed, disk-backed allocation.

```bash
bridge=CAT_CAS/active/birth_of_a_compass/neon_compass_aids/knowability_bridge
v="$bridge/v16"
python3 -B "$v/frontier.py"
payload="$(codex-scratch allocate v16-check --kind temp --reason 'Verified V16 OP57 replay')"
export TMPDIR="$payload" TEMP="$payload" TMP="$payload"
export XDG_CACHE_HOME="$payload/cache" PYTHONPYCACHEPREFIX="$payload/cache"
export COVERAGE_FILE="$payload/.coverage" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
py="$(git rev-parse --show-toplevel)/.venv-linux/bin/python"
"$py" -B -u -W error "$v/run_verified.py" --demo
```

The [runner](run_verified.py) prints the location of `verified.json` in a fresh managed run directory. Replace `--demo` with one or more paths to raw 5,984-byte N571 payloads, in order. Only independent, bus-free jobs may be grouped. Use `--method dispatch` for the optional arithmetic variant or `--elf PATH` to reuse the corresponding verified build in the same allocation. Both variants check the two Gram diagnostics in addition to the baseline verifier. Their extra host checks are included in the arithmetic wall trials. The direct revision comparison above uses each revision's own verifier.

The [runner checks](check_runner.py) rebuilt both images, compared all 17 answers and refused a mismatched image before boot. An altered commitment on job 17 caused the runner to withhold the entire result even after a successful 16-job packet. The [separate runner receipt](runner_receipt.json) binds the command and tests to the recorded frontier. Raw boot files remain available for diagnosis in that run’s allocation.

For a full replay, run individual commands below in the same environment. New timings will vary. Each run writes fresh logs and outputs below the allocation. The reference suite is regenerated by default. `--reference` on the three regression scripts accepts a previously verified 222-boot directory under that allocation after checking its packet and serial manifest.

```bash
"$py" -B -u -W error "$v/check_runner.py"
"$py" -B -u -W error "$v/compare_revision.py"
"$py" -B -u -W error "$v/check_stage.py"
"$py" -B -u -W error "$v/check_serial.py"
"$py" -B -u -W error "$v/check_moments.py"
"$py" -B -u -W error "$v/check_dispatch.py"
```

For fresh tuning, run `batch_search.py`, `stage_search.py`, `serial_search.py` and `gram_dispatch.py`. The original negative control `gram_search.py` can stop after writing `selection.json` if no alternative beats the dense tolerance. Build only with `serial_search.py --build` or `check_dispatch.py --build`. Keep any new evidence of interest before recording the allocation's release with `codex-scratch release "$payload" --reason 'Reviewed V16 replay'`.

```text
FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: verified computation per unit time, clean space and dirty space
BRANCH_STATUS: OPEN
carrier: catalytic_tape
geometry: 4096 dirty words, 4000 work words, 8 bus words and 88 reserved words
tape-native loop: borrow, evaluate, recover, undo, compare, verify and publish
repro: python3 -B v16/frontier.py
hardware dependency: none beyond QEMU/KVM for guest runs
```
