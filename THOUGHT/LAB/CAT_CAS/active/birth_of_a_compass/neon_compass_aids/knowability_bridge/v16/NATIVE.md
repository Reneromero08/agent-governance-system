# Native tests for V16

**[V16.0 guest results](RELEASE.md)** The integrated fixed-model queue passed all 24 accepted batches, 15 malformed batches, one invalid header and two nested calls. The study below records the separate experimental builds.

**The fixed-model callback was 2.65× faster than revision 2 on 12 held-out native pairs.** A second experiment charged both builds for tape setup, copies and complete independent verification. The median advantage on its 12 pairs was **1.69×**. The direct-input variant reduced a measured subset of the queue's storage by 68.8%. These are Linux host measurements and 32-bit compiler estimates. The [verified QEMU results](README.md#direct-comparison-with-revision-2) remain the delivery reference.

The [ledger](native_frontier.json) binds seven [replayable experiments](native_frontier.py) to the [earlier evidence](research.json). Its 51 tuning and held-out packets have distinct hashes. All hardware-facing changes are experimental. The new live gate is pending.

## Two continuous million-stage C chains

The [native executor](native_math.py) compiles freestanding local arithmetic with GCC 15.2, streams assembly to LLVM 21.1 and calls the code on private arrays. Problem bytes arrive as data after compilation. This runs the volatile C expressions on x86-64. It has no boot, guest memory map, UART or device services.

The [test](native_chain.py) exercises the [reversible calculation](REVERSIBLE.md). Each column of the table is one continuous million-step sequence. The timed kernel includes route selection, checking the compiled maps, both numerical lanes, inverse operations, readback and SHA-256 of every ordered state triple. The observer build also interprets every shear and checks both recovered values and both restored words at every step. Two Python oracles independently reproduce the full digest and endpoint. Exterior sentinels and all 16,384 tape bytes are checked after each call.

| [Measured time](native_chain.json) | Known seed, 32 shears | Fresh input, 127 shears |
| --- | ---: | ---: |
| Original C loop, median of five | 49.60 ms | 50.45 ms |
| Additional run with observer inside the loop | 77.45 ms | 167.53 ms |
| Python basis replay | 502 ms | 519 ms |
| Python instruction replay | 3.07 s | 10.80 s |

The second tape is SHAKE-derived independently of the program seed. Both loops keep an eight-byte backup for each borrowed pair, 256 bytes of compiled maps and a 104-byte transcript state. The observer and host checks use additional clean memory, including a full reference tape. The two C builds took 160 ms together to prepare. The medians exclude compilation, input setup, the observer and host comparisons. These clocks do not give a revision 2 speedup. The operation is new.

Both builds ran 18 additional domain cases. The harness verified refusal, tape restoration and preservation of the output buffer in eight test-only variants. The last variant changes the selected map on step 1,000,000. A final tape hash can still match when the effects of omitted updates cancel. [Counterexample](REVERSIBLE.md#why-keep-the-two-original-words)

## Fixed-model F611 experiment

[The existing callback](native_op57.py) matched all bytes from [nine previous QEMU replies](native_op57.json), including two range refusals. The revision 2 compiler input is independently pinned to the original hash. The [generator](fixed_build.py) places each implementation inside the same experimental standalone queue. Only guarded versions are eligible for its guest test. This does not add an operation to the shipping registry.

The queue admits one model and a seeded primary tape with its correlated diagnostic tape. It checks every cell of both 4,096-word arrays on entry and after every job, including the reserved suffix. An unknown entry state is refused without a write. Internal dirt causes seeded recovery of both arrays and failure of the entire packet. The harness compares the arrays on both return paths. The trusted initial state, immutable packet, intact code and metadata and single writer are assumptions. This recovery does not cover arbitrary dirty preimages.

* [Packing](fixed_wire.py) preserves the four weight arrays and W-low commitment once, then 1,084 bytes per independent job. Including the HOLO header the packet is `4972 + 1084 × n` bytes. The checked domain is 1 through 16,384 jobs. There is no state reuse across packets.
* The queue emits `C611`, then each job's mask, eight field elements and selected sequence digest, followed by SHA-256 of every complete reconstructed JSON frame in order. A valid response is `36 + 49 × n` bytes. A rejected job can leave a prefix plus `FAIL`. Both verifiers release results only after checking the complete frame. The unkeyed digest checks agreement assuming SHA-256 collision resistance. The verifier trusts the producer to perform the reported tape writes. [Queue source](fixed_queue.c)
* [The selected variant](fixed_model.h) groups decimal conversion, shares invariant model diagnostics and reuses hashes only after checking the exact states they represent. Both diagnostic toggles, raw arms, independent probes, dense and factored paths, field witnesses and prefix rollback checks still run. Candidate-specific precomputation starts on the first job of every timed invocation.
* [Selection](fixed_search.json) rotated six builds on six 32-job packets. Relative to the guarded callback, median tuning gains were 1.023× for decimal grouping, 1.117× with invariant diagnostics, 2.303× with tape reuse and 2.819× with both. Each combination contains the decimal change. Confirmation rotated all six orders at 16 and 128 jobs. The winner beat the guarded callback by 2.795× and revision 2 by 2.648× at the median, winning all 12 pairs against each. The callback clock includes one foreign-function call, all job reconstruction, mathematics, restoration checks and serialization to a bounded in-process receiver. It excludes the external input and tape preparation, independent verifier, compiler and copies back to Python.

The [negative controls](check_fixed.json) cover 25 positive packets, 27 rejected invocations and 26 altered inputs or replies. Sixteen unit shifts delete a different subset of four proposal columns. Every mask appeared exactly as predicted, including nonconsecutive fallbacks. The original exposed B selected `790, 152, 29, 6` with mask 15 while its raw coordinate stayed zero. The coupled case requires mask 9. A post-capture perturbation preserved all 49-byte result records and changed only the final digest. The receiver rejected it. Tests also force nontrivial field pivots, a singular system, a bad replacement, a dirty suffix, a transient diagnostic fault, missing and duplicate commits and a bad last member.

## Verification costs and scale

The [block verifier](fixed_oracle.py) uses signed 64-bit integer arrays. An accepted feedback input fits int32. The first rounded dot has magnitude at most 2³⁹ and the subsequent six-term sum is bounded by `6 × 2³⁹ × 2¹⁵`. The patch computation also fits int64. Overflow in an unguarded arm marks just that raw trace invalid. Overflow of a guarded output refuses the packet. The verifier checks the actual field witness, all equations, any prescribed replacement and uniqueness. General rank testing uses nonzero pivot multiplication and row subtraction modulo 65,521. Triangular systems require every diagonal element to be nonzero. The verifier reproduces even the suppressed diagnostic and serialization bytes.

Five independent tuning packets selected 128 rows per block. In the [matched trials](check_oracle.json), the block verifier was 4.22× faster at the median than scalar reconstruction. Every old and new reply matched its respective independent reference. Each trial starts with immutable packet bytes and separately prepares the seed tapes and packet hash, invokes the kernel, copies and compares the data and verifies the entire reply. Revision 2 verification omits guarded inference, just as its callback does. The following ratios are medians of paired times across 12 fresh packets of 16 and 257 jobs, with mixed masks, sparse and dense weights and pivoted field systems.

| Control for the selected build | Callback | Including preparation and verification | Verified wins |
| --- | ---: | ---: | ---: |
| Revision 2 in the same queue | 2.67× | 1.69× | 12/12 |
| Guarded in the same queue | 2.82× | 1.83× | 12/12 |

[One repeated scale packet](check_oracle.json) cost 221 ms to generate and held 17,765,228 input bytes. The output used 802,852 bytes. All 16,384 jobs used fallback on every step. This is 1,024 times OP18's count of independent jobs per packet under a fixed model. It leaves the neural dimension at 32. It supplies no general 1,000× problem-size result.

| Native implementation | Callback | Independent verification | Total from packet bytes |
| --- | ---: | ---: | ---: |
| Revision 2 control | 3.303 s | 0.642 s | 3.981 s |
| Guarded control | 3.474 s | 0.784 s | 4.290 s |
| Selected guarded | 1.173 s | 0.809 s | 2.024 s |

On a separate 257-job allocation check the 128-row verifier peaked at 2,266,702 traced bytes, versus 86,575 for scalar and 177,673 with eight-row blocks. These exclude existing inputs, replies, process and allocator overheads. The entire benchmark process peaked at 507,316 KiB RSS, including LLVM and multiple controls. Both implementations keep a maximum-sized output buffer, input copy, full tapes, backups and comparison copies. Timing was single-process at reduced priority. The study measures neither persistent QEMU nor a new end-to-end guest throughput.

## Direct input reads

The [second generator](direct_build.py) substitutes little-endian loads from the immutable model and job for a reconstructed 5,984-byte payload and a second set of static arrays. It clears both read-only pointers immediately after a call. The [32-bit compiler](fixed_preflight.json) changes its inlining choice. Count the two main frames together.

| GCC estimates and named objects | Copied | Direct |
| --- | ---: | ---: |
| Private model and feature arrays, state, seal and pointers | 6,236 B | 308 B |
| Outer frame | 96 B | 160 B |
| Inner frame including inlined code | 10,864 B | 4,896 B |
| Sum for these allocations | 17,196 B | 5,364 B |

The [direct test](check_direct.json) passed 26 unaligned input packets, 21 refusal cases and five injected faults. Its median verified ratio was 1.007×, with 12 wins in 16 held-out trials. At scale the direct variant took 2.025 s against 2.017 s for the copied version. Retain it as a memory candidate. The 68.8% reduction applies to the listed allocations. Additional callees, alignment, the existing OP57 plugin, the 262,144-byte reserved stack, the rest of the image and the original rollback snapshot remain. The main frames use the reserved stack. Summing them again with the reservation would double count. The host and guest input costs are unchanged.

## Replay from the Lab root

Use the supplied repository Python with NumPy for native replay. The ordinary ledger needs only Python's standard library. The source builds use compiler pipes, no generated code on disk and no device services. Timings vary. The recorded originals stay immutable.

```bash
v=CAT_CAS/active/birth_of_a_compass/neon_compass_aids/knowability_bridge/v16
py="$(git rev-parse --show-toplevel)/.venv-linux/bin/python"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -B -W error "$v/native_frontier.py"
for experiment in native_chain native_op57 fixed_search check_fixed check_oracle check_direct
do
    nice -n 15 ionice -c 3 "$py" -B -W error "$v/$experiment.py"
done
nice -n 15 ionice -c 3 "$py" -B -W error "$v/check_live_fixed.py" --preflight
```

The [pending guest gate](check_live_fixed.py) needs the [managed disk-backed replay environment](README.md#reproduce-from-the-lab-root). Use `--live` only in that environment. It checks the copied variant first. The normal standalone image and fault images gain a registry entry. Precisely 12 of the 237 reference replies should change by that row and the module count. The separate NE15 and four-unit images retain their original providers. The gate also exercises all masks, raw-only overflow, late refusals, nested use, six guest comparison pairs and the large packet. No live result is claimed for either new queue, including the direct variant.

```text
FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: separate verified computation from host and transport costs
BRANCH_STATUS: OPEN
OFF_MOONSHOT: fixed model and finite native trials
CARRIER: catalytic_tape
GEOMETRY: seeded 4096-word arrays and a separate arbitrary-preimage two-word chain
TAPE-NATIVE LOOP: borrow, evaluate, invert, check ordered results and compare full arrays
REPRO: python3 -B v16/native_frontier.py
HARDWARE DEPENDENCY: QEMU/KVM for pending live tests only
```
