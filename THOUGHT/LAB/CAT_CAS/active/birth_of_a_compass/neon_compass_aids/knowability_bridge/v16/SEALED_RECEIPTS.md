# OP57 sealed transport experiment

**The offline reconstruction passed. Live QEMU throughput is unmeasured.** The [default runner](run_verified.py) still uses the previously verified full serial path. This experiment is an optional build of its OP57 and OP18 output path. The timing and coverage claims in the [first frontier](frontier.json) are unchanged.

## What goes over the wire

One successful packet carries `CQS1`, a 49-byte record per job, then one 32-byte SHA-256 digest. Each record contains the actual guest fallback mask (one byte), eight little-endian 16-bit solution residues and the 32-byte digest of the four selected Q12 rows. The [guest](seal_guest.c) streams its ordinary JSON serialization through the [existing SHA-256 compressor](../holo_qemu_unified_4pillar_vm_v10.c), including both perturbation arms, every tape digest, the router chain, all punctuation and newlines. The frame size is `36 + 49n` bytes.

The [host decoder](seal.py) takes the exact original packet as side information. It recomputes the dense and factored paths from the selected input, separately advances the raw and perturbed trajectories, checks the supplied solution against all eight equations and proves full rank by elimination. It also recomputes the patch errors, both integer participation ratios, phase dispersion, accepted token prefix, semantic hash, expected tape state and ordered OP18 chain. It releases the reconstructed transcript only after the full SHA-256 matches. `verify_raw` applies the same oracle directly to a captured uncompressed receipt.

The decoder checks conditional reconstruction. A new field, different rounding, unexpected formatting, missing record or failed stage causes rejection. The unkeyed digest checks agreement with the reconstructed bytes, assuming SHA-256 collision resistance. Guest identity and the reported memory writes are trust assumptions. Use the pinned full-text guest for diagnosis after a mismatch. Preserve the failed frame as evidence when rerunning.

Only native, flags-1, 5,984-byte OP57 jobs or homogeneous groups of 1–16 qualify. Other inputs retain full text. The guest switches on the first successful result. If a subsequent job refuses, the receiver sees too few results and fails the group. A successful group encodes all sixteen results even if several have identical hashes.

## Measured evidence

| Check | Observation |
| --- | --- |
| [Offline receipt](seal_offline.json) | The 222-boot and 15-boot reference manifests yielded 25 eligible successes and eight negative controls. A deliberately suppressed token prefix failed the transcript check. The other 204 inputs were outside this decoder. |
| [Six previous 16-job trials](revision_comparison.json) | Each transcript of about 62,480 bytes reduced to 820 bytes. The median byte ratio was 76.195×. The host median of seven-run medians was 5.713 ms to reconstruct and compare a batch. |
| [Mutation checks](check_seal.py) | Rejected 680 one-bit changes to one 85-byte frame, 85 truncations, an extension, 12 packet edits, 12 altered fields with recomputed seals and six batch edits. |
| [Streaming primitives](stream_receipt.json) | The compiler evaluated packing, packet shape, 19 lengths around SHA padding boundaries and a 62,480-byte captured transcript. |
| [Guest writers](sink_receipt.json) | Six groups plus two direct jobs covered 382,495 input bytes, 5,090 output bytes, 3,276 hash calls and 4,488 decimal writes. Every byte matched the independent packing. |

The two compiler checks run the C expressions with C++20 constant evaluation. The second puts the guest state in a test object, substitutes a bounded byte comparator for the serial device, and recreates formatting calls from captured text. It does not execute the full firmware or recover the original function call boundaries. The original C units also pass the 32-bit compiler syntax checks.

The size ratio excludes the unchanged 95,940-byte input for a full group. The host decoder materializes the reconstructed JSON, its parsed values and NumPy working arrays. The guest keeps 104 bytes of state and a 49-byte per-result array, plus stack and SHA work. The original full rollback snapshot remains. The offline timer excludes compilation, VM boot, guest hashing, device I/O and a live integrity check. There is no measured computation speedup or space saving in this round.

## Replay

From the Lab root, the first command needs no QEMU. Use the environment and managed allocation in [the runner instructions](README.md#reproduce-from-the-lab-root) for builds and guest tests.

```bash
v=CAT_CAS/active/birth_of_a_compass/neon_compass_aids/knowability_bridge/v16
python3 -B "$v/seal_build.py" --syntax
```

Set `regression`, `focused` and `comparison` to the run directories printed by [regression.py](../audit_v15_1/regression.py), [guarded_feedback.py](../audit_v15_1/guarded_feedback.py) and [compare_revision.py](compare_revision.py) respectively. The offline tests validate their captured input and output hashes before use. A fresh comparison may have different times.

```bash
"$py" -B -W error "$v/check_seal.py" --regression "$regression" --focused "$focused" --comparison "$comparison"
python3 -B "$v/check_stream.py" --comparison "$comparison"
"$py" -B -W error "$v/check_sink.py" --focused "$focused" --comparison "$comparison"
"$py" -B -u -W error "$v/check_live_seal.py"
```

The final command is the **pending live test**. It builds fresh stock and specialized images under managed Scratch. It requires 211 original-format replies, 25 exact reconstructions and one detected controlled mismatch across all 237 boots. It also tests refusal on the final job and pairs the serial and sealed images with revision 2 across all six orderings. The script reuses the pinned QEMU launch prefix and reads binary output before text parsing. A result must beat each relevant median by more than 10% and win at least five of the six pairs for each comparator. The optional image has no production selection until a live replay supplies evidence.

```text
FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: verify every OP57 output byte with smaller serial receipts
BRANCH_STATUS: OPEN
carrier: catalytic_tape
geometry: 4096 occupied words and 104 bytes of persistent streaming state
tape-native loop: evaluate, recover, undo, commit, independently reconstruct and compare
repro: python3 -B v16/seal_build.py --syntax
hardware dependency: none beyond QEMU/KVM for live tests
```
