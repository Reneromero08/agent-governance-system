# Catalytic QEMU 15.1 revision 2

> Revision 2 is the V16 ancestor. For the current OP57 kernel see [guarded feedback, tests and updated reference receipts](GUARDED_FEEDBACK.md). The replay below targets the current guarded sources.

**The regression suite passed 222 QEMU/KVM boots per run.** The [kernel audit](README.md) and [NEO audit](NEO_133743.md) describe the earlier code at `9e0092a3e`. Keep those observations, the published JSON and the original [NEO handoff](../../../../../../_refactor/handoffs/NEO-20261215133743.md) with that revision. The [revision 2 receipt](hardening_receipt.json) pins the historical build. [compare_revision.py](../v16/compare_revision.py) reconstructs its compiler inputs and host verifier in memory and verifies the original image hash.

Two fresh builds and 444 boots produced byte-identical receipts, SHA-256 `76bcb86a5619430535465f79c32deffe962aff52795e6aa1a37fbf80b72c5c84`. The old board pins refer to the earlier sources and therefore show RECHECK. The new local replies identify the tested bytes through this receipt.

## What changed

| Area | Behavior now | Evidence |
| --- | --- | --- |
| OP56 | Repeated variables stay in the residual clauses. SAT carries every witness word. UNSAT carries original parity rows that imply zero equals one. A bounded miss reports UNKNOWN. | The 12-clause case returns SAT and exhaustive enumeration gives `011` and `111`. The host evaluated the 200-variable witness against all 1,008 clauses and reconstructed the 170-row contradiction for the 255-variable fixture. Z3 reached its five-second limit on that contradiction. |
| OP18 and OP44 | The [shared dispatcher](../v11_modular_core/v11_core_registry.c) checks leaf admission, requires one completion signal and rolls back a failed stage before any successor. The [host](../unite_4pillars_grand_v15_1.py) checks packet and tape hashes, child records, branches, trace hashes, counts and halt. | OP59 refusal gives zero completions in both routers. Bad OP39 and OP40 capsules fail directly and in both routers. Missing and duplicate completion signals, an undeclared bus change and a changed reserved word each stop execution. |
| Legacy bus | Write masks for 26, 27, 28, 31 and 32 are now `10 40 1f a0 ff` in hex. The V10 source is unchanged. | All five OP44 paths reach OP42. OP32 followed by OP42 also completes in OP18. The small compatibility image still registers 41 leaves. |
| OP55 | An alert takes a distinct continuation. Mode 2 reads the tick from the bus, recovers exactly the preceding deltas and checks a single-use SHA-256 commitment from mode 0. The host compares the values with the interrupted input. | Prefixes of 0, 1, 11 and 15 words match. Altered and repeated recovery requests fail in both routers. A clear alert routes to OP42. |
| OP57 solver | A residual failure replaces the entire candidate vector. All eight equations must hold before returning a solution. | All eight fault positions recover the expected vector with first coordinate **24,824**. Singular systems and invalid replacements are refused. |
| OP54 and OP59 | Winding rejects an edge through the origin. A gap closure has no Chern number. The midpoint uses exact parity and signed halves. Checked products, sums and radius bounds reject overflow. | Masses −2, 0 and +2 return `valid=false` and null flux and Chern values. Tests include both signs of a half tick and both ends of the signed 64-bit range. |

## NEO and precision

The default image keeps **57 leaves plus two routers**. The optional [NE15 binding](../v11_modular_core/neo_v15_link.py) uses the [adapter](../v11_modular_core/neo_v15_adapter.h) and pinned Git objects from Neo3000 `1d9be42` and AGS `46d75a34f`. It adds transport IDs 155, 157 and 158 for logical replies 55, 57 and 58. They are local to this build. The host verifies the image, the complete native registry prefix and the extra descriptors. Each private stage uses a digest of its own payload and identical full-tape hash extents, including the last committed bus. Native stages still hash the 4,000-word work region.

* The wire checker verified 24 standalone rows over two seeds. Four compositions covered 48 more rows across both routers with the bus clear and populated. The projection gave `[[10, -10], [6, 15]]`. A short projection stopped before the following OP42. Sixteen native packets gave byte-identical serial replies from the stock and mixed images.
* The [native factor check](../v11_modular_core/plugin_factored_neural_patch.c) compares all 1,024 rounded coefficients and all four probe outputs. One unequal word selects the dense row. The host independently computes the unguarded and selected byte hashes, in row-major little-endian signed 32-bit Q12 units. The generated fixture needed all four dense rows. Its largest probe error was two units.
* Diagonals A, B and C all score 1,024 in Q8. Only A has zero coefficient error. B and C still lose 64.74% and 64.17% in relative Frobenius norm even when four probes agree. Probing the omitted direction sends the affected row to the dense fallback. The ratio is diagnostic. This comparison computes both paths.
* The original repeated perturbation measures independent sensitivity. In a separate trial only the first input step gets a changed coefficient. Feeding recovered outputs forward changed steps 1–3 on the generated fixture, versus step 1 alone with independent inputs. For A, B and C the corresponding bit masks were 15 and 1. The host reproduced every step digest. These are small arithmetic fixtures. No Qwen model or private trace was rerun.

## Wire and evidence changes

* **OP58 now requires T582.** T581 is refused. SHA-256 covers the 28-byte header, little-endian round number and the first 28 bytes of each vote, including the invariant. This public check reports `identity_authenticated=false`. Enrollment needs three distinct nonzero IDs. A party able to recalculate the public checksum can change the record.
* **Signed decisions use the host API** `run_attested_vote`. The caller supplies an independent roster of three distinct raw Ed25519 public keys, the expected epoch, a fresh 32-byte challenge, the selected round and all three signatures. Each signs `b"T582/attest/v1" + challenge + pack("<II", round, node) + payload`. The host publishes that one round only after signature verification and guest consensus. The tests use disposable in-memory credentials. Enrollment, challenge issuance and replay tracking across requests belong to the caller.
* **Composed plugins** must call [`v11_leaf_complete()`](../v11_modular_core/holo_v11_abi.h) exactly once after successful work. Existing function signatures and descriptor layout remain. The frozen V10 callbacks rely on the [legacy admission adapter](../v11_modular_core/v11_legacy_ops.c). The mask check protects changes visible at the stage boundary. It cannot audit every transient access or isolate arbitrary native code. Only the listed legacy integrations were replayed.
* **Receipt readers** should use `completed` separately from `tape_restored_exact`. A contradiction has `full_cnf_unsat=null`. OP57 retains the historical `factored_causal` name for its four independent probes. Use `first_step_flip` for propagation, `factor_check` for error and row selection, and `low_at_or_below_cutoff` and `full_above_cutoff` only for the ratio comparison. The diagnostic bit check is named `diagnostic_tape_change_detected`. The runner stores every negative result and calls concurrent time overlap `concurrent_overlap_x`.
* **Measurement scope.** Both OP52 readers fit the same 256 labelled synthetic draws and score 31/32 held out. OP53 resolves 24 generated pairs. RMSE over 48 peaks is 0.0697 bins, and the RMS of the worse peak in each pair is 0.0801. The 24 noise cases had no detections. OP54 uses complex GUE of order 16, with GOE and Poisson controls of order 24. OP59 evaluates generated weights, ticks and supplied radius bounds. These tests establish fixture behavior only.

## What the controls measure

The native run includes 17 positive packets and 72 negative packets. All 60 post-initialization refusals restored the expected tape. Twelve explicitly stopped before tape initialization. The receipt distinguishes the two outcomes. Build and serial files go into a new managed directory on every invocation.

The harness compiles three separate control ELFs from test-only compiler inputs supplied through standard input.

1. The first build omits direct stores to the guest work tape in OP52–59 and replays 16 workload packets. The checks compare selected application results across all eight modules. B16 falls from 16 exact sign graphs to zero and OP57 refuses its unverifiable replacement. An isolated control changes the accepted token prefix from two to zero while leaving the modular solve intact.
2. The second build omits an inverse update in each of the eight modules. In all 16 compositions the router detects unrestored work words, withholds the next stage and restores the outer tape.
3. The third build tests missing and duplicate completion, a write outside the bus mask and a changed reserved word while the leaf reports its own work restored. Both routers reject all four conditions.

A dependency on a work-tape read and successful restoration do not establish a space or speed advantage. Each router uses a 16 KiB rollback snapshot. OP56 keeps elimination and a 7,040-byte origin matrix in ordinary memory. OP55 retains a digest and pending flag. The stock ELF's entire BSS is 19,503,264 bytes on this build. Arrays on the stack also count as workspace.

## Replay from the Lab root

The full run requires the repository Linux environment with NumPy, Z3, cryptography and the existing training dependencies, GCC with 32-bit support, QEMU/KVM with CPUs 0–11 available and the pinned sibling Neo3000 repository. Set `NEO_ROOT` to that repository if it lives elsewhere. The runner uses no viewer and lowers CPU and I/O priority. Pass `--native-only` to omit the 34 NE15 boots and skip the full receipt comparison.

```bash
bridge=CAT_CAS/active/birth_of_a_compass/neon_compass_aids/knowability_bridge
payload="$(codex-scratch allocate kb151-check --kind temp --reason 'Guarded V15.1 QEMU regression')"
TMPDIR="$payload" TEMP="$payload" TMP="$payload" XDG_CACHE_HOME="$payload/cache" \
  PYTHONPYCACHEPREFIX="$payload/cache" COVERAGE_FILE="$payload/.coverage" \
  OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  "$(git rev-parse --show-toplevel)/.venv-linux/bin/python" -B -u -W error "$bridge/audit_v15_1/regression.py"
cmp "$bridge/audit_v15_1/guarded_regression_receipt.json" "$payload"/v151_*/regression.json
```

Review the files, then record release of the disposable allocation with `codex-scratch release "$payload" --reason 'Guarded regression reviewed'`. The durable receipt omits timings and random signature material. It includes source and image hashes plus a digest over the sorted relative boot names and packet and serial SHA-256 pairs. A changed toolchain or fixture can change those bytes. This run used GCC 15.2.0.

```text
FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: V15.1 hardening
CORE_TARGET: checkable guest answers, atomic stages and verifiable restoration
BRANCH_STATUS: OPEN
carrier: catalytic_tape
geometry: 4096 occupied words with an eight-word routing bus
tape-native loop: initialize, perturb, read, undo and check independent SHA-256
repro: python -B -W error audit_v15_1/regression.py with managed TMPDIR
hardware dependency: none beyond QEMU/KVM
```
