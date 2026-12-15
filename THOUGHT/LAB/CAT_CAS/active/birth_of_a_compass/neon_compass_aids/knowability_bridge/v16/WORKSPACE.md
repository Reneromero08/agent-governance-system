# Workspace experiments for V16

Two optional builds reduce specific allocations in the verified kernel. Neither is selected for delivery. The [frontier](frontier.json) still records the measured builds. The [offline ledger](research.json) keeps these experiments separate until a live replay passes.

| Allocation | Current | Candidate | Remaining cost |
| --- | ---: | ---: | --- |
| Stage rollback array | 16,384 B | 4 B seed | Eight live bus words on the stack. GCC's stage estimate grows from 176 to 224 B, including that copy. |
| Lanczos restart vectors | 2,159,040 B | Separate array removed | The 9,715,680 B basis remains. Two helper frame estimates are 80 and 48 B. A solve can finish before all eight ranks are needed. |

The 99% objective is for the complete clean workspace. The first change uses 36 B of explicit recovery state instead of 16,384 B, a 99.78% reduction for that state. Counting the whole stage frame plus those static symbols gives 16,560 B and 228 B respectively, or 98.62% less. This comparison excludes caller and callee frames. The 262,144 B stack reservation already includes stack use. The second change removes an array equal to 11.07% of the original 19,503,264 B BSS. These figures come from separate 32-bit assembly builds. Actual ELF layout, peak live memory and whole-guest timing remain unmeasured for both.

## Rebuild a known seeded tape

The V15.1 kernel initializes the 4,096 primary words with a fixed 32-bit linear congruential generator. Cells 4,000–4,007 carry the mutable bus. All successful stages must preserve the rest. The [specialization](seed_build.py) keeps the packet seed in the registry and saves the actual eight bus words locally. Existing bus metadata, router history, completion count and write-mask checks stay in place.

Before the leaf runs, the [recovery code](seed_restore.h) enumerates the expected work and reserved words. A mismatch refuses entry without modifying the supplied state. The post-call check repeats that enumeration. On an accepted stage, the clean work digest can be reused. A work mismatch still hashes the observed words for diagnosis. Every failure after entry triggers regeneration of the primary tape with the saved live bus grafted back in. Every repair store is read back. As in the prior kernel, the separate diagnostic tape is outside the primary restoration contract.

The seed and bus uniquely determine every admitted entry state. Under the existing single-writer and trusted-metadata assumptions, exact comparison establishes the same preimage for the next successful stage. Regeneration costs Θ(number of cells) on failure. The two scans cost linear time on success. This scheme rejects arbitrary dirty inputs outside the generator family. The 32-bit seed is an explicit compressed backup. The [two-step counterexample](REVERSIBLE.md#why-keep-the-two-original-words) shows why a correct final digest alone is inadequate.

The C++20 harness evaluates the actual dispatcher expressions with a test callback and private tape arrays. It removes volatile for constant evaluation and uses distinct hash markers to test digest selection. Four seeds cover 156 combinations of native, legacy and payload-bound calls. The cases include incorrect entry states, changes to work words or reserved words, replacement of every tape word, writes outside the bus mask, a changed saved bus word, missing and duplicate completion and exit from pipeline mode. Every case checks all 4,096 final words against a separate Python initializer. The harness detected all four intentionally omitted repair writes. [Harness](check_seed.py) · [Compiler receipt](seed_receipt.json)

## Reuse the consumed Lanczos basis

The frozen legacy unit reserves 36 × 134,940 signed 16-bit values for the largest basis. Its byte count is 9,715,680 even though an old source comment says 7.55 MB. Four operations consume it in the same way. OP22, OP24, OP29 and OP40 each compute eight projected vectors, normalize each and copy retained rows back at restart. OP14 uses the additional eight-row array for deflation in a separate call.

The [in-place projection](ritz.h) preserves the dot order, 64-bit accumulator, shift by 12, integer square root, scale rounding and clipping. For each coordinate it first reads all 36 entries and computes all eight unnormalized projections. It stores their 32-bit representations as low and high halves in the first 16 consumed rows. Each projected value contributes to its own norm. The maximum dot magnitude for a signed 32-bit coefficient and 16-bit basis is bounded by 36 × 2⁴⁶, which fits in a signed 64-bit accumulator. Conversions, signed right shifts and unsigned norm accumulation follow the pinned GCC/x86 semantics. These comparisons establish parity with that fixed-point calculation, without asserting exact real-valued eigensolutions.

Ranks are extracted in increasing order. At rank r, rows 2r and 2r+1 are read before storing the normalized value into row r. Future ranks read only rows at least 2r+2. When r is zero the write follows both reads of that coordinate. All later restart basis rows are initialized again before use. OP14 writes each deflation row before reading it on a later iteration. Its use of the same basis assumes serial, non-recursive calls.

The [build script](ritz_build.py) transforms a hash-pinned compiler input and leaves the V10 source unchanged. It replaces signed left shifts of negative projected values with multiplication by four in the four affected loops. Products fit in 32 bits. Admission checks validate the five operations' sizes, clause lengths and one-based literals before reading any clause. OP40 also retains its capsule check. This optional build tightens the accepted input domain.

For a full cycle both approaches perform eight length-36 dots per coordinate. The candidate front-loads the work. If rank zero solves the problem immediately, the projection can do eight times the dot work of a lazy first-rank evaluation. That is an arithmetic count only. Future timing should separate early exits and genuine restarts.

[Compiler comparisons](check_ritz.py) matched all 15,608 retained words and the corresponding solver inputs, plus 40 input checks. The [receipt](ritz_receipt.json) also records a NumPy model at 17, 144 and 520 variables. At the maximum size the host compared 1,079,520 retained words and every unnormalized projection before clipping. The host uses clean reference arrays and temporaries. It does not model guest memory pressure.

## Replay from the Lab root

```bash
v=CAT_CAS/active/birth_of_a_compass/neon_compass_aids/knowability_bridge/v16
py="$(git rev-parse --show-toplevel)/.venv-linux/bin/python"
python3 -B "$v/research.py"
python3 -B -W error "$v/check_seed.py"
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 nice -n 15 ionice -c 3 "$py" -B -W error "$v/check_ritz.py"
"$py" -B -W error "$v/check_live_seed.py" --preflight
"$py" -B -W error "$v/check_live_ritz.py" --preflight
```

Use the [managed environment](README.md#reproduce-from-the-lab-root) before either live command. Each script regenerates the stock controls and requires matching exit codes and serial bytes for the 222 regression and 15 guarded packets.

```bash
"$py" -B -u -W error "$v/check_live_seed.py" --live
"$py" -B -u -W error "$v/check_live_ritz.py" --live
```

The [seeded gate](check_live_seed.py) compares stock hashing, exact snapshot comparison and reconstruction in all six timing orders. The [Ritz gate](check_live_ritz.py) adds 12 paired packets and five expected refusals. The pairs exercise both independent and interleaved consumers. An eight-clause truth table forces at least one violation for every assignment. The gate recomputes violation counts directly from the returned witness, checks the cross-wall capsule and requires byte parity with the stock image.

```text
FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: measure deterministic rollback and numerical workspace reuse
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite compiler experiments on restricted input families
carrier: catalytic_tape
geometry: 4096 primary words plus the existing guest solver buffers
tape-native loop: preserve solver input, compute, restore, verify and recover on refusal
repro: python3 -B v16/research.py
hardware dependency: none for the compiler checks
```
