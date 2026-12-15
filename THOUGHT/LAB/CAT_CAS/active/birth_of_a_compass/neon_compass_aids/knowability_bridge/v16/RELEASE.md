# Catalytic QEMU V16.0

The [V16 runner](v16.py) builds two guest images from the same modular kernel. The standard image runs the fixed-model queue at full capacity. The wide image adds OP64 for large sparse formulas. Both use the packed solver, the incremental OP56 index and the original 16,384-byte rollback snapshot.

The [release record](v16_release.json) includes the build hashes, all regression comparisons, the independent recovery observations and the individual timing pairs. The [checksum](v16_release.sha256) identifies the saved run. The original V15.1 tests and experimental variants remain available at local AGS revision `54773bc97e8afd245789723d4e6eb9ff178ca10e`.

## Verify the saved run

Run these commands from `THOUGHT/LAB`. They use the Python standard library and start no guests.

```bash
v=CAT_CAS/active/birth_of_a_compass/neon_compass_aids/knowability_bridge/v16
python3 -B "$v/v16.py" --verify
python3 -B "$v/check_v16.py" -v
```

The first command checks source hashes and the record checksum. It reconstructs the expected serial digests for registry queries and rechecks the results and timing calculations. The second command exercises deliberately changed copies of the record in memory, truncated headers and duplicate registry listings. The checksum detects drift. It does not authenticate a publisher or reproduce a guest run.

## Run a guest

Use the Lab’s Linux environment, KVM access, the repository Python, the i386 toolchain and an active managed disk-backed TEMP allocation. The reference check runs once per allocation. The launcher uses the existing noninteractive lab guest and the original serial channel. Historical console output stays with the reference run in Scratch.

```bash
v=CAT_CAS/active/birth_of_a_compass/neon_compass_aids/knowability_bridge/v16
py="$(git rev-parse --show-toplevel)/.venv-linux/bin/python"
payload="$(codex-scratch allocate v16-replay --kind temp --reason 'V16 release replay')"
export TMPDIR="$payload" TEMP="$payload" TMP="$payload"
export XDG_CACHE_HOME="$payload/cache" PYTHONPYCACHEPREFIX="$payload/bytecode"
export V16_TURN_ID="$(basename "$(dirname "$(dirname "$payload")")")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
ulimit -c 0
nice -n 15 ionice -c 3 "$py" -B -W error "$v/v16.py" --demo
```

If Scratch reports several possible owners, supply the active session and turn IDs explicitly to the allocator. The runner verifies the allocation, its owner, the disk filesystem and both priorities before starting a guest.

| Option | What it does |
| --- | --- |
| `--build standard` or `--build wide` | Builds the selected image in Scratch and prints its path. |
| `--demo` | Checks OP57 exposed B and two 4,096-stage sequences. |
| `--packet FILE` | Reads one HOLO 1.4 packet for OP42, 56, 57, 60, 61, 62 or 64. Returns the checked result and the path of the full serial reply. |
| `--reuse NAME` | With a demo or packet, uses the build directory name under the active allocation. Checks the image and build inputs against the saved release before use. |
| `--full` | Rebuilds both profiles, runs the registered suite and all new panels, and writes a fresh record in Scratch. It leaves the saved experiment intact. |

The packet runner chooses the wide image only for OP64. Use the [fixed-model codec](fixed_wire.py), [reversible instructions](reversible.py), [availability maps](occupied_search.py) or [wide packet builder](wide_build.py) to prepare inputs. OP61 emits binary records. Its host verifier checks every result before returning the batch. The raw serial reply contains the complete witnesses for OP64.

## What the guest checks established

| Check | Observed result |
| --- | --- |
| Registered and focused cases | Each profile passed 222 registered cases and 15 additional OP57 cases. 225 replies were byte-identical. Only the 12 predeclared OP42 listings gained descriptors. |
| OP57 feedback | Raw exposed B gave `[0, 0, 0, 0]`. Guarded B gave `[790, 152, 29, 6]` with mask 15. The coupled case used mask 9. |
| OP60 and OP62 | Four separate boots each ran one million consecutive reversible stages. All numerical traces matched. Both permission-aware runs also matched the physical address traces. Six two-module routes and 31 small controls passed. |
| OP61 | 18,055 jobs across 24 accepted batches, including one batch of 16,384. All 16 guard masks matched. Fifteen malformed batches stopped at the expected position. One invalid header and both nested calls were refused. |
| Packed solver | 33 original and 28 further pairs matched the guarded control. Nine cutoff cases, 126 input refusals and two nested refusals passed. |
| OP64 | 23 checked answers comprised 17 SAT, four UNSAT and two UNKNOWN. The connected limit case had 524,287 active variables and as many clauses. Its witness satisfied every clause. The [complete witnesses](wide_confirm.json) remain available. |

In each 237-case comparison, 161 cases used the integrated guest, 41 used its contract and omitted-write control images, 34 retained the registered NE15 image and one retained the four-unit compatibility image. The packet runner exposes a smaller verified interface than the full kernel registry. The standard image has 60 leaf descriptors and two routers. The wide image has 61 leaf descriptors and two routers.

## Why full recovery is the default

[The recovery test](check_moment_guest.py) runs OP55 before OP22 to populate the bus. A test-only observer changes specified words after OP22 and compares the recovered tape before the router resets the bus. OP42 must never execute after the failed stage. The harness independently reconstructs the final tape digest. These tests use three instrumented versions of the packed solver. No observation code is linked into either release image.

| Recovery policy | Exact restorations | Scope |
| --- | ---: | --- |
| Full snapshot | 78 / 78 | Selected for both release images |
| Two-word correction | 36 / 78 | Bounded comparison |
| Correction with regeneration | 48 / 78 | Regeneration requires a verified generator match |

All 234 trials stopped at the intended operation. The bus matched every time and the host accepted zero failed routes. Cases include initial tapes that differ from the generator, changes beyond the two-word guarantee and an omitted recovery write. A refused route can still have a changed tape. The two compact methods remain experimental.

## Speed and space

On 12 matched OP56 inputs the median of paired ratios was **25.09× for guest computation** and **1.11× for the verified call** against guarded V15.1, which uses the revision 2 OP56 source. Separate timing builds measure computation with the guest timestamp counter. Complete calls use uninstrumented images and include packet construction, startup, serial output and host verification. One complete call was slower. Other low-priority Lab checks ran concurrently. The 104.05× [native throughput measurement](OP56.md) applies to a separate high-rank workload.

| Guest | Text bytes | Data bytes | BSS bytes | Space from the end of the image to the primary tape |
| --- | ---: | ---: | ---: | ---: |
| Guarded V15.1 | 532,343 | 16 | 19,503,264 | 46,016,352 |
| V16 standard | 893,559 | 16 | 7,896,960 | 57,262,208 |
| V16 wide | 918,811 | 16 | 54,632,224 | 10,502,368 |

The standard image reduces BSS by 59.51%. BSS excludes code, stack, packet storage, both physical tapes and host verification. The wide solver shares a 52,548,796-byte bank with legacy phases. Its largest packet fits with the checked margin. A 17,765,228-byte maximum OP61 packet needs the standard layout.

## Research limits

The connected OP64 case reaches 1,008.24× the original 520-variable limit on a bounded-degree family. It increases clause count by 163.84×. The result establishes that specific capacity. It does not establish a general complexity improvement. The million-stage results are separate continuous sequences. General 100× verified throughput, a 99% clean-space reduction, 256 operations and universal correctness remain open. Keep the exact inputs, counterexamples and host costs with future claims.

Use literal descriptions of the numerical change, the expected response and the measured outcome in new reports and console messages. Keep historical wire keys and hash-bound source text intact for replay.
