# One workspace for nine serial operations

**The selected 32-bit compiler input saves 7,588,154 static bytes.** Across the six complete solver callbacks, the median native speed ratio was 0.999×. The optional build leaves the production registry and guest launch unchanged. Its [guest plan](phase_guest_plan.json) has passed compiler preflight. Linked size, the guest stack high-water mark, boot parity and QEMU timing remain open.

## What can share storage

[The generated build](phase_build.py) consumes the hash-pinned V10 numerical source, the V11 wrapper and the [in-place Ritz transform](WORKSPACE.md). The [union](phase_store.h) has a 9,715,680-byte basis, an OP10 table, an OP12 table and an OP35 bit array. Only one member is live. This requires serial, non-recursive execution with no return to a suspended leaf.

* OP11 uses the upper bank for its solver. OP14 also uses the first eight rows for deflation. Neither requires a live higher basis.
* OP22, OP24, OP29 and OP40 start from the upper bank's integer input and write the first basis row. [The packed product](phase_product.h) reads a signed basis row directly. The upper bank can now hold rows 16 through 35, which each receive a complete write before a read. The 539,760-byte residual stays separate.
* After all 36 rows have contributed at a coordinate, the first 16 rows receive the eight low/high projection pairs. Once projection finishes across all coordinates, the upper bank can again hold the integer solver and matrix. During extraction, destinations 0 through 7 stay below every later rank's sources. A restart initializes the upper basis anew.

Admission checks run before a storage switch. They check the six solver dimensions, literal ranges and clause lengths, plus table sizes, masks, state counts, transitions and activity lists for OP10 and OP12. The cap on the number of clauses is applied before the length calculation. The registry still checks the OP40 parent capsule.

## Cost and semantics

[The symbol receipt](phase_preflight.json) counts all GCC 15.2 `.comm` symbols in the unlinked legacy unit. Unrelated symbols must remain unchanged. For perspective, the original complete ELF has 19,503,264 B of BSS. The selected saving equals 38.91% of that number, or 41.18% of this unit's arrays. Linker padding, live memory and total host memory are distinct quantities.

| Build | Legacy static bytes | OP11 caller frame | OP22 caller frame |
| --- | ---: | ---: | ---: |
| Revision 2 | 18,425,908 | 7,040 | 16,504 |
| Earlier in-place Ritz | 16,266,868 | 7,040 | 16,536 |
| Direct indices, either plain product | 10,835,674 | 7,040 | 16,504 |
| Row offsets, either plain product | 10,837,754 | 7,040 | 16,504 |

All frame sizes are compiler diagnostics within the original 262,144-byte stack reservation. The two 16,384-byte tapes and full router snapshot remain in the guest design. The selected build pays 2,080 bytes for 520 offsets. Dense plain controls retain both matrices within the same upper bank, so their static reservation is the same.

Pairs with different endpoints occupy upper-triangular order. Both orientations accumulate into the same destination. Diagonal reads are zero and diagonal writes are discarded. Repeated occurrences retain their multiplicity. The plain product keeps its overlap exclusion. The exact product retains the pivot sum and the two crossed updates. A signed basis entry `q` formerly reached each crossed product as `4q`. On GCC/x86 arithmetic right shift, `(w*4q)>>4` equals `(w*q)>>2`. The pivot sum has magnitude at most 9,600 × 131,072. The weighted sum uses 64 bits. Explicit unsigned additions retain the low word. This is an equivalence check for the pinned integer build, with no portability guarantee for arbitrary C overflow behavior.

## Where speed survives

[Selection](phase_search.json) ran all four variants and revision 2 on twelve tuning cases. It minimizes static bytes within 5% of the best geometric mean paired ratio, breaking ties by speed. The winner uses packed products and row offsets. Independent tuple-keyed formulas checked 50,950 output words in 148 controls per implementation, including empty, repeated and extreme signed inputs. Each of the 28 timing inputs also had a full independent answer. Pivot construction, the Python oracle and validation are outside the product clock. Revision 2 includes the exact product's conversion from basis rows.

| Eight fresh cases per product | Median ratio | Range | At 520 variables and 3,200 clauses | Wins |
| --- | ---: | ---: | ---: | ---: |
| Plain | 1.101× | 0.751–1.246× | 1.155× | 5/8 |
| Exact | 1.255× | 0.637–1.494× | 1.340× | 5/8 |

Both lost at 17, 43 and 96 variables. [Full calls](check_phase.json) used 39 distinct jobs across nine leaves, including alternating table and basis consumers, workspace prefill patterns `0x55` and `0xaa`, arbitrary initial arrays, eight bus inputs and two maximum-size jobs. All 39 primary arrays, diagnostic arrays and complete reply byte strings matched the original callback. Standalone primary words were unchanged. Routed calls allowed only declared bus outputs. The diagnostic arrays showed the expected changes in all 39 cases. Witness recounts, capsule commitments, tree errors and 94 malformed-input rejections were checked separately. The two bus settings used different solver problems. They exercise different paths without isolating a causal effect of the bus.

The six paired callbacks used four calls per build per job, around 92–117 variables. Two ratios exceeded one, with the full range 0.975–1.001×. These C clocks include reply construction into a bounded host buffer. They exclude compilation, input generation, resetting the arrays, admission and the independent verifier. The harness retains two 16,384-byte preimages, three guarded 16,448-byte buffers, packet and guarded packet copy, a 96-byte binding and optional bus base per job. Python also holds reference replies, comparison copies, parsed data, source and compiled images. Peak host usage is unmeasured.

## Replay

The [ledger](phase_frontier.json) binds the earlier studies and the raw measurements. The first command below also re-evaluates the independent formulas on all timing inputs. Fresh timings go to standard output and can select a different build. The checked guest plan stays bound to the recorded choice.

```bash
v=CAT_CAS/active/birth_of_a_compass/neon_compass_aids/knowability_bridge/v16
py="$(git rev-parse --show-toplevel)/.venv-linux/bin/python"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
nice -n 15 ionice -c 3 "$py" -B -W error "$v/phase_frontier.py" --full
nice -n 15 ionice -c 3 "$py" -B -W error "$v/phase_preflight.py"
nice -n 15 ionice -c 3 "$py" -B -W error "$v/phase_search.py"
nice -n 15 ionice -c 3 "$py" -B -W error "$v/check_phase.py"
nice -n 15 ionice -c 3 "$py" -B -W error "$v/check_live_phase.py" --preflight
```

After [managed Scratch setup](README.md#reproduce-from-the-lab-root), the [live gate](check_live_phase.py) uses `"$py" -B -u -W error "$v/check_live_phase.py" --live`. It requires the original images, 222 packet and serial matches across six builds, 15 guarded packets, 19 standalone pairs, two interleaved router pairs, 94 standalone refusals, two late-invalid programs rejected before execution and measured linked sizes. None of those new guest checks is recorded as passed.

```text
FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: preserve arbitrary primary tape words while reducing static workspace
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite compiler and callback evidence
carrier: catalytic_tape
geometry: 4096 primary and diagnostic words, 36 shared basis rows
tape-native loop: compute, uncompute, check primary and diagnostic bytes and independently verify each result
repro: repository Python -B -W error v16/phase_frontier.py --full
hardware dependency: none for the ledger
```
