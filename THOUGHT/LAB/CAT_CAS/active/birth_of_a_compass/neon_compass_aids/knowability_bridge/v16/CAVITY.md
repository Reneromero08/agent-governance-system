# A checked Bethe and belief propagation loop on occupied tape

The [optional native solver](run_cavity.py) delivered **1.599× revision 2 throughput across 15 unseen packets** and **1.590× on 13 more** with the dense layout. The prefix layout reached **1.583×** on the second panel and used **62.70% fewer bytes of mutable legacy static arrays** than revision 2. All three layouts pay for 327,680 bytes of expanded read-only tables. The gains concentrate on problems that run many sweeps. Several easy cases got slower.

The [endurance test](cavity_chain.json) passed one million consecutive native calls on one tape. A second run reproduced the ordered SHA-256. Each call performs one Bethe stage followed by one reinforced belief propagation (BP) stage. These are small numerical calls in a native test harness. Guest timing, a million router dispatches and live guest regression remain open.

## Try a formula

Use the repository Python on Linux x86-64 with GCC and libLLVM 21.1. From the Lab root, run the two sides of the first pipeline to generate and independently verify a direct OP4 answer.

```bash
v=CAT_CAS/active/birth_of_a_compass/neon_compass_aids/knowability_bridge/v16
py="$(git rev-parse --show-toplevel)/.venv-linux/bin/python"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
set -o pipefail
nice -n 15 ionice -c 3 "$py" -B -W error "$v/run_cavity.py" --op 4 --demo cube |
  nice -n 15 ionice -c 3 "$py" -B -W error "$v/run_cavity.py" --op 4 --demo cube --verify -
printf 'p cnf 4 1\n1 -2 4 0\n' |
  nice -n 15 ionice -c 3 "$py" -B -W error "$v/run_cavity.py" --op 11 --layout prefix --dimacs -
nice -n 15 ionice -c 3 "$py" -B -W error "$v/run_cavity.py" --op 22 --layout bitmap --demo cutoff
```

The runner accepts DIMACS triples with distinct variable indices. OP4 takes 3 to 600 variables and at most 4,096 clauses. Its starting soft values come from SHAKE-256 of `cv4` followed by the canonical signed 16-bit little-endian literals. OP11, 14, 22, 24, 29 and 40 retain the [previous input format](MULTIPLICITY.md) through 520 variables and 3,200 clauses. The default layout is dense. Choose `bitmap` or `prefix` for the smaller banks. `--demo fan` works on the six K₂ operations. `--demo cutoff` exercises OP22, 24, 29 and 40.

A verified zero count returns `SAT`. A positive count returns `UNKNOWN`, even for the complete contradiction cube with one unavoidable violation. The direct CLI replays OP4 with the [Python integer model](cavity_oracle.py), including both diagnostics. The K₂ paths use the existing independent witness and binding checks. The CLI's Python OP4 replay adds time beyond the benchmark receiver.

## How the occupied path works

For each variable let `T` denote its unknown starting word and `S` the sum of current incident messages. Start each stage with zero messages. Write only the modular change `new - old` at each endpoint. The physical word then holds `T + S` throughout the asynchronous pass. For the starting field `H`, store the offset `H - (T + S)`. Reading the live word plus this offset gives the current field after all earlier updates.

Read all three fields and old messages before writing any of the three updates, even for repeated endpoints. Keep the original alternating traversal, signed shifts, truncation toward zero, temperature schedule and first-best tie rule. At sweep end the identity

```text
S_new = S_old - H_start + H_end
```

gives the new total without another incidence scan. The [checked build](cavity_guard.py) *does* spend a separate scan on verification. It reuses the dead field offsets to sum the stored messages independently and compares every coordinate. An inconsistency latches an error for the rest of the call. At stage end subtract every final message from its endpoint. The differences telescope even with an early solution. This inverse uses the message array independently of the running totals.

The original bit-flip diagnostic temporarily flips bits at `T + theta` on the diagnostic tape. Subtracting `S` in the temporary phase shift preserves that exact coordinate on occupied tape. The skip diagnostic leaves the original final phase encoded. A separate stage control adds one to a primary tape word after the message inverse, before the restoration check. A readout resolves a witness, so this is an OFF-FRAME engineering result.

The generator uses only the original 257 knots per function. It enumerates their integer interpolation, including the saturation limits. The selected tables use 65,536 signed indices each for tanh and atanh and 32,768 nonnegative indices for the log. All reachable scalar inputs were checked against the original C, including saturation. The damped messages never exceed the larger endpoint bound 16,986. A variable can receive all 12,288 incidences, so its absolute sum is at most 208,723,968. Even counting old and new messages separately bounds the tanh argument by 417,506,969. The largest scaled pair product is bounded by 1,073,676,289. The [ledger](cavity_frontier.json) recomputes these limits. Tape arithmetic uses unsigned 32-bit wraparound. Signed shifts and conversions follow the tested GCC x86 targets.

## What the measurements support

The [search](cavity_search.json) tried four table sizes with and without occupied accumulators on four training shapes. Among live-tape schedules within 3% of the fastest median it preferred the smallest table. The full signed tables won before the six new leaf shapes ran. On those shapes the occupied loop reached 1.950× revision 2, the clean-accumulator comparison reached 2.093×, and the occupied loop with original interpolation reached 1.024×. The clean comparison still pulses the phase words. These leaf timings exclude the additional per-sweep sum check.

The [first complete panel](cavity_time.json) used four balanced orders. It includes two difficult OP4 jobs, six difficult K₂ jobs and seven easy jobs. Each difficult job contains a full sign cube so a lucky early solution cannot hide work. Across the panel, the median verified time fell from 4.307 s to 2.691 s. Paired speed ratios ranged from 1.594× to 1.603×. The six difficult K₂ jobs reached 1.618×. Disabling only the independent sum scan reached 1.732× across the panel. The extra check costs about 8.2% versus that ablation.

The [second panel](cavity_tradeoff.json) used six balanced orders on a different direct OP4 input and twelve fresh K₂ inputs. Values are medians of the ratio of summed revision 2 times to summed candidate times within each round. Columns measure different subsets of that same panel.

| Implementation | All 13 | Six hard K₂ | Six easy K₂ | OP4 |
| --- | ---: | ---: | ---: | ---: |
| Previous grouped dense | 0.992× | 0.995× | 0.911× | 1.002× |
| Checked dense | 1.590× | 1.632× | 0.930× | 1.747× |
| Checked bitmap | 1.591× | 1.624× | 1.021× | 1.666× |
| Checked prefix | 1.583× | 1.623× | 0.936× | 1.766× |
| Checked prefix, original interpolation | 0.967× | 0.968× | 0.915× | 0.978× |

The no-table control loses even though it uses the same grouped pivot products and compact solver. This is evidence for specializing the nonlinear arithmetic. The measurements do not justify a universal speedup or a strict ordering among the three table layouts. The prior [repeated-pair improvement](MULTIPLICITY.md) concerns another family. This loop still uses linear work per sweep in variables plus clauses.

The clock includes host admission, buffer setup and guards, actual callback, internal checking on the guarded variants, both numerical diagnostics, serialization into memory, full primary comparison, parsing and witness checking. The raw and optimized callbacks both gain one identical host dispatch case for OP4. Control comparisons check every serial byte, the complete primary and the complete diagnostic tape outside that clock. Construction, table expansion and compilation are separate. The first panel's checked host build took 2.56 s. Peak process RSS was 512,992 KiB there and 527,848 KiB on the second panel, including Python, held inputs and multiple compiled engines. External compiler processes are excluded. The ratios concern repeated use of built code. They exclude guest startup, COM1 and full router recovery.

## Space and the cost of recovery

| Legacy translation unit | Mutable static array bytes | Bank bytes included | Reduction vs revision 2 |
| --- | ---: | ---: | ---: |
| Revision 2 | 18,425,908 | See [prior allocation](BASIS.md) | 0% |
| Dense | 10,775,406 | 9,715,680 | 41.52% |
| Bitmap | 7,394,022 | 6,334,296 | 59.87% |
| Prefix | 6,873,254 | 5,813,528 | 62.70% |

These are GCC i386 `.comm` totals from the [preflight](cavity_guest_plan.json). The original cavity arrays occupied 62,352 separate bytes. The 32,976-byte new workspace shares the matrix bank after its last use. A four-byte error flag remains outside the bank, saving 62,348 bytes versus each previous layout. Each new solver still needs per-variable clean field offsets and sums, which together can encode preimage information. Removing a separate 2,400-byte preimage array does not establish a zero-shadow computation.

At the start of a sweep the clean offset is `H - T - S` and the clean accumulator is `S - H`. Negate their sum modulo 2³² to recover `T` exactly. This is a direct counterexample to using the absence of an array named `base` as a measure of zero-shadow storage.

There is a narrow lower bound on further compression. Suppose a decoder must recover a sum `s` from one occupied word `T + s` and a clean auxiliary state, with arbitrary initial `T` and no access to messages, other cells or inputs. For each distinct allowed residue `s`, choose `T = -s`. The decoder sees the same zero word each time. Its clean states must therefore distinguish all allowed sums, costing at least `ceil(log2(number of distinct sums))` bits. This applies only to that isolated decoder. A solver can revisit incident messages, exploit correlations or change its representation. The argument gives no general clean-space times catalytic-space bound.

Charge 327,680 bytes of additional read-only values to every selected layout before alignment and other code changes. Retain two 16,384-byte tapes, the 16,384-byte rollback snapshot in the registry, the 262,144-byte reserved stack and all other modules. The compiler estimates 96 bytes for the main cavity frame and 72 for the specialized sweep. The largest single legacy frame is 17,400 bytes or less. Linked size, actual guest peak memory and whole-program reduction await the live gate.

## Why an exact tape is insufficient

On seed 1967784736, omitting the first endpoint in both scatter and inverse left the final tape exact while changing the intermediate count from 3 to 2. Both runs ended at 2 violations. Omitting only the inverse left a changed tape word at the stage boundary. The [step tests](check_cavity_steps.json) compare 80 cases per variant across four table choices and two schedules. They check the complete signed message history, fields at readout, spins, totals, prior, reinforcement, live words and stage closure against an independent rescan. They also compare outputs and the full diagnostic tape to the original C. The observer recorded 1,002,124 words per variant.

The [integrated checks](check_cavity.json) cover all three layouts on 39 historical jobs, 12 corrected count fixtures, 27 further packets, nine standalone OP4 oracle cases and 126 malformed bodies. OP4 admission now requires exact payload length and in-range nonzero literals. The seven clients all require explicit completion. OP14 uses a sentinel above the maximum possible violation count. The native stage harness tests 22 new fault cases and repeats 20 earlier controls. In every case the dispatcher refused the stage, restored the complete primary tape including the bus, and passed a clean retry. The median new refusal took 18.71 ms including solver work before refusal. The maximum took 70.56 ms. The harness checks the disposable diagnostic tape separately.

The tests cover specific faults. A consistent wrong message equation could pass the independent sum check, and a different witness can have the same count. The Python arithmetic, original C comparisons and negative controls address different failure classes. No universal absence of silent errors follows.

## A million consecutive native calls

The [continuous harness](cavity_chain.py) feeds each accepted result into the next seed and tape offset. Each call uses nine variables, eighteen triples including the complete sign cube, one temperature, three Bethe sweeps and nine BP sweeps. The 3,992 starting offsets cover the first 4,000 words and leave the bus and upper reserved area untouched. All offsets were visited. The packed answer changed on 999,651 of 999,999 transitions.

Every sweep checked the actual word against the initial word plus the incidence sum. Every one of the 12 million sweeps ended with at least one changed word. Every one of the two million stage closures checked all borrowed words. Every call compared all counts and spins with the frozen numerical leaf, then compared all 4,096 words of *both* tapes with an independent baseline. Python independently recomputed 139 samples, including the last one. After the chain, the native harness replayed the final transition with a test change to one witness sign or one tape bit. In both cases it verified that the solver withheld output, restored the tape and passed a clean retry.

The paired native arithmetic and observers took 13.13 s in the recorded run. Total wall time was 14.21 s including building, sampling and the controls. This harness holds a second reference tape, an immutable baseline and the original leaf's separate scratch. It streams output through a 65,536-byte block of 4,096 records, with Python copies for hashing and inspection. It checks the numerical leaf in a test arena with a single temperature. It does not invoke the guest registry, packet parser or serial transport one million times. The [chain receipt](cavity_chain.json) pins the ordered digest and replay inputs.

## Reproduce

```bash
nice -n 15 ionice -c 3 "$py" -B -W error "$v/cavity_frontier.py"
nice -n 15 ionice -c 3 "$py" -B -W error "$v/cavity_frontier.py" --full --retime
nice -n 15 ionice -c 3 "$py" -B -W error "$v/verify_cavity_chain.py"
```

The first command checks parent receipts, compiler inputs, all recorded ratios and fourteen live native runner cases. `--full` adds the functional, rollback and 32-bit compiler replays. `--retime` checks both new timing panels without selecting a new policy for deployment. The last command repeats every transition and compares the ordered SHA-256.

The [guest gate](check_live_cavity.py) supports `--preflight` offline. With a fresh, current-turn [managed allocation](README.md#reproduce-from-the-lab-root), `--live dense`, `--live bitmap` and `--live prefix` each pair the chosen solver with its compatible registry. Each requires the 222 baseline regression matches, 15 OP57 guards, 21 previous pairs, 12 grouped-product pairs, 15 more pairs, nine cutoff packets, 126 malformed cases and two nested refusals. No new guest boot or Git revision is claimed here.

```text
FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: check the complete signed-triple solver on original, held and negative controls
BRANCH_STATUS: OPEN
OFF_MOONSHOT: full signed-triple solver with witness readout
CARRIER: catalytic_tape
GEOMETRY: two 4096-word tapes, at most 600 variables and 4096 triples
TAPE-NATIVE LOOP: update signed messages in order, unwind each stage and verify the occupied tape
REPRO: nice -n 15 ionice -c 3 repository Python -B -W error v16/cavity_frontier.py --full --retime
HARDWARE DEPENDENCY: Linux x86-64, GCC and libLLVM 21.1 for native checks
```
