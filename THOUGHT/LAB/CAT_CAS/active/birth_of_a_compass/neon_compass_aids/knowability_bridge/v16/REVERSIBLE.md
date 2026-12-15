# A million reversible transitions on occupied words

**[V16.0 guest results](RELEASE.md)** Both integrated OP60 sequences reached one million consecutive stages in QEMU. The host independently matched each complete trace. The study below records the separate experimental builds.

**The continuous host run matched a separate instruction interpreter on all 1,000,000 transitions.** All 4,096 tape words returned to their original values. The reverse replay recovered the exact starting pair and route state. The [guest implementation](reversible_guest.c) is an optional research build. A single continuous QEMU run remains unverified.

| Contract | Observation |
| --- | --- |
| [Host run](reversible_receipt.json) | All 4,000 work positions visited, 415–580 visits each. One tape throughout. The last 96 words stay outside both address calculations. |
| Numerical check | Each of the 16 programs contains 32 alternating shears. All 32,000,000 operations were independently interpreted. Both outputs and the two touched words were checked at every step. |
| Reversal | The initial state was `3634510113, 989338655, 3844847819`. The final state was `4048017814, 2560867580, 3040517101`. The inverse recovered the initial state without consuming the checkpoint log. |
| Controls | 1,536 edge cases agreed. All 3,072 input or inverse omissions were refused and rolled back. Aliased addresses and a singular map were refused. |
| [Compiler check](reversible_compiler.json) | Twenty independent blocks of 50,000 steps agreed at each endpoint and closed the complete tape. The single constant expression exceeded the compiler's 1 GiB memory limit. |
| [Callback checks](chain_callbacks.json) | Six successes, 12 malformed inputs, two omitted operations and one late failure. The mock receiver checked every result byte. All 594 field edits and removals were rejected. |

The workload SHA-256 is `62026144ebc0f5c8256d21e279d60149c28b5e49a9860f70a7e59ffd97ef19d3`. The trace SHA-256 is `699179f3c951b10b54aa92165f305ed8e3616d301f67ffb4adb8793262ac6834`.

## What the kernel does

The [instruction format](reversible.py) alternates `x += k*y` and `y += k*x` in the ring of integers modulo 2³². The [compiler](reversible.h) composes rows in forward order and checks all four coefficients by reverse-order column composition. It requires determinant one. The 16 matrices therefore have exact inverses over this ring. The route generator is a reversible 32-bit xorshift with shifts 13, 17 and 5. State bits select one matrix and two distinct occupied words. This route is independent of tape contents.

Let `d` denote the borrowed pair, `v` the input and `M` the selected matrix. The guest computes `M(M⁻¹d + v) = d + Mv` in the occupied cells. Subtracting the saved pair recovers the result. It then computes `M(M⁻¹(d + Mv) − v) = d` and reads both cells back. The outcome must equal a direct matrix product. A mismatch restores both saved words and refuses the result. On the success path the saved pair is used only for subtraction and checking. This proves exact closure for the stated arithmetic and single-writer model. The induction also relies on the route bounds and the absence of writes elsewhere.

The [guest loop](reversible_chain.h) hashes one little-endian triple of 32-bit words per stage in route-state, x, y order. The host checks the entire ordered trace, step count, terminal values, packet binding and tape hash. Each inner stage is a two-word operation. The million transitions share one leaf call. They do not establish a million arbitrary router calls, a million distinct programs or a general catalytic advantage.

### Wire and space

The standalone payload contains ASCII `R601`, followed by the step count, program length, initial route state, x and y as five little-endian unsigned 32-bit words. The remaining bytes are exactly 16 equal-length arrays of 32-bit coefficients. The count must be 1–1,000,000 and the length 1–128. The route state must be nonzero and at least one coordinate odd. The test-only external registration hook uses opcode 60 and cannot be linked together with the NE15 hook.

For length 32 the payload occupies 2,072 B, plus the 64-byte packet header. The compiled maps occupy 256 B. The SHA-256 stream state occupies 104 B and processes 12,000,000 B for the million-stage case. The callback result occupies 48 B. Two original words occupy 8 B for checking and recovery. Registers, other locals, stack frames, compiler spills and compressor scratch are additional. The guest retains its full BSS, reserved stack, diagnostic tape and router snapshot. The application borrows two cells at once and may visit 4,000 distinct cells.

The [Python model](reversible.py) also keeps the full original tape, hit counts, checkpoints, coefficients, reference state and digest objects. Its forward and reverse intervals were 6.335 s and 0.703 s in one run. The forward timer includes the numerical interpreter and per-step checks. The final full-array comparison falls in the reverse interval. The final tape hashes and JSON formatting are outside these intervals. No peak live-memory claim follows.

## Faster independent verification

[Forty policies](chain_search.py) competed on 36 tuning shapes. The winner computes a matrix by interpreting both basis columns when there are at least 64 steps. For shorter jobs it interprets each instruction. Each alternative parses the same input and hashes every output pair. Preparation of inputs and the final comparison between methods are outside the timer.

The [timings](chain_search.json) cover six paired trials per held-out shape. The selected verifier won 27 of 42 shapes. The median ratio was 1.029× and the geometric mean was 1.648×. The range was 0.965–17.737×. On one additional replay of the known million-stage workload the times were 3.439 s and 0.546 s, or 6.302×. This last comparison used a fixed order. It measures only Python verification. The [live test](run_reversible.py) deliberately runs both verifiers before it accepts any successful response.

For P programs of m instructions each and N transitions, linearity reduces repeated numerical replay from Θ(Nm) to O(Pm + N) word operations with O(P) matrix storage beyond the input. At fixed P and increasing m and N, the saving comes from reuse. An ordinary clean implementation can use the same optimization and avoid all tape traffic. The full interpreter used for validation still costs Θ(Nm). This argument does not address the unrestricted clean-space × catalytic-space question.

## Why keep the two original words

A [counterexample](shadow_control.py) replaces the independent preimage with the difference between the observed forward and restored values. Omitting the input translation while retaining its inverse gives an apparently correct difference of `Mv`, even though the tape has changed by `−Mv`. At initial route state 11,389 the first two routes reuse word 3,450. The two displacements cancel.

On tape seed 17, word 3,450 goes from 4,125,095,398 to 4,125,095,397 and back. The [full trace and final tape](shadow_control.json) match the clean run. The first boundary is dirty. Five tape seeds reproduced the failure. This rejects that checking strategy. It leaves other methods open. See [seeded recovery](WORKSPACE.md) for a restricted alternative.

## Replay from the Lab root

```bash
v=CAT_CAS/active/birth_of_a_compass/neon_compass_aids/knowability_bridge/v16
python3 -B "$v/research.py"
nice -n 15 ionice -c 3 python3 -B "$v/reversible.py"
python3 -B "$v/check_reversible.py"
python3 -B "$v/check_chain.py"
python3 -B "$v/shadow_control.py"
nice -n 15 ionice -c 3 python3 -B "$v/chain_search.py"
py="$(git rev-parse --show-toplevel)/.venv-linux/bin/python"
"$py" -B -W error "$v/run_reversible.py" --preflight
```

The compiler checks remove volatile qualifiers only in the C++20 constant evaluator. The callback check substitutes a receiver and an exact word comparison for the outer tape hash. It executes the actual streaming SHA arithmetic on the result triples. Firmware variants also compile to 32-bit assembly with volatile accesses intact.

With the [managed environment](README.md#reproduce-from-the-lab-root) the pending command is `"$py" -B -u -W error "$v/run_reversible.py" --live`. It checks 31 boots across four images, including both routers with a populated bus and two continuous million-stage jobs. The second uses a new seed and 127 shears. It saves a receipt only after every check passes.

```text
FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: verify a continuous chain of one million occupied-pair computations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: restricted linear program family
carrier: catalytic_tape
geometry: two words selected from a 4000-word prefix
tape-native loop: disturb, recover, uncompute, compare and advance
repro: python3 -B v16/research.py
hardware dependency: none for the host model
```
