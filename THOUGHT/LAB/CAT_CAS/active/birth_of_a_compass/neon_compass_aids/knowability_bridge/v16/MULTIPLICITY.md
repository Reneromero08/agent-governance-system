# Compile repeated pivot pairs once

The [checked native solver](run_multiplicity.py) groups repeated endpoint pairs before applying either integer K₂ product. It keeps every original clause for the cavity solver, witness check and diagnostic tape. This is useful for repetition-heavy inputs. On twelve [matched complete jobs](multiplicity_time.json) the dense grouped build reached **1.100×** revision 2 in verified throughput. The six repeated jobs reached **1.321×** together. The six fresh-triple jobs reached **1.004×** together.

Two synthetic five-variable jobs dominated the individual wins. OP11 reached **115.38×** and OP22 reached **208.55×** with independent verification. Both repeat only two triples. These are finite native results for that family. The general 100× objective and guest performance remain open.

## Run a formula

The first example sends a complete answer into a separate verifier. The second runs the corrected cutoff control with the smaller bitmap bank. Use the repository Python on Linux x86-64 with GCC and libLLVM 21.1.

```bash
v=CAT_CAS/active/birth_of_a_compass/neon_compass_aids/knowability_bridge/v16
py="$(git rev-parse --show-toplevel)/.venv-linux/bin/python"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
set -o pipefail
nice -n 15 ionice -c 3 "$py" -B -W error "$v/run_multiplicity.py" --op 22 --demo fan |
  nice -n 15 ionice -c 3 "$py" -B -W error "$v/run_multiplicity.py" --op 22 --demo fan --verify -
nice -n 15 ionice -c 3 "$py" -B -W error "$v/run_multiplicity.py" --layout bitmap --op 29 --demo cutoff
```

Use `--dimacs FILE` or `--dimacs -` for a DIMACS file or standard input. The reader accepts 3–520 variables, 0–3,200 signed triples and three distinct variables per clause. Repeated clauses are allowed. Choose `--op` from 11, 14, 22, 24, 29 or 40. The `fan` demo uses two ordered positive triples with one common variable. The timing panel also shuffles the literal and clause order. The `cutoff` demo exercises the [witness guard](BASIS.md) on OP22, OP24, OP29 or OP40.

| CLI layout | Product | 32-bit legacy static bytes | Verified rate vs revision 2 |
| --- | --- | ---: | ---: |
| `dense` | Selected grouping on the dense shared bank | 10,837,754 | 1.0997× |
| `bitmap` | Selected grouping on the bitmap bank | 7,456,370 | 1.0876× |
| `prefix` | Selected grouping on the prefix bank | 6,935,602 | Untimed, checked on the same jobs |
| `control` | Dense shared bank without grouping | 10,837,754 | 0.9761× |

All four include the new raw fallback and packet recount on OP22, OP24, OP29 and OP40. The compact variants additionally check stored rows and projected words. The host independently checks witness counts on all six operations and validates the genesis-derived capsule on standalone OP40. A zero residual gives SAT. A positive residual gives UNKNOWN. The answer checker verifies the input binding, witness and score. It cannot attest to the executing machine or authenticate intermediate state. The runner is opt-in and the original guest remains unchanged.

## Why grouping preserves both integer products

For pivot `a` each clause contributes an occurrence of a pair of other endpoints and a sign. Let `d` be its degree with multiplicity and `g` the number of distinct unordered endpoint pairs. The [compiler](multiplicity_product.h) counts positive and negative occurrences of each pair separately. The weight still uses `d`. The simple product uses `max(1, floor(512/(d+4)))`. The exact product uses `max(1, floor(1024/(d+2)))`.

For groups A and B, let `p` and `r` count positive and negative occurrences. The number of same-sign combinations is `pA pB + rA rB`. The number of opposite signs is `pA rB + rA pB`. For each permitted directed contribution the implementation multiplies these counts by the **separately rounded** positive and negative products. If `F(x) = floor(x/4)`, then `F(1) + F(−1) = −1` while `F(0) = 0`. Combining signs before rounding would silently lose that unit. The simple product applies the original signed low-word rule and shifts by five. The exact product uses the 16-bit row and shifts by two, equivalent to the original factor of four and shift by four.

The simple product excludes pairs sharing an endpoint. It adds all three partitions for disjoint pairs. For the exact product, reversing one pair merely permutes the two crossed terms. A diagonal input is zero and diagonal output is discarded. For identical distinct-endpoint pairs the first cross vanishes and the second contributes twice to one cell. Within one group use `choose(p,2) + choose(r,2)` and `p r` as the two multiplicities. The signed pivot sum `S` uses `(p−r)X` for each group, where `X` is four times its row value. Its direct update contributes

```text
p floor(w (S−X) / 32) + r floor(−w (S+X) / 32).
```

Every occurrence with the same pair and sign has the same excluded self term. Regrouping additions modulo 2³² preserves the low word. The [independent checker](multiplicity_limits.py) retains ordered endpoint orientations and signs, enumerates ordered pairs, removes the self occurrence, halves the doubled sum and checks every coordinate. It expands the packed records back to the original incidence multiset. All four policies passed [78 cases](multiplicity_limits.json), including complete aliasing, 9,600 occurrences at one pivot, both signed extremes and values near degree cutoffs. Cross-build comparisons concern the pinned GCC/x86 integer behavior.

## An input-dependent asymptotic improvement

Count word operations with sufficient width for indices, counts and signed intermediates. Let `P=n(n−1)/2`, `m` count clauses and `dₐ,gₐ` denote the above counts for each pivot. Direct addressing uses the already allocated matrix. Each pivot clears only the dictionary slots it will read, visits each occurrence a constant number of times and forms at most `gₐ` groups. The initialization and packing time is `O(n+m)` since `Σ dₐ=3m`.

The chosen route groups when `dₐ≥8` and `2gₐ≤dₐ`. Any nonempty pivot left ungrouped has `dₐ≤7gₐ`. Thus its original pair loop still costs `O(gₐ²)`. A grouped pivot scans the groups once and then their pairs. Output initialization costs `O(P)`. For one product including preprocessing the bound changes from `O(P+n+m+Σ dₐ²)` to **`O(P+n+m+Σ gₐ²)`**. The maximal order is unchanged when all pairs are distinct.

For a strict separation take `t` copies each of triples (1,2,3) and (1,4,5), with any literal order or signs. The five degrees are `2t,t,t,t,t`. The original loops inspect `choose(2t,2)+4 choose(t,2)=4t²−3t` pairs. At the common pivot alone, `t²` pairs have disjoint endpoints. After grouping there is one distinct pair of groups at that pivot, and one group at each of the others. Only input parsing and compilation grow with `t`. With fixed `n=5` this product including preprocessing changes from **Θ(m²) to Θ(m)**. Subsequent products can reuse the packed records. The proof concerns this family in a word model extended to larger counts. The concrete build caps `m` at 3,200. The bound makes no claim about solving arbitrary SAT instances, lowering the general clean-space × catalytic-space barrier, or speeding every part of the solver.

## Time and space accounting

The [selection panel](multiplicity_search.json) compared four grouping policies on nine shapes, with a separate search score for each numerical path and a combined geometric mean against the previous shared layout. Each clock includes one pivot setup and four products. The half cutoff won at 5.015×. On nine further shapes the geometric mean was 7.727× for simple and 8.506× for exact. On the first three, with fresh triples, it was only 0.970× across both paths. All 148 earlier product controls were replayed. For 34 of the 36 new product cases an independent occurrence-based oracle ran. Both paths of the largest repeated timing case used exhaustive revision-2 C evaluation. The separate boundary tests also cover maximum-size formulas with their own ordered-pair oracle.

The complete [timing panel](multiplicity_time.py) then used twelve other inputs, with four balanced execution orders. The following rates are medians of paired revision-2 time divided by grouped dense time. Each row for repeated triples has a corresponding control on fresh triples, with different dimensions. The two groups illustrate different workloads. Their ratio does not isolate repetition as the only causal factor.

| Op | Repeated input (variables, clauses) | Verified | C callback | Fresh input (variables, clauses) | Fresh verified |
| --- | ---: | ---: | ---: | ---: | ---: |
| 11 | 5, 3,200 | 115.38× | 601.47× | 80, 380 | 0.986× |
| 14 | 16, 1,433 | 8.29× | 9.56× | 87, 396 | 0.990× |
| 22 | 5, 1,800 | 208.55× | 440.93× | 136, 577 | 0.995× |
| 24 | 32, 1,611 | 9.96× | 11.19× | 176, 754 | 1.001× |
| 29 | 40, 1,800 | 6.03× | 6.61× | 269, 1,157 | 1.008× |
| 40 | 70, 1,880 | 1.03× | 1.03× | 395, 1,900 | 1.003× |

The median full-panel verified totals were 7.130 seconds for revision 2, 7.329 for the ungrouped checked dense build, 6.500 for the grouped dense build and 6.573 for the grouped bitmap build. The dense grouped rate relative to the same checked layout without grouping was 1.127×. OP40 still consumes most of the repeated panel's time. For OP11 with 3,200 repeated clauses, verification took about 1.13 ms compared with 0.28 ms inside the grouped C callback. Independent timing medians need not sum.

The verified clock includes admission, resetting the buffers, complete solver computation including grouping, memory serialization, red zones, packet checks, primary closure, witness recount and capsule validation. Compilation, fixture generation, byte comparison between implementations and retaining additional test copies are recorded or performed outside it. The host process reached 507,316 KiB peak RSS including the interpreter, jobs and four native builds. This excludes separate compiler processes. Per-job copies, two 16,384-byte tapes, another 16,384-byte rollback snapshot, 262,144-byte stack reservation and remaining guest costs are detailed in [the basis report](BASIS.md). The timing omits guest startup, COM1 and router recovery.

The compiler uses the existing 520×520 matrix as a direct-address map and at most 28,800 words of the inactive 134,940-word residual vector. Both become live again after compilation. A singleton occupies one old record. Every other group uses one header plus one record for the two counts, fitting the original space because it replaces at least two records. The cursor's high bit selects packed interpretation. Counts fit in 16 bits, endpoints in 10 bits and the signed pivot sum has magnitude at most 1,258,291,200. The direct weighted product uses 64-bit arithmetic.

The [32-bit preflight](multiplicity_guest_plan.json) found identical static symbol reservations before and after grouping for each layout. The compiler reports 36 bytes for the preparation frame, 88 for grouped application and a largest individual legacy frame of 17,400 bytes on dense or 17,392 on compact. These are single-frame estimates, with linked sizes pending. The grouping improvement reuses previously allocated clean memory.

## Reproduction and scope

The [regression receipt](check_multiplicity.json) covers all four implementations on the 39 historical jobs, 100 malformed packets and 12 cutoff cases. The prefix build matched the other three on the twelve additional jobs. Twenty-four injected failures on grouped stages restored the complete primary tape and passed a clean retry. They cover the projection, residual, missing and duplicate completion, work changes and forbidden bus changes. Faults in every possible grouping intermediate have not been enumerated.

```bash
nice -n 15 ionice -c 3 "$py" -B -W error "$v/multiplicity_frontier.py"
nice -n 15 ionice -c 3 "$py" -B -W error "$v/multiplicity_frontier.py" --full
nice -n 15 ionice -c 3 "$py" -B -W error "$v/multiplicity_frontier.py" --retime
```

The [ledger](multiplicity_frontier.json) validates the source chain, capacities, plans, output checks, ratios and twelve runner probes. `--full` adds the independent numerical tests, compilation and recovery runs. `--retime` replays the product and solver measurements, checking answers while leaving the recorded policy unchanged. The [live gate](check_live_multiplicity.py) accepts `--live dense`, `--live bitmap`, `--live prefix` or `--live control` under the [managed Scratch setup](README.md#reproduce-from-the-lab-root). Each run requires the baseline 222 matches, 15 OP57 guards, 21 prior pairs, twelve new pairs, nine cutoff packets, 100 malformed cases and two nested refusals. No new boot or linked result is claimed here.

```text
FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: replace repeated pivot loops with signed multiplicities at unchanged static array capacity
BRANCH_STATUS: OPEN
OFF_MOONSHOT: full signed-triple solver with witness readout
CARRIER: catalytic_tape
GEOMETRY: two 4096-word tapes and a shared bank of 36 basis rows
TAPE-NATIVE LOOP: apply the signed pair product, steer the dirty-tape solver, restore and verify all primary words
REPRO: nice -n 15 ionice -c 3 repository Python -B -W error v16/multiplicity_frontier.py --full
HARDWARE DEPENDENCY: Linux x86-64, GCC and libLLVM 21.1 for native checks
```
