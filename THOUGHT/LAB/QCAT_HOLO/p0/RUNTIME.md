# P0.4 · A borrowed square computes a conjunction and closes

Research-Gate: diagnostic construction, exhaustive small loans and fault injection. Stop the square as a candidate for an advantage.

**The two dirty bits now participate in computing the answer.** They
return exactly on success and on each modeled failure. The simpler
method wins. A single table lookup observes seven probe bits on each
width-64 input. Walking the square for every possible word requests
532 and 616 bits respectively, before counting the reads for routing.

[Goal](GOAL.md) · [Protocol](RUNTIME_PLAN.md) frozen at `14a1510c0` ·
[Service](runtime.py) · [Audit](check_runtime.py) ·
[Exact results](runtime_receipt.json) · [Host costs](runtime_host.json)

## How the answer is computed

The only extra argument to the program, immutable input, horizon and
question is the borrowed byte. Use the [two-bit capacity](../../CAT_CAS/active/c_wall_2_multitape/catalytic_2026/global_stream.py)
already exercised by the Wall. The remaining six bits are clean and
charged. No copy of the starting byte is kept for recovery.

[Compass](OBSERVER.md) computes a decision table from the projected
program, the exact prefix and the possible suffixes. It has yet to learn
which terminal word occurred. For each certified key, let A be agreement
on the selected even probe positions and B agreement on the selected odd
positions. These predicates rerun their part of the observation when
needed. Neither reads the borrowed state. The service tests each candidate
row. A predicate can cover the whole selection if the other half is empty.

For dirty bits u,v, deposit the tagged row value by XOR into a private
target when the product of the current two bits is one. Visit the four
corners in order, then close the square.

```text
     (u,v)     ─── A ───▶   (u⊕A,v)
       ▲                        │
       B                        B
       │                        ▼
    (u,v⊕B)    ◀── A ───   (u⊕A,v⊕B)
```

The parity of deposits is

```text
uv ⊕ (u⊕A)v ⊕ (u⊕A)(v⊕B) ⊕ u(v⊕B) = AB.
```

All terms involving u or v cancel for **every** initial loan. The last
edge restores both bits and the four predicates are evaluated from the
same immutable boundary. The matching key is unique by the [observer
invariant](OBSERVER.md#at-the-last-block). Thus exactly one row contributes
its tag, including a validity bit even when the requested bits are zero.
The validity bit checks parity. Uniqueness comes from the table construction.
The runtime never uses the final verifier's answer as a fallback. It
checks the terminal join and publishes only after a normal return.

### What failure means

Two clean bits encode the XOR applied since entry. In each byte update
the same edge mask is XORed into the low pair and the next pair. At every
operation boundary the low pair equals the original pair XOR this debt.
If an exception escapes the forward path, applying the outstanding debt
to both pairs restores the original loan and clears the debt. This uses
no further probes. If the ordinary return leaves a debt, the service
reports failure even after compensating it. Each completed term has
zero debt, so the proof extends by induction to any table length.

The host model assumes exclusive access, a single atomic byte replacement
and completion of the local exception handler. The latest [NEO repair
experiment](../../_refactor/handoffs/NEO-20261226054054.md) motivates the
publication check. Durability after process death, torn writes, host
power loss and interrupted exception handling are outside this model.

### Exact scope of the coherent check

For fixed classical predicates the edges and corner-controlled target
XORs are permutations with coefficient +1. On the zero-debt subspace
the product is the identity on the borrowed pair tensored with a target
XOR. It therefore preserves any entanglement of the loan with a reference.
The evaluator tests the signed columns, a four-label maximally entangled
reference and a logical qubit with codewords proportional to
`|00⟩ − |11⟩` and `|01⟩ + |10⟩`, entangled with a reference. Coefficients
of the tested joint states are exact integers at scale 1/2. An injected
relative sign preserves all basis labels and fails both superposition
checks. These additional reference labels belong only to the audit.

This is a linear extension of the successful reversible kernel. The
controller, proposal law, exception handling and Compass are classical.
There is no claim of a coherent implementation of that entire stack or
of holographic error correction. See the [charter](../CHARTER.md) and
[reference argument](../../CAT_CAS/active/c_wall_2_multitape/catalytic_2026/GLOBAL_CHANNEL.md).

## Independent results

| Audit | Result |
| --- | ---: |
| Reversible basis columns, all predicates, tags, initial target values and loans | 1,024 passed |
| Entangled reference / encoded logical reference | 256 / 256 passed |
| Relative-sign mutations detected | 512 |
| Small coupled inputs and horizons / question contracts | 336 / 1,008 |
| Additional immutable and fresh cases / contracts | 24 / 24 |
| Successful audited loan executions across the contracts | 4,128 |
| Fresh public executions with recompilation | 1,032 |
| Interrupted executions / nonempty repairs | 42,080 / 26,832 |
| Executed corner and edge operations in interrupted paths | 230,352 |

The checker enumerates all four byte values on each compiled contract.
It cuts before the first operation and after every operation on every
small case. It compares the results with an ordinary interpreter,
the unchanged [coupled oracle](../../CAT_CAS/active/c_wall_2_multitape/moonshot_core/core_wall2_harness.py)
where applicable, and direct access to the **same** Compass table. It
also checks the complete original result, including heads' reversal count.
Only the evaluator reuses a compiled job across loan values. Each public
execution compiles afresh. Holdouts use the 17- and 37-state programs
from the frozen protocol.

Each loan survived an unavailable probe while a real edge was outstanding,
a failed last join and a missing last inverse. The service rejected early
publication, an incomplete observation and disabled corner contributions.
Four fresh retries succeeded. Five malformed loans and five attempts
to pass external advice were rejected. The independent replay took
12.761 s wall, 11.943 s CPU and 46,688 KiB peak RSS in one run.

## What it costs

Each call uses two dirty bits, two clean debt bits, four clean padding
bits, a validity bit and one or two answer bits. It also needs the
decision table, two masks, current key and tag, loop and branch state,
half-key comparison, probe overlay, controllers, verifier and [history
workspace](HISTORY.md#cost-of-the-two-width-64-cases). A row requires four
corner tests, four predicate evaluations and four byte updates including
zero edges. An interrupted execution needs at most one extra byte update
for the repair. There are no external random draws or retry loops.

| Work, BOTH at width 64 | First | Second |
| --- | ---: | ---: |
| Rows | 38 | 44 |
| Corners / edge updates / nonzero updates | 152 / 152 / 28 | 176 / 176 / 24 |
| Probe bits requested | 532 | 616 |
| Packed + local symbol reads | 760 + 380 | 968 + 352 |
| Local writes / route steps | 912 / 456 | 1,056 / 528 |
| Direct lookup probe bits / actual symbol reads | 7 / 9 | 7 / 9 |
| Shared preparation, ms | 668.783 | 708.861 |
| Square, µs / traced peak bytes | 1,100.401 / 3,384 | 1,221.730 / 3,288 |
| Direct lookup, µs / traced peak bytes | 20.959 / 1,968 | 18.765 / 1,912 |
| Final join and publication, ms | 0.516 | 0.689 |

The [measurement](cost_runtime.py) adds 244.613 ms once for dependency
loading and table construction. Peak process RSS was 39,568 KiB. The
traced peaks are **additional allocations on a prepared job** measured
on separate replays. Input creation and interpreter startup are outside
these component timings. P0.5 accounts for the complete service. A single
snapshot supports no timing generalization.

**Stop the performance branch.** The explicit debt alone already holds
as much clean information as the borrowed pair. Even for a free inverse,
direct lookup makes fewer probes and retains no restoration obligation.
The square supplies a working reversible observation primitive for the
infrastructure. It gives no evidence that this problem needs a loan.

## Replay from the Lab root

```sh
python3 -B -W error QCAT_HOLO/p0/check_runtime.py --check
python3 -B -W error QCAT_HOLO/p0/cost_runtime.py --check
python3 -B -W error QCAT_HOLO/p0/cost_runtime.py --measure
```
