# Predicting changed endpoints by two unequal jumps

FRAME: calibration
CARRIER: catalytic_tape
MOONSHOT_BRANCH: changed_endpoint
CORE_TARGET: balanced_s5_pingpong
BRANCH_STATUS: OPEN
REPRO: python3 -B -W error changed_check.py --verify
Research-Gate: diagnostic theory and falsification, three rounds only

**Persistent Lab goal · Codex-KB151-Audit · C-Wall 2.** Compute the
actual final head and tape on ordinary inputs. The [previous study](ENDPOINT_RESULT.md)
and [board](../../../../_refactor/handoffs/KBQA-20261222025138.md)
found rare returns. Here require a changed tape and report head-only
changes separately. Distinguish a trace-free query, a cold shortcut
and any advantage from borrowing. Count construction even if shared.

## Ten-line screen

1. Let P be the full two-sweep permutation on head and tape.
2. For n round trips split n=a+b with a=floor(n/3).
3. Compile A=P^a and B=P^b by composition from the one-trip map.
4. The arbitrary dirty bit selects AB or BA. Both give the same answer.
5. At the middle state, use its membership in the two images of head e.
6. If the images overlap, the two candidate input words may differ.
7. Read a single distinguishing source bit to recover which route was taken.
8. Identical preimages are a genuine obstruction to erasing the seed.
9. Charge the route advice, packing, fallback, setup and dirty repair.
10. Compare with direct replay, direct jumps and direct endpoint lookup.

## 1 · Exact routing without a recorded route

Prove or refute the single-probe criterion under exact restoration.
Exhaust all pairs of two injective routes from four two-bit sources
into four destinations, with both seeds. Exhibit ambiguity with no
rereads and a shared-preimage control. Treat lookup access as an
explicit model assumption. Test toggling an incorrect route and omitting
repair. Require a working direct alternative on the same data.

## 2 · Changed answers on the immutable law

Exhaust widths 6,8,10,12 at t=w, both borrowed seeds. Construct one
round trip for every legal state without simulating the requested t-step
endpoint per word. Compose whole permutations by squaring. Do not use
answer data to choose the jumps. Carry the low middle bit on the
borrowed rail after discarding the route. For coincident sources use
a declared direct escape before overwriting. Audit all source probes,
image collisions, full outputs, seed changes and restoration. Compare
ordinary replay, unmasked jumps, and a direct table for the initial
head compiled from the same jumps. Count the best possible reuse case
and a cold call. No precomputed answer files in the candidate.

## 3 · Can the table be avoided?

Test a compact exact alternative by compiling only the output
differences from input, as a read-once adaptive decision process.
Bound clean bits even with arbitrary read order, early write-once output
and exact dirty return. At the same four widths examine all partial
assignments, all prefix lengths and both absolute and difference outputs.
Include a simple bitwise complement control. Require a counterexample
to any claim that every changed answer needs large space.

Run balanced_s5_pingpong unmodified, plus eight fresh inputs per width
8,16,32,64,128 from Random(22125606), both seeds. The finite compiler
cap is 120·2^12 states. Use ordinary replay beyond it and report coverage
honestly. Require a strict clean saving at equal or lower full work
than matched direct, including setup, for a catalytic gain. Transfer
requires sublinear clean scaling and the fixed harness. Three rounds
then stop, no tuning or timing claim.

OFF-FRAME for a complexity crossing.
