# Can we compute the endpoint without replaying every transition?

FRAME: calibration
CARRIER: catalytic_tape
MOONSHOT_BRANCH: folded_endpoint
CORE_TARGET: balanced_s5_pingpong
BRANCH_STATUS: OPEN
REPRO: python3 -B -W error endpoint_check.py --verify
Research-Gate: diagnostic theory and falsification, three rounds only

**Persistent Lab goal · Codex-KB151-Audit · C-Wall 2.** Return the
entire final head and tape. The [previous bound](REREAD_RESULT.md)
requires an input-identifying trace per sweep. Try certifying the
endpoint directly and accounting for failed guesses. Distinguish
skipped sweeps, skipped local transitions, a catalytic advantage and
a space crossing. [Prior card](../../../../_refactor/handoffs/KBQA-20261222023840.md).

## Ten-line screen

1. An exact two-sweep return to (identity, input) certifies every even power.
2. Read input once, advancing L and undoing R from the proposed final head.
3. Require their intermediate tape bits to agree at each position.
4. Also require the two heads to meet at the far turn.
5. Count this language by a finite automaton, without a list of inputs.
6. Extend the proof to two round trips with a guessed middle head.
7. On failed one-trip tests exploit the finite order of each run generator.
8. Compute one period of predicates and fan it out via a borrowed bit.
9. Recover that bit from an updated tape cell without replaying a gate.
10. Direct can broadcast the same predicate. Charge both paths.

## 1 · Global endpoint certificates

Build the folded recognizers for one and two round trips. Count returns
at each width 1..128 starting at the immutable identity head. For two
trips try all 120 middle heads symbolically. Limit each automaton to
100,000 states per layer and two million state expansions total, report
any truncation. Exhaustively compare accepted words at widths 1..10
with actual powers. Drop the far-turn test as a negative control.
Seek a repeatable family or prove closure where the reachable graph
allows it. Identity updates supply a positive control. These censuses
are diagnostic only. No compiled language table enters the solver.

## 2 · Exact catalytic construction

On even t ≥ 4 test the single round-trip certificate, abort at first
contradiction and copy the source directly on success. Otherwise apply
run powering in each sweep. In each constant run advance the head only
through the first generator period or shorter tail. Fan each repeated
predicate out by two XOR passes through a single unknown bit. Restore
from the first affected position. The direct version broadcasts cleanly.
Exhaust widths 1..10 at t=w with both seeds. Also test both directions,
both symbols, every head, both seeds and lengths 1..12. Suppress repair
and separately perturb the period. Check tape, head and borrowed state.
Keep one-trip and two-trip coverage separate.

## 3 · Transfer and stopping rule

Run the immutable balanced_s5_pingpong harness. Test eight fresh words
per width 8,16,32,64,128 from Random(22124303) with both seeds plus
constant-zero, constant-one and alternating controls. Compare ordinary
direct, matched direct and run-only direct. Count source probes, checks,
products, nonlinear predicates, cell accesses, dirty work, setup,
output and peak state. Charge fixed inverse generators and order facts.
No trace cache or full-answer lookup. Measure strict savings in both
head products and predicate evaluations after failed screens separately
from overall work. Require a clean saving over the strongest matched
direct implementation without more work for catalytic progress, and
sublinear clean scaling plus the core verdict for transfer. Stop at
three rounds. No empirical tuning or speed claim.

OFF-FRAME for a complexity crossing.
