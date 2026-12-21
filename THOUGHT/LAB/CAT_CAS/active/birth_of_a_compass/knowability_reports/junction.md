# Junction | Can one question serve conflicting goals?

FRAME: readout
OFF-FRAME: one-bit launch decisions on anonymous monotone services
CARRIER: catalytic_tape
REPRO: python3 -B junction_check.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, inventing joint experiments from competing demands
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software service, no hardware claim

Research-Gate: diagnostic registered stop on the supply price margin and separate theory

[Moonshot](GROWTH_TEST.md) · [Protocol](JUNCTION_TEST.md) and
[plan](../../../../_research/gates/compass-counterfactual/018.plan.json) a01fffb53 ·
[Controller](junction.py) and [meter](audit_junction.py) frozen at 0e8b7d9ed ·
[Stop](../../../../_research/gates/compass-counterfactual/018.stop.json) ·
[Supply replay](junction_supply.jsonl) · [Recovered packet](junction_supply.holo)

**The Compass changed which facts it discovered. Its learned strategy
lost the cost test.** All five arms answered 192 supply requests exactly.
The live learner synthesized 70 of its 436 primary tests outside the
current individual proposals. It used 379,880 tariff units. Joint queries
with simple binary refinement used 341,355. Stop local tuning.

The more consequential result is a limit on the evidence itself.
[What the Compass cannot learn from individual answers](junction_freedom.md)
shows why this interface can settle cases yet cannot certify a new
implication between two configurations still unresolved. That changes
what is worth building next.

## One consequential choice

Each customer asks either for the cheapest set of enabled resources
that works, or the cheapest set to remove so the service fails. Prices
differ per request. At each new site the learner knows only the prices,
handle count and monotonicity. It receives one bit per physical test.
We released six requests of each kind, then another twelve only after
certification. No training labels or topology were visible.

On supply site 7 the learner combined handles {13, 14, 15, 24}. Whether
the service worked or failed, six open proposals would advance. The
best individual test used {13} and advanced three on failure or nine on
success. Both failed. Enlarging the failures identified different groups
that every successful launch must intersect.

| First invented test replaced at site 7 | Necessary group found | Calls including refinement |
|---|---|---:|
| Live | 7, 8, 21, 38 | 19 |
| Individual substitute | 8, 17, 24, 32, 39 | 22 |

The live choice was cheaper immediately. After full replanning the
substitute saved 5,997 units over both batches, including 3,797 on the
unseen second batch. On site 2 the live question also exposed a different
group. Its later batch saved 543, though the substitute won overall.
Only these two of eight first substitutions changed the initial fact.
No intervention was propagated into another site.

## A shortcut that scales with requests

Let L be an open cheapest launch consistent with all failures and D
an open cheapest removal consistent with all successes. At a test X
the controller scores both possible responses before asking.

* Failure eliminates each L contained in X and confirms D equal to the
  complement of X.
* Success eliminates each D disjoint from X and confirms L equal to X.

An open candidate is cheapest among all consistent possibilities.
Strictly positive prices preclude a compatible cheaper proper subset.
Hence a new single reply cannot settle that candidate in any further
way. Maximize the smaller count, then their sum, then minimize enabled
handles and mask.

It suffices to consider unions of launch proposals and the complements
of individual removal proposals. If X is already one of the latter,
keep it. Otherwise shrink X to the union of launches contained in X.
Every launch elimination survives. More removals may become disjoint.
An exact launch confirmation survives since then the union equals X.
A test guaranteeing positive progress stays unresolved under this
replacement. Each endpoint guarantees at least one. There are at most
2^6 + 6 = 70 candidates with six requests per side, regardless of handle
count. Computing the underlying cheapest proposals can still require
exponential work. This is a bound on primary choices alone.

[Lean](Junction.lean) verified four set implications. The
[finite checker](junction_check.py) independently evaluated both answers
for every available test on 1,148 unresolved three-handle transcripts
at a fixed price menu. It also checks the dual formulation on the supply
traces. The guarantee concerns the next reply, with no cumulative saving
theorem.

## What persisted and what it cost

I supplied the score, launch and removal duality, ordered refinement,
and the two threshold histograms from [Keystone](keystone.md).
The controller chose each query, computed the necessary group or minimal
success and optimized the next probes using its own observations. It
kept local receipts between batches and carried only its histograms
across sites via .holo. The sign control used independent learning.

| Supply arm | Calls | Enabled visits | First batch | Later batch | Total |
|---|---:|---:|---:|---:|---:|
| Live | 4,633 | 83,368 | 266,235 | 113,645 | 379,880 |
| Individual endpoints | 4,680 | 82,292 | 278,328 | 103,484 | 381,812 |
| Sequential | 4,333 | 77,279 | 249,139 | 105,452 | 354,591 |
| Joint, binary refinement | 4,137 | 76,587 | 242,138 | 99,217 | 341,355 |
| Reversed wire | 4,633 | 83,368 | 266,235 | 113,645 | 379,880 |

The 1,932-unit gain over individual endpoints combines a 12,093 saving
now and 10,161 extra later. Before any later readings, live could already
certify 35 of 96 new requests. Individual endpoints certified 37. The
eight diagnostic substitute trajectories cost 372,161 extra units over
4,537 readings and 81,793 visits. The metered objective is 64 per test
plus enabled handles. Supply replay alone took about 9.7 process seconds
for the learner, 9.4 for binary, 9.7 for endpoints and 8.8 for sequential.
Full packet traffic was 61,474 bytes with a 5,918-byte final packet.
The test tariff omits solver CPU, memoization space and offline checks.

**Evidence dependence.** Keep a primary reading but remove its auxiliary
measurements. Require that replanning changes the next primary question
and that withholding those measurements leaves an answer uncertified
even after retaining all other observations through batch end. There
were 109 links, 55 starting from invented questions. The longest run
was ten on site 7, including nine successive invented starts. Each
intervention treats its own actual prefix separately. These counts
measure dependencies within a supplied decision procedure. They do
not prove a ten-step lower bound on alternative algorithms, or automatic
invention of the procedure.

## Stop and reproducibility

The original driver printed all eight supply rows and the stratum totals,
then incorrectly began network without enforcing the failed margin.
I stopped it during the first network site's proposal search after
8m39s total. No network or matching result is scored. The full driver
wrote files only at the end, so no original complete packet survived.
[Prefix replay](junction_prefix.py) used the frozen implementation to
reconstruct supply only. The checked receipts match all 40 printed
call counts, aggregate values, caps and sham. Only these printed fields
can be compared to the original. The archived detailed traces and packet
are reconstructed. The CLI now honors the stop file and routes checks
only to that completed prefix.

Run `python3 -B -W error audit_junction.py check` here for exact
reproduction of that prefix. Run `python3 -B -W error junction_check.py`
for independent fixtures, service truth, optimal launch and removal
answers, substitution and query checks. Run
`python3 -B -W error junction_verify.py` for independent branch-and-bound
price inference, physical-price tree reconstruction, receipt consumption,
the final learner coordinates and the evidence deletion tests.
Run `python3 -B -W error junction_proof.py` for the FormalGen locks and
Lean checks. No registration or results from other lanes were changed.
