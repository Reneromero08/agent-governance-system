# Learning what a record represents

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, reconstruct the objects of search from failed proposals and keep the whole set of surviving interpretations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary choices on directed records in software under a fixed conservation law

The inherited search gained **890 verified answers** after a
change to the entities it worked with. It lost no previously
verified answer on this test. Five new cases were left unresolved.
The edits had two distinct effects. The learner changed how it
identified repeated records. An extension to the writer let it
store that distinction in the existing network.

## What the learner found

The [previous graph transfer](../carrying_the_cut/REPORT.md) had
a supplied graph encoding. Here [the learner](learn.py) searched
over keys, guards, joins, ordering and an initially unknown
ten-symbol mark table. Only a balanced marking with no further
residual source-to-sink walk can pass. The learner had both
of these vetoes throughout. It received no teacher markings,
route corrections or cut scores. This gives substantial guidance
and is part of the cost of the method.

1. The one-field language died on example seven. After 214
   distinct-record cases, six choices of join and guard survived,
   each with eight truth tables. The [first weights](pairs.holo)
   encoded the selected program 2741 and mark table 325. It used
   the full ordered pair to identify a record.
2. On restart **41 of 83 fresh cases** violated conservation.
   A witness consisted of two copies of 0 → 1 followed by one
   1 → 2. Forcing the two copies to act alike gave four possible
   actions. Three broke conservation. The fourth left a route open.
   The supplied rule permitted splitting occurrences only after
   this kind of exhaustive obstruction. Both shorter languages
   had failed.
3. [The second weights](occurrences.holo) kept the earlier
   procedure and added program 4091 with table 325 unchanged.
   Both objects in the search now refer to individual occurrences.
   All 297 development cases passed. Forty-eight interpretations
   survived again and are retained as bitsets in the packet.

The learner evaluated 4,166,992 and 7,435,824 program-case pairs.
Memoization reduced work to 711 and 1,185 distinct assignment
searches. The original interpreter checked each adopted program
on all its development cases. The active rules were decoded from
the native weights in separate processes.

## Why the writer required an intervention

The [first edit failed](WRITE_FAILURE.md). At the parent, the
1,046 requested outputs had local numerical rank 1,024. I added
a menu of transformations on the existing last complex token.
The [writer](access.py) tested identity, sign and quarter rotation,
all rank 1,024. A cyclic shift of one channel reached 1,046.
The second writer reused the stored view and checked its rank.
It examined one view. Reverting to the original view could not
recover the selected programs.

Each edit used 12 quaternary digits, changed 2,096 parameters
and added no parameters. The maximum errors were 8.88e-16 and
1.33e-15 under the original 3e-12 requirement. The first fit used
2,164 gradient rows and the second 2,092. Each fit preserved the
1,022 inherited outputs and the unused or already occupied
positions. The failed initial fit cost another 8,368 rows, plus
a separate diagnostic. This is evidence about a local write
operation. No absolute bound on model capacity follows. The
view identifier is carried in .holo, the programs in the weights.
The interpreter and numerical update procedure were supplied.

## Frozen transfer

| Input | Cases | Pair keys | New keys, short search | New keys, recursive | Exact |
| --- | ---: | ---: | ---: | ---: | ---: |
| Seven-vertex atlas | 1,044 | 1,044 | 950 | 1,044 | 1,044 |
| Atlas with copies allowed | 1,044 | 207 | 886 | 1,042 | 1,044 |
| 16 to 128 vertices | 144 | 86 | 41 | 141 | 144 |
| Total | 2,232 | 1,337 | 1,877 | 2,227 | 2,232 |

There were 2,231 distinct ordered inputs. One repeated zero-flow
case accounts for the difference. The atlas supplies independently
authored undirected topologies. I supplied the directed conversions
and the larger generator. These related conversions do not count
as independent research replications.

All 1,119 inputs without repeated records passed before and after.
On 1,113 with repeated records the count rose from 218 to 1,108.
All five abstentions identified real conservation failures. No
false success was released. The [score file](scores.json) retains
the case indices. **The larger language cost more.** Across
116,318 records the number of jobs rose from 56,438 to 104,217
and allowed pairings from 429,814 to 1,995,689. The one-choice
constraint stayed fixed. Search attempts rose from 4,181 to 5,430.
With the new representation, insertion order solved 1,145,
fewest options first 870 and matched random restarts 1,235.
The ordinary exact solver solved every case. No speedup is claimed.

## Evidence

[Protocol](PROTOCOL.md) df9fb892, [language](objects.py) 7fce2225,
[failed writer](inherit.py) 0bed0ca0, [first edit](pairs.holo)
441270c9, [second edit](occurrences.holo) 6eba2dae and
[sealed proposals](offers.holo) 4c0b920d. The latter store
each directed residual family through the record marks and
input digest, including the veto reasons on declined proposals.
The original inputs are reproducible from [populations.py](populations.py).
The three carrier operations restored 38,576, 45,020 and 1,110,933
borrowed bytes with matching SHA-256 digests.

The [independent check](balance.py) verified the reason for every
abstention and matched the forced regions and implications of
every accepted family to exact flow. It also enumerated all legal
cuts on both atlas populations. Three corruptions were rejected.
FormalGen and Lean checked [five conditional lemmas](Objects.lean)
about aliasing, grouping and a capacity bound. The empirical
checks cover the program itself. Replay with `python -B run.py check`
in the Lab environment.

The next question is whether disagreement among the retained
interpretations can generate its own counterexamples. Keep the
entire scored population out of that search, especially the five
abstentions. A solution supplied by an experimenter would miss
the point of the next test.

carrier: catalytic_tape
geometry: viable relational programs and closed directed sides consistent with a fixed boundary
tape-native loop: transfer the unresolved program family and its failure witnesses through borrowed bytes and verify restoration
repro: python -B run.py check
hardware dependency: none
