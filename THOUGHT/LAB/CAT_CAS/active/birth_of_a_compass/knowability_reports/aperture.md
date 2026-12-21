# What can a reversible experiment ever reveal?

FRAME: readout
OFF-FRAME: reconstruction diagnostic on synthetic sliding boards
CARRIER: catalytic_tape
REPRO: python3 -B audit_aperture.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, testing active observation with reversible moves
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite sliding puzzles, no hardware claim

Research-Gate: diagnostic bounded observability check, no optimization or promotion

[Protocol](APERTURE_TEST.md) · [Reader](aperture.py) · [Independent checks](audit_aperture.py) · [Ledger](aperture_stream.jsonl) · [Previous ambiguity](climb.md)

The Compass found a two-move question for the old pair. Up moves a
tile and gives +1 in both worlds. Right then gives -1 in A and +1 in B.
No single move separates them under the change-only meter. Reverse
left and down to restore the tape. This is enough to select between
the previously established optimal first moves if A and B are the
only candidates. Showing the old bank's successor responses would have
made this distinction available in one move. We withheld those responses.

A silent move can change which question becomes possible. There is
also a precise obstruction. Two explanations can differ everywhere by
a constant on the part of the graph an object can visit. No sequence
of difference measurements can see that constant.

## Why the small search works

Assume a finite connected undirected graph. The known vacancy at b
can swap with the occupant of any neighbor c. The meter sums known
potentials F(position, destination) over all occupied positions and
reveals only its change. A token is named by its **origin slot** i.
No hidden label or absolute score is read. The change is exactly

    F(b, destination[i]) - F(c, destination[i]).

All other terms cancel. This holds for arbitrary additive potentials.
The label assigned to each origin is unknown. We allow all bijections
consistent with the initial per-token domains, including placements
outside the solved puzzle's parity class. Conditioning on parity or an
absolute score would add an independent constraint.

1. Each observation restricts a single row of possible labels. Feasible
   worlds are exactly perfect matchings. Find one matching and point
   each row at the owner of every allowed label. A proposed reassignment
   survives exactly when its owner can reach the starting row. Rotating
   labels on the cycle gives a witness. Conversely the difference between
   two matchings decomposes into cycles. This proves global support.
2. A word can yield a new distinction only by moving some token whose
   supported labels disagree on the change. Project the prefix to the
   vacancy and that token. There are at most n(n-1) ordered positions.
   Every projected walk lifts, since other occupants never obstruct a
   legal move. Search these pairs for the shortest way to each oriented
   crossing. Take the shortest separating word, with action order for
   ties. Two supported values have actual world witnesses. Any shorter
   informative policy would have an earlier first differing answer on
   a common prefix, giving a shorter projected walk. This also covers
   adaptive policies up to the first split.
3. After each split at least one supported edge disappears. For m tokens,
   at most m(m-1) such events are possible. If none is possible, all
   surviving worlds agree forever. This bound concerns information
   events. It does not minimize total motion or solve a downstream task.

## Predicting where the reader will stop

Fix an origin x. The token can move inside the graph block incident to
x on the initial vacancy's side. A bridge is a two-vertex block. At an
articulation the vacancy cannot get to the other side without moving
the token back off that articulation. Within a biconnected block it
can route around the occupied vertex to any desired neighbor. Thus
every edge of the block can carry that token in either direction.

The independent predictor starts with the component of the vacancy
after removing x. Keep vertices y that remain connected to x after
removing any third vertex. Add x back. This is exactly that block.
Two labels have identical edge changes there iff their potential
difference is constant on the block, by summing along paths. Apply
this test to every token, then take matching support. The predictor
uses the hidden truth **only for evaluation**. The online reader
never gets this partition or the final answer.

With ordinary graph distance and a biconnected board, evaluate the
difference at the two distinct destinations themselves. The values
have opposite signs. Full identification follows. On a path, a token
can traverse only one edge. Many destinations give the same sign.
Even there the bijection occasionally forces a unique result.

A useful consequence for the next architecture is that an ambiguity
cycle is a specification for a new experiment. Take two witness
matchings related by that cycle. A proposed change of instrument must
produce at least one reachable edge where their responses differ.
A new name, a different search priority or an extra constant per label
cannot do it. This criterion can reject whole classes of proposed
changes before testing. The reader here has no way to change the meter.

## One frozen run

Counts are forward moves summed over placements. Each move includes a
reading. Every arm also spends exactly the same number again undoing
and checking each reading in reverse. Fixed plans refine all possible
answer classes independent of observations. Local uses answers but
defers global pruning until the end. All arms reached the same exact
residual families, including every ambiguous case.

| Device | Identified | Adaptive | Fixed | Local | Most adaptive splits in one case |
|---|---:|---:|---:|---:|---:|
| Known pair | 2/2 | 4 | 26 | 26 | 1 |
| 2 by 3 | 720/720 | 7,590 | 19,320 | 16,280 | 11 |
| Line | 48/720 | 4,470 | 4,680 | 4,680 | 5 |
| 4 by 4 | 16/16 | 1,260 | 3,238 | 2,293 | 55 |
| 5 by 5 | 16/16 | 2,976 | 8,196 | 5,238 | 109 |
| Missing center | 16/16 | 3,121 | 8,288 | 5,618 | 105 |
| Joined triangles | 7/16 | 66 | 76 | 76 | 4 |

Exhaustive transport and full surviving placements checked 10,336
decisions including stops on the small boards and known pair. All
agreed on supported labels and shortest next length or impossibility.
Four flat meters kept every label and took zero moves. Every tape
passed byte equality and SHA-256 restoration. All experiments stayed
below the cap. On 64 fresh placements the adaptive arm used 7,423
forward moves versus 19,798 fixed and 13,225 local. It saved moves
on 55 cases against both and tied on nine. Nine permanent ambiguities
remained. No repeated draws for tuning.

Setup shares a 206,685-byte climb.holo packet and uses 4n calibration
queries on a visible reference for each new topology, 328 total over
six topologies. The known pair reuses its graph. Each arm caches
routes across placements of one topology. On the 5 by 5 each expanded
360,000 pair states over all starts and stored 668,480 bytes of word
payload plus Python objects. Adaptive checked 59,698 candidate tests
and ran 1,540 matching passes. Local checked 105,844 and ran 32 passes.
Recorded episode wall times there were 0.715 s adaptive, 0.964 s
fixed and 0.505 s local. The extra inference is a real cost. These
single observations include simulation and restoration, exclude
shared setup and forecasting, and give no speed qualification.
The entire recording including imports, graph setup, all arms, oracles,
verification and output took 29.80 s elapsed, 10.77 s user, 0.92 s
system and 414,164 KiB peak RSS. Replay took 10.99 s, 415,540 KiB peak.
Full work counters and words are in the ledger.

## Scope and replay

The graph in the saved Compass and the calibration routine transfer.
I supplied the cancellation law, pair projection, matching algorithm
and planner. The reader chooses words and updates the family without
a teacher. It retained no new general law across graphs. The 109 splits
are repeated uses of one method. **Zero new autonomous capability
generations are established by this test.** The 007 stop remains.
OpenCode Go could not acquire managed Scratch on this turn. Work was
local, without replacement delegates.

[FormalGen](aperture_proof.py) checked [two Lean lemmas](Aperture.lean)
about constant differences on reachable vertices and projecting a
split onto supported labels. It rejected a changed statement. Graph
block reachability, matching, implementation and empirical results
remain outside the Lean certificate.

    py="$(git rev-parse --show-toplevel)/.venv-linux/bin/python"
    "$py" -B audit_aperture.py check
    "$py" -B aperture_proof.py

Ledger SHA-256 `f90a97a4fe44cd8deb4913e8ed1d7d792cbcd288f84d025ffb006ffca7272542`.
Lean certificate `c57171ca4caac1b19195f009d056c85547c430b13e3dfe113d4c13b38fee311f`.
