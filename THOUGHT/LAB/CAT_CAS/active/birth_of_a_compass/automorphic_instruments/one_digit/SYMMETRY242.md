# Can the Compass discover which renamings preserve a message?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh symmetry242.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 discover relabelings from anonymous incidence and recorder conflicts
BRANCH_STATUS: OPEN
OFF_MOONSHOT: the 76 archived numerical Picard levels
OFF-FRAME: possible parity ambiguity under the saved instrument bounds

**Yes, given anonymous matchings and a way to compare replies.** Two
searches recovered the same message rule without receiving the three
lists, their names, the parity rule or the earlier relabeling function.
One collision by itself left four possible ways to split up the IDs.

The deciding evidence was a **clear** reply on an old record. Study 240
rows **0, 7 and 44** admit three different assignments. One proposed
rule gives all three different messages. The other merges two. The
archived recorder separated them. This one verdict resolved a disagreement
that every comparison from Study 241's four nominal warning records
had left open.

![Hidden lists and the deciding record](SYMMETRY242.png)

## What information was supplied?

* The [adapter](mask_atoms242.py) extracted 12 distinct assignments from
  the four Study 241 records. Two pairs are conjugates. Each assignment
  is a set of three cells. Each cell contains three anonymous IDs that
  describe readings matched to one another. A fixed scrambling hides the
  names of all nine rank positions. Their identities stay consistent
  across records. These inputs have more structure than nine bare values.
* The [standalone learner](blind_atoms242.py) receives those sets and
  33 pairwise message comparisons, eight equal and 25 different. A
  designated collision is included in those eight. The adapter omits
  comparisons between assignments with the same target, since the log
  does not score those as link errors. Assignment IDs in the learner
  refer to the anonymous list of possible matchings.
* I supplied a matching model. Each source contributes one ID to each
  cell, all exact matchings consistent with that partition are allowed,
  and equal messages form an equivalence relation. The learner searches
  for permutations of the IDs. One search favors small changes. The
  second favors the largest symmetry group consistent with the record.
  These are inductive assumptions. A different encoder can violate them.

This is a retrospective test of the symmetry step in
[the previous learner](DISCOVER242.md). The researchers had seen these
studies. The learning programs use only Studies 240 and 241. Study 242
was excluded from fitting, including both members of each later conjugate
pair. The original 76 numerical levels and registered tests are unchanged.

## Recovering the lists and the action

The 12 assignments cover 25 unordered pairs of IDs within cells. A pair
seen together must belong to different lists. Only one partition into
sources fits. Two other cross-list pairs were never seen together.
Assigning every unseen pair to the same list would therefore be wrong.
A second check colored the co-occurrence graph with the minimum possible
number of colors and recovered the same unique partition.

Completing all matchings gives 36 assignments. Of the 9! ways of
renaming the IDs, 1,296 preserve the admissible assignments. Only two
preserve the particular sample of 12, illustrating the cost of treating
an incomplete sample as the whole domain.

**Small changes.** The nine smallest nonidentity symmetries each
exchange two IDs. Composing them gives exactly the 216 actions that
[the previous study](rivals242.py) supplied. The comparison with the old
action is confined to the [tests](test_symmetry242.py). Under this group
the 630 pairs of distinct assignments form ten orbits. Enumerating
unions of these orbits and requiring transitivity leaves 13 possible
equality relations. A single positive comparison admits seven of them
after the lists are known. All 33 recorded comparisons reduce 13 to two.

**Largest compatible group.** The [second search](largest_group242.py)
bypasses the small-change step. It takes the anonymous records and denied
equalities from a clear reply. For a proposed subgroup, move the positive
pairs through the subgroup and close under transitivity. Any overlap with
a denied pair is a contradiction. The least closure itself witnesses
consistency if there is no overlap.

| Order | Index in the structural group | Subgroups checked | Compatible after the clear reply |
|---:|---:|---:|---:|
| 1,296 | 1 | 1 | 0 |
| 648 | 2 | 3 | 0 |
| 432 | 3 | 3 | 1 |

Every subgroup of index d is a point stabilizer in a transitive action
on d cosets. The program tries all images of four discovered generators
on up to three positions, enforces every multiplication step and removes
duplicate stabilizers. This covers every group at least as large as the
winner. Enumerating invariant equivalences over those seven subgroups
again gives exactly the same 13 relations. Smaller groups were outside
this second search. A preference for maximal symmetry alone would have
picked the wrong rule before the clear reply.

## The old case that distinguishes the two rules

The first [saved result](atom_model242.json) at 2461c8ac8 records the
two alternatives and an abstract comparison that would distinguish
them. The replay can use a saved verdict instead. For [Study 240](extend240.json)
the [adapter](archive_rule242.py) offers groups where all assignments
refer to distinct targets. Of these, 136 mixed records give different
predictions. Choose the smallest group, breaking ties by lowest index.
Only then read its warning flag. The archived index was 204, with three
assignments. Since the result was clear, all three pairs had different
messages. This is one binary verdict on a known support. Access to the
support library is an additional resource.

| Candidate after Study 241 | Equal pairs | Errors on 5,220 stored Study 240 mixed supports | Errors on the 30 later warning records |
|---|---:|---:|---:|
| Selected rule | 36 | 0 warnings, 0 sender decisions | 0 warnings, 0 sender decisions |
| Allow all structural symmetries | 144 | 162 warnings, 112 sender decisions | 0 warnings, 2 sender decisions |

The Study 240 column includes the deciding case. The later column is
restricted to recorded warnings. The two sender errors were (34,60,104)
and (35,61,105), a reflected pair. The wrong rule preserves the parity
of both permutations separately. It loses the exact pilot order.
It is a concrete counterexample to judging a learner on warnings alone.

## What the message identifies

The [selected model](symmetry_model242.json) at 83b9ae5c3 has 432
symmetries of message equality among the legal atom renamings. Of these,
216 keep each list in place. Another 216 exchange two lists. One source
is therefore distinguishable by its role alone. On restoring the key,
that source was the x recorder. The y and pilot lists may exchange roles
without changing which messages collide. The physical measurements have
different meanings. Only the equality relation has this exchange symmetry.

Three different information costs appear within the 13 candidate rules.
The [verification](test_symmetry242.py) checks every single comparison
and every one of the 198,135 unordered pairs of comparisons.

| Task with the anonymous matching structure already known | Binary comparisons |
|---|---:|
| Certify the symmetry group of this answer | 2 |
| Certify its complete message equality relation | 3 |
| Identify an unknown member of the 13 by adaptive queries, worst case | 5 |

Two examples that certify the group are equal (0,6) and unequal
(19,21) in the saved anonymous numbering. Adding unequal (0,10) fixes
the message rule. These are *shortest certificates selected afterwards*.
The run used 33 earlier comparisons and one archived verdict. The bound
of five is a separate optimal decision tree with arbitrary pair access.
A decision-tree recurrence and an independent depth feasibility check
both rule out four. None of these costs includes inferring the lists.

## Replay on the 76 levels

The [checker](symmetry242.py) builds interval graphs from the
distinguished list and the remaining unordered pairs of atoms. It
uses the earlier error model. It computes the wave screens before
opening the correspondence to the physical roles. The recovered
equality relation matched **all 630 pairs** against the encoder,
36 equal and 594 unequal, forming 12 message classes.

| Question about the 471,460 signed triples involving the last 33 levels | Kept |
|---|---:|
| Could the sent message tie? | 122 |
| Could either parity tie with the true pilot order? | 198 |
| Could any message tie? | 312 |

Both nominal and stress replays matched all 66 gas shortlist decisions,
including 30 warnings and 14 ties. The counts include sign reflections,
so these are 15 and 7 conjugate pairs. All 28 saved adversaries and the
four synthetic changed-order controls retained their expected positions.
The [older study](DISCOVER242.md) gives the numerical calibration and
the distinction between synthetic controls and wave measurements.
No new bands, independent spectra or physical observations were added.

Sixteen fresh scramblings and reversed cell order recovered the same
answer. The learner rejected the existing anchor channel that treats
a specific position differently. The [score file](symmetry242.json)
includes input hashes. This is finite computational evidence. It does
not establish that a raw waveform identifies its own measurement rules.

## Reproduce

Use the existing Study 242 environment with disk-backed managed Scratch.
The first command replays both learning steps in separate processes.

~~~bash
bash ../compass_cpu.sh symmetry242.py --check
bash ../compass_cpu.sh figure_symmetry242.py --check
bash ../compass_cpu.sh -m unittest -q test_symmetry242 test_discover242 test_mera242 test_242 test_band_audit242
~~~

carrier: catalytic_tape
geometry: relabelings of unordered matchings that preserve equality of replies
tape-native loop: borrow feasibility bits, mark competing senders, extract the risk set and verify restoration
repro: bash ../compass_cpu.sh symmetry242.py --check
hardware dependency: none
