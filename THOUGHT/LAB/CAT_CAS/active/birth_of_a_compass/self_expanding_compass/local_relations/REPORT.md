# When can detector geometry predict a hidden difference?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, infer a hidden distinction between specified alternatives from the geometry of anonymous interventions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: classical simulation of detector responses in finite binary codes with an explicit locality assumption

On 20 of 25 simulated circuits the Compass recovered the entire
binary comparison rule for pairs of specified patterns with
identical detector readings. Each of those rules agreed with
every hidden comparison. It withheld the remaining five. The
independent check found four counterexamples to the locality
assumption and one failure to align the public records with the
full circuit model. All five count against complete recovery.

## What the reader got to see

The [protocol and circuit population](PROTOCOL.md) were recorded
at 2b812f06. [Predictions, refusals and witnesses](predictions.holo)
were committed at 43f5fcdc before the labelled audit. For every
circuit the generator removed all logical observable instructions
**before** forming the [Stim detector model](https://github.com/quantumlib/Stim/blob/main/doc/file_format_dem_detector_error_model.md#semantics).
It injected each elementary error once, shuffled identities and
detector coordinates and transmitted only the resulting hit lists
and detector count. The rule constructor received no logical labels,
probabilities, coordinates, circuit identity or distance. The
population and procedure are public. This is a separation in the
data flow, with the same simulator used on both sides.

The [previously learned period](../constructing_a_quotient/REPORT.md)
of two was recovered from EIGEN_BUDDY and used to build a binary
family. The reader needs the supplied interpreter. There was no
new weight change here. I supplied the hypothesis motivated by
[surface-code homology](https://errorcorrectionzoo.org/c/surface),
the search over orders one through three and the assumption of
one nontrivial logical bit.

## A rule that works on differences

Two specified error patterns with equal detectors differ by a
vector in K, the kernel of the response matrix H. The reader
constructs T from all elements of K using at most k mechanisms.
Assume the logical difference is linear, nonzero somewhere on K,
and zero on T. Then it factors through K/T. If this quotient has
dimension one, there is exactly one nonzero binary linear function
on it. Dimension zero contradicts the assumptions. Larger dimensions
leave multiple answers. The reader keeps the first identifying
order and records the entire sequence. The stored representative
sets pivot values to zero. Its values on individual errors can
differ from the physical labels.

In all 25 cases the first two orders left the full ambiguity.
Order three left one dimension on 20 and zero on five. The largest
distance in the repetition family was 65, and in the surface
families it was 12. Distance is a circuit parameter. A short
relation here counts whole error mechanisms.

| Circuit family | Complete correct | Incorrect rules | Aligned refusals | Failed alignment |
| --- | ---: | ---: | ---: | ---: |
| Rotated surface | 8 | 0 | 1 | 0 |
| Unrotated surface | 6 | 0 | 1 | 0 |
| Repetition | 4 | 0 | 1 | 0 |
| Color | 2 | 0 | 1 | 1 |

## Checks and cost

On the 20 releases the independent verifier found no rank increase
when appending the difference between the prediction and the real
label to H. This proves agreement on all of K in this linear
model. The true logical row alone always increased rank by one.
[Full scores](scores.json) also compare the same basis vectors
under each rule. These are algebraic checks and have no
interpretation as independent random trials.

| Comparison | Agreements on 127,536 basis elements |
| --- | ---: |
| Always equal | 90,608 |
| Parity of the number of changed records | 62,692 |
| Inferred rule | 127,536 |
| Direct logical reference | 127,536 |

Of 1,273 translated pairs replayed on those circuits, all matched,
including 317 with different logical outcomes. The 25 circuits
cost 138,451 singleton probes, 4,301,615 candidate lookups and
483,912 detected triples. The separate audit scanned 16,737,445
overlapping pairs on releases. It confirmed 129,768 independent
short witnesses on the 24 aligned cases. The [collision diagnostic](collision.py)
checked another 236 on the unaligned public model.

[Exhaustive checks](micro.py) covered 1,365 maps with two binary
detectors and zero to five mechanisms. All matched direct
enumeration of allowed functions. Of these 786 reached a unique
nonzero function at some order. Reversing record order and
shearing detector coordinates preserved the decisions and
restrictions. Two disjoint copies left dimension two at every
order. Changing the logical label of one record of a short
relation on each release gave a contrary outcome with exactly
the same public H. The locality assumption does genuine work.

## Two distinct reasons for refusal

In the distance-three rotated, unrotated and repetition cases,
and the **distance-five color** case, three errors could cancel
at every detector and still flip the logical bit. For example
public indices 11, 360 and 837 do so in the latter case.
Every bit respecting all those short relations would be trivial.

In the distance-three color circuit, removing the observable
reduced 267 mechanisms to 251 signatures. Sixteen distinct pairs
of mechanisms had identical readings and opposite effects. For
example full model indices 0 and 37 both correspond to public
index 17. Replaying either alone, and both together against the
empty pattern, confirmed each collision. It is impossible to
assign a single logical label to each public signature there.
This post-score diagnosis leaves the original alignment failure
in place.

## Scope and reproduction

[FormalGen and Lean](proof.json) verified three [conditional
statements](Classes.lean) on a two-class partition, inconsistent
assumptions and indistinguishability. They do not prove locality
or certify the simulator. The packet verifies the return of
borrowed bytes and rejects a changed digest. Run `python -B run.py check`
with the Lab Python executable, Lean 4.35.0 and system `python3`
with Stim 1.16.0 first on PATH for the instrument and audit.

The reader can compare **two named alternatives** under a prior.
It still cannot tell which alternative occurred from their
common observation. A further test has to separate an invalid
prior from an observation that merged distinguishable causes,
then ask whether the learner can construct an additional
measurement from available operations without reading the answer.
Reserve every scored circuit for verification only.

carrier: catalytic_tape
geometry: linear functions on invisible changes modulo the span of short relations
tape-native loop: borrow bytes to transfer unresolved functions and reconstruction data, uncompute and verify the return digest
repro: python -B run.py check
hardware dependency: none
