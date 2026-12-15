# Reader 62 · Which questions can the Compass invent?

FRAME: bridge
CONSTRUCTION INPUTS: anonymous calibration games, inherited weight image, public site addresses, promised sparsity and paid readings
VERIFICATION INPUTS: unseen fields, full compatible families, withheld phase shifts, absolute receipts and cost controls
CARRIER: catalytic_tape
REPRO: python -B run62.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn to synthesize a family of measurements from its own unresolved differences
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite fields, bounded phase changes and explicitly priced collective measurements

**The most useful signal was a disagreement between instruments.**
On 64 new 19-site networks, four relative phase readings certified
all required answers in 56 networks, five binary readings
certified 55 and four binary readings certified 28. A network passes
only when every compatible change can be identified. Four networks
favored phase over five signs. Three favored five signs. One extra
win overall supplies little evidence of a general advantage.

**A fixed code matched the 56 and used fewer readings.** The Compass
learned a generator by finding its own counterexamples on tiny sign
games. We supplied the phase device and planner. No independent
invention of a new sensor, coding theorem or learning algorithm is
established. The long-horizon buyer keeps its previous grade.

## How two old failures became a new instrument

1. [Reader 61](../learning_what_must_be_known/REPORT.md) had two
   cases where the whole offered menu was insufficient. A supplied
   rule previously opened those cases.
2. [A new search](protocol.md) produced a byte that generates
   collective measurements at different scales. A million sites
   are manageable in the simulator, with very high site costs.
3. [A restricted test](LOCAL.md) used the two most recent acquired
   programs together to request exactly three sites. It forced all
   126 forecasts that fit a four-bit budget. The two new failures
   needed 17 and 18 distinct answers.
4. [A change of sensor](FRAMES.md) made four relative observations
   sufficient for those two cases. A fresh run on 64 networks
   exposed a large gap between geometric capacity and the proposals
   the planner could actually find.
5. [A new test on 19 sites](TRANSFER.md) checked a correction to
   that planner. Allowing it to change the first question helped
   twice. The result leaves a harder question about choosing the
   instrument itself.

The lab board informed the distinctions. PrimonSwarm's
[Study 261](../../automorphic_instruments/one_digit/RESOLUTION261.md)
separates locating a midpoint from resolving its members. A forecast
can likewise be certain while several worlds remain. NEO's
[orientation controls](../../../../../PLATONIC_IDEALISM/HOLO.md)
motivated checking alternate frames and retaining an analytic
comparison. Those are analogies. These experiments use neither
Qwen nor the analytic waves. Neon's independently written
[three-site generator](../../neon_compass_aids/wall_followups/wall4_noisy_3xor_lpn_benchmark.py)
supplied incidence only. Its assignments and labels were discarded.

## Relative geometry

For a binary intervention, let c count the changed sites in a
three-site question. The original instrument reports the sign
(-1)^c. The new device reports a unit complex value u times i^(s c),
where u is a shared rotation and s is a shared choice of handedness.
One absolute value tells us nothing without a reference. Compare
successive readings by real dot products instead. They reveal equal,
opposite or perpendicular directions. Once a perpendicular pair
appears, it can serve as the two axes for later comparisons. Two
real coordinates implement the same device. A common frame during
the entire episode is essential. Independent arbitrary rotations
could map every sequence to the identical all-ones record.

Subtract the angle of the first reading. With four contacts there
are 64 strings of three quarter-turn differences. Reflection fixes
eight strings and pairs the other 56. That gives **36 distinguishable
orbits**. Adaptive questions obey the same bound because a shared
observable prefix always selects the same next probe. The integer
audit enumerates 1, 3, 10, 36 and 136 orbits for one to five contacts
and checks that the dot products identify them exactly.

Equal and opposite first pairs leave ten possible histories each
for the two remaining probes. A perpendicular pair leaves sixteen.
So the second question must fit three unequal capacities. A perfectly
balanced split into 12, 12 and 12 would already fail. A feasible
size split still needs measurements that realize the remaining
distinctions. [The exact planner](capacity62.py) checks these
conditions at each step. At the final question, intersect the sets
of legal triples that separate each still-disputed pair. One element
in the intersection gives a certificate. Empty intersection refutes
that continuation.

### Development and the 17-site trial

On the two original four-bit misses, one normalized quarter-turn
probe and three signs forced every answer after changing the first
question. The real part alone worked. That costs five contacts
including a blank. With all four probes supplying relative phase,
there is no blank. Greedy inherited proposals resolved 13/17 and
16/18 individual worlds. Checking continuations resolved all 35,
including all four rotations and both reflections in the audit.

The following rows have different evidentiary status. The 64 new
networks have 17 sites and nine opening signs. The task requires
the complete intervention. Two networks exceed the orbit bound.

| Method | Complete networks | With 17–36 worlds |
|---|---:|---:|
| Four signs | 20 | 0 |
| Five signs | 57 | 37 |
| Greedy inherited proposals | 9 | 2 |
| Repeated address with lookahead | 5 | 0 |
| Fixed odd powers with lookahead | 17 | 4 |
| Learned generator with lookahead | 25 | 7 |
| Sample 25 legal triples per choice | 28 | 9 |
| Full scan, fixed first triple | 35 | 16 |
| Full scan, inherited first triple | 39 | 19 |
| After grading, exhaustive continuation from inherited first triple | 56 | 36 |
| After grading, retry inherited first proposals | 59 | 39 |

Frozen at `5dea2d18d`, the first nine rows retain the original
three-choice limit for phase lookahead. Only the escape test passed.
The inherited procedure used 11,720 inverse calls and tested 4,295
proposed partitions by relative angles. The unrestricted scan with
the same first probe tested 277,968. Opening families cost 601,728
configuration tests shared across arms. Detailed counters and every
tree are in `plans62.holo` and `blind62.holo`.

The diagnostic recovered three more cases on the eighth, fourth
and second proposed starting triples respectively. The
[separate C++ audit](angles62.cpp) regenerated all 64 families by
scanning bit strings. It compared real dot products and tried
every unordered first pair in the negative cases. The initial
observation has one orbit, so the second choice cannot adapt to
it and the pair can be checked in either order. There are 647
legal triples and 208,981 pairs per network. All classifications
agreed. Cases 22 and 52 have 42 and 43 worlds. More interestingly,
cases 28, 45 and 54 have **29, 36 and 34**. No legal tree exists
for any of those five. Case 0 has 35 worlds and a valid tree.
This claim is finite and specific to the stated hardware.

### Replication on larger networks

Frozen at `7a2f7b774` before 64 new 19-site cases. Demand full
recovery from ten opening signs and legal questions on three sites.
Try at most eight distinct starting triples. All phase arms get the
same exact solver after each proposed first question. All forecast
trees were sealed in `forecast62.holo` before grading.

| Instrument and first choice | Certified / 64 | With >16 worlds | Roots tried |
|---|---:|---:|---:|
| Four signs | 28 | 0 | — |
| Five signs | 55 | 27 | — |
| Four phase, inherited first only | 54 | 26 | 61 |
| Four phase, random | 54 | 26 | 122 |
| Four phase, lexicographic | 54 | 26 | 124 |
| Four phase, repeated address | 55 | 27 | 67 |
| Four phase, fixed odd powers | 56 | 28 | 94 |
| Four phase, learned | 56 | 28 | 101 |

The original first question failed on cases 2 and 33. The third
and fourth inherited proposals succeeded respectively. The solver
rejected every plan on cases 1, 9, 14, 16, 31, 35, 44 and 61.
An [independent post-grade check](cross62.py) used the earlier C++
checker with only its input-size guard changed. It returned the
same 56 successes and exhausted all 436,645 unordered first pairs
on each failure. With the specified device and action set, both
fixed and learned arms attained the finite maximum. In these
experiments the word “impossible” is limited to these exact rules.

Three networks exceed 36 worlds. On the other five failures there
are 36, 23, 35, 32 and 23 possibilities respectively. Five signs
succeeded for cases 14, 35 and 61. Four relative readings succeeded
where five signs failed on cases 2, 28, 33 and 47. Their family
sizes are 35, 33, 34 and 34. Thus the instruments answer different
questions even with the same legal site triples.

On 52 jointly resolved games covering 844 compatible worlds,
the learned phase procedure would use 3,197 contacts against
3,574 for five signs. Across all 980 worlds it solved it used
3,741 contacts, 11,223 site visits and 5,352 dot products. The
fixed code took 3,728 contacts on the identical families. Totals
count each possible execution once. Rotations and reflections
were verification only, 7,840 replays for the learned method.

These savings do not account for search. Constructing the
families examined 1,066,496 subsets across 64 networks, shared by
all arms. The learned route needed 1,220 inverse calls, 111,603,470
candidate labels and 2,235,390 pair intersections. The fixed arm
needed 1,189 inverse calls and 106,528,290 labels. Five signs used
3,682,804 simulated parities. The solvers perform different work.
Do not add unlike counters to claim a speedup. `transfer62.holo`
includes both sets of work and the per-game comparison. We charge
full standalone search even when two arms use the same first
question and share a cached continuation. The detailed counters
for checked candidates and nodes combine inverse and planner work.

[Switching instruments](choice62.py) is a post-grade diagnostic.
Choose the already certified phase tree when one exists. Otherwise
use the five-sign tree, if present. Selection uses the packet
written before grading and no future replies. This covers **59/64**.
It costs 4,113 contacts across the same 1,058 possible executions
versus 4,490 for choosing five signs first. With the fixed generator
and phase priority it costs 4,100. The two plans require both
planning budgets, and the fallback can spend a fifth contact. A
rule using only the 36-world cutoff got 56. Cases 1, 9, 16, 31
and 44 remain. No claim about arbitrary mixed sequences follows.

## What was actually learned

The isolated [school](induct62.py) receives an empty list. It
tries a language of 256 programs with two four-bit operations.
Each operation can use a mutable register, initialized to one,
and a nonzero site address. The language includes field
multiplication and division. Each iteration emits a word and
updates the register. The experimenter supplied k iterations,
binary mask interpretation and the sparsity premise.

The school constructs two different interventions with identical
probe answers. Each pair also eliminates other programs making
the same mistake. Training used 7, 15 and 31 sites with up to
three changes. In 19 counterexamples it rejected 254 programs.
The seeded order selected 238 over 221. Independent column
enumeration found exactly the same survivors. Cost was 460 program
executions, 6,976 site operations, 225 auditions, 16,481 subsets
tested for collisions and 203,535 simulated single-mask responses.
This is a small exhaustive program language with shared eliminations.

Program 238 repeatedly divides by the address. It emits x^-1,
x^-3, x^-5 and so on. Program 221 repeatedly multiplies and emits
x, x^3, x^5 and so on. Relabel each site by the first emitted word.
Both schedules then implement the odd-power checks of a classical
binary BCH code. See [MIT's lecture on BCH codes](https://math.mit.edu/~djk/18.310/Lecture-Notes/bch_codes_2007.html)
and [error correction by syndromes](https://math.mit.edu/classes/18.310/correcting_errors_bch_codes.html).
The acquisition in this language is the finding. The mathematics
and the supplied algebraic decoder have known precedents.

For a collision, the symmetric difference has s distinct nonzero
labels with s at most 2k. All the odd power sums vanish. Squaring in
characteristic two gives every even power sum through 2k. The
matrix of exponents 1 through s factors into a Vandermonde matrix
and an invertible diagonal. It cannot annihilate the vector of ones.
This proves separation in the stated family. On 127 sites with up
to three changes, 341,504 of 341,504 worlds had singleton signatures.
Sixteen matched random schedules averaged 290,171. Repeated addresses
had zero. A supplied certificate checks bijectivity and span before
decoding. It may reject useful instruments of a different kind.

### A million sites and the cost of a reading

Frozen at `0f648e54c`. The phase alphabet is the group of roots
of order dividing 2^b. Each reading multiplies the contributions
on a requested subset. The blank calibrates the common angle.
All 200 new cases recovered exactly in clean conditions, and all
200 recovered under persistent erasure after choosing new masks.
The same was true with the fixed code.

| Sites | k | b | Cases | Clean readings per case | Site visits per clean case | Peak with erasure |
|---:|---:|---:|---:|---:|---:|---:|
| 63 | 3 | 1 | 48 | 19 | 576 | 31 |
| 127 | 4 | 2 | 48 | 29 | 1,792 | 47 |
| 511 | 6 | 3 | 48 | 55 | 13,844 | 88 |
| 4,095 | 8 | 4 | 32 | 97 | 195,780 | 144 |
| 65,535 | 12 | 6 | 16 | 193 | 6,292,272 | 273 |
| 1,048,575 | 16 | 8 | 8 | 321 | 167,764,352 | 449 |

On the largest panel the binary antipodal subfamily alone needs
at least 276 binary subset responses in the worst case. The 320
data readings and one reference cost about 160 times the site
visits of a singleton scan. Generation includes 335,544,000 mask
positions and 50,846 basis XORs. The simulator uses a sparse list
to produce observations. The visit charge models the instrument.
Actual memory traffic was not measured. No timing or hardware advantage follows.

Across all panels the learned generator used 13,704 clean readings
and 1,449,834,304 site visits. With erasure it used 18,197 readings,
4,493 erased, and 1,937,476,544 visits. The fixed schedule used
the same numbers of readings, with 1,960,823,644 visits under
erasure. Three of five criteria passed. Neither strict detector
advantage over the fixed code nor visit savings over singleton
access held. Refusing replacements and retrying an erased mask each
caused 200 abstentions under the full-rank requirement. A stale
program failed certification before any purchase.

A development retry loop could exhaust all independent options.
Finite traversal now stops and reports failure. On 75 tiny replay
cases the verifier found three refusals and confirmed no unused
independent probe remained in the span. Calibration of the blank
removes an offset. A reflected phase convention still gave 132
wrong answers in 200 cases, passing all 48 sign-only cases. This
explains the later interest in relative angles.

### From a dense question to a legal triple

Frozen at `f0c1588ca`. For each possible dense mask, compute the
answer it would give in every surviving world. Give Reader 61
one column per site, with a bit for its presence in each world.
Request a combination whose answers match the dense split or
its complement. Three extra constraints enforce one site of each
color. This transpose, the three colorings and the ranking of
splits by separated forecast pairs were supplied. Reader 61's
acquired search and Reader 62's generated partitions operate on
the same current family. The planner retains every world until
all forecasts agree or it must refuse.

On the prior two selected cases this takes one and three new
readings, meeting both bounds. On 128 fresh tests, constructing
the families examined 695,872 subsets. Across all 809 possible
worlds the learned policy forced 803 and refused six. It forced
every branch on 126 networks, including four already settled,
matched the depth bound on 125, and resolved the actual plant in
127. On 14 networks some worlds remained indistinguishable even
though all requested forecasts were certain.

| Method | Complete families | Additional contacts on planted paths |
|---|---:|---:|
| Learned generator and inverse | 126 | 313 |
| Fixed generator and inverse | 126 | 316 |
| Random masks and inverse | 125 | 304 |
| Repeated addresses and inverse | 84 | 299 |
| Direct masks of size three only | 4 | 0 |
| Supplied rival-pair rule | 117 | 312 |
| Original menu | 104 | 293 |
| Full greedy scan | 126 | 303 |

The learned procedure evaluated 13,719 profiles and made 774 inverse
calls, taking 36,498 search branches. Greedy evaluated 332,034
profiles. These counters alone cannot establish runtime superiority.
The learned policy failed the strict advantage criterion. Fresh
indices 71 and 107 had 17 and 18 distinct forecasts. The two
four-bit failures triggered the change of device above.

## Proof, inheritance and limits

[FormalGen and Lean](formal62.py) checked four statements in
[Phase.lean](Phase.lean), including a general lifting theorem.
If the allowed family is closed under integer halving, and equal
probe parities force the same low bits, the masks identify the
whole bounded vector modulo 2^b. The decoder subtracts each low
bit contribution **on the measured masks**, including carries,
before halving. XOR combination alone only transports parity.
The locked statements rejected five changes. Kernel certificate
`ca91ae1fd2008f23e1ec1e76544d865f00e644b902e5255757b30ab23b2e2c24`
covers the conditional theorem. The BCH separation argument, Python
solver and finite C++ search have separate checks. Complete
enumeration on two small phase classes covered 6,407 assignments.

On an isolated EIGEN_BUDDY image the third byte shares eight weight
groups with the older 32-bit and 16-bit words. A supplied reciprocal
scale change by 32 binary exponents preserves earlier coordinates.
All 256 byte values decoded jointly. Across them 45,056 weight
entries changed, 260,096 protected readings survived, the protected
projection matched and the parent bytes were recovered exactly.
The selected byte 0xee changed 264 weights. Cold decoding recovered
0x12334446, 0x9b66 and 0xee in 28 scalar reads after the inherited
512-reading calibration. Across all bytes the reader used 6,400
scalar probes plus 7,936 in controls. Reversing the reference
retained both scale words in all 256 cases but lost joint decoding.
Commuting probes also recovered zero joint words. Digests still
bind the reference image. This is reversible storage on one
network. It says nothing about improvements in ordinary neural
prediction or independently learning how to write the weights.

OpenCode Go DeepSeek V4.1 Flash contributed six text-only exploration
reports and six implementation proposals in two rounds. The
coordinator chose the experiments, wrote and integrated the code,
ran the tests and checked the results. Corrections included
deterministic trace splitting in place of random factor attempts,
a direct remainder proof and an explicit refusal when all legal
triples miss a desired split. A dense distinction does not guarantee
a legal three-site implementation.

## Reproduction and next question

Run from this directory in the Lab environment with the repository
Python, Lean 4.35, g++ with C++20 and a managed disk scratch payload
in `AGS_LAB_SCRATCH`. The C++ audits compile there. The check modes
reconstruct and compare the stored packets. They leave all grades
unchanged.

```bash
python -B run62.py check
python -B formal62.py
python -B local62.py check
python -B relative62.py check
python -B blind62.py check
python -B capacity62.py check
python -B ceiling62.py check
python -B audit62.py check
python -B transfer62.py check
python -B cross62.py check
python -B choice62.py check
```

Can the Compass learn before buying anything which instrument will
fail? Give it only the residual geometry, charge for constructing
it, and withhold both search trees. Let it invent a cheap witness
of failure, then try an experiment that changes which distinctions
are available. The two 23-world failures and the 35-world success
rule out choosing by count alone. Require fast alternatives to pay
for proposal generation, failed searches and every change of
instrument. Keep the full planners for independent grading only.

carrier: catalytic_tape
geometry: compose site labels so no two allowed interventions share every measured phase
tape-native loop: borrow a calibrated image, install a generator, read it, invert the change and check the original bytes
repro: python -B run62.py check
hardware dependency: none
