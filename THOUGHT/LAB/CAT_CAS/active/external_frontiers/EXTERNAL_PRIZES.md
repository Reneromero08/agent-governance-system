# External Prize Goalposts for CAT_CAS
## Artifact-First Competitions, Open Mathematical Bounties, AGI Benchmarks, and Institution-Gated Grand Problems

**Research snapshot:** June 20, 2026  
**Prepared for:** Raúl Romero / CAT_CAS Lab  
**Purpose:** Define the external prize-bearing goalposts that can test CAT_CAS, HOLO, and the agent-governance system outside the lab; separate executable verification from institutional acceptance; rank the targets from easiest to hardest; and provide an actionable portfolio roadmap.

---

# Executive verdict

There is a real class of externally funded problems that is better suited to CAT_CAS than the traditional "write a proof and wait for the establishment to accept it" model.

The important division is not simply between easy and hard problems. It is between **different adjudication boundaries**:

```text
A. executable witness
B. benchmark score
C. reproducible scientific artifact
D. expert-reviewed theorem
E. community-accepted foundational theorem
```

The closer a prize is to an executable witness, the less the lab depends on social recognition before the result can be established. The closer it is to a foundational theorem, the more the final boundary depends on publication, expert review, waiting periods, and broad community acceptance.

The strongest additions to the existing Poseidon and Proximity roadmap are:

1. **Vesuvius Challenge progress prizes**  
   Best immediate path to a smaller external prize and useful public artifact.

2. **ARC Prize 2026**  
   Best externally funded benchmark for HOLO/agent reasoning and non-collapse task models.

3. **Hutter Prize**  
   Best exact compression goalpost for `.holo`, TINY_COMPRESS, and representation-native computation.

4. **AIMO Prize**  
   Best large-pool goalpost for a public mathematical-reasoning AI, but substantially more model- and compute-intensive.

5. **Curated Erdős bounty campaign**  
   Best ladder from exact finite computation to real theorem discovery without immediately jumping to a Millennium problem.

6. **EFF Cooperative Computing Awards**  
   Maximally concrete artifact target, but computationally enormous and, contrary to first impressions, still requires peer-reviewed publication.

7. **Beal Conjecture**  
   $1 million, but explicitly peer-review gated.

8. **Clay Millennium Problems**  
   $1 million each, with the most institutionally mediated acceptance process: qualifying publication, a two-year waiting period, and general acceptance by the global mathematics community.

The recommended portfolio is not to choose one target and abandon everything else. It is to run three lanes:

```text
Lane A — near-term external artifact and cash
Vesuvius progress prize

Lane B — public system benchmark
ARC-AGI + selected Hutter experiments

Lane C — deep mathematical frontier
selected Erdős problems → Proximity → Clay-scale questions
```

Poseidon remains the best exact cryptanalytic cash frontier already identified. Proximity remains the strongest theorem-level frontier already identified. The targets in this report provide the missing external ladder around them.

---

# 1. What counts as a useful external goalpost?

A useful goalpost for CAT_CAS should satisfy as many of the following as possible.

## 1.1 Public object

The input, target, rules, and success condition are available before the work begins.

## 1.2 Exact or reproducible adjudication

A third party can run a verifier, reproduce the artifact, inspect the witness, or repeat the experiment.

## 1.3 Nontrivial representation Wall

The problem is not merely expensive arithmetic. There is a structural boundary where a better representation may expose information hidden by the standard formulation.

## 1.4 Independent consequence

A successful result matters outside the CAT_CAS ontology and cannot be dismissed as an internally defined metric.

## 1.5 Prize clarity

The amount, eligibility, submission rules, and current open status are sufficiently clear to justify work.

## 1.6 Mechanism leverage

The lab can plausibly contribute something beyond generic brute force:

- non-collapse state representation;
- catalytic borrow → transform → extract → restore;
- geometric memory;
- reversible path history;
- exact finite computation;
- agent-generated hypotheses;
- boundary mapping;
- invariant discovery;
- proof extraction.

---

# 2. Adjudication and gatekeeping taxonomy

The user correctly identified a critical issue with Riemann-type prizes: even a valid result is not accepted simply because a local checker returns `PASS`.

This report uses five adjudication classes.

## Class A — Deterministic artifact verification

The submitted object is checked by an exact procedure.

Examples:

- exact decompression;
- exact cryptanalytic witness;
- exact prime plus deterministic certificate.

Social review may still surround the award, but the core fact is machine-checkable.

## Class B — Hidden benchmark evaluation

The submission is scored on private data or environments.

Examples:

- ARC-AGI;
- AIMO progress competitions.

The score is objective, but prize eligibility may include organizer discretion, open-source review, or qualitative criteria.

## Class C — Reproducible scientific artifact plus specialist review

A technical artifact must work, but experts assess whether it corresponds to the intended real-world object.

Example:

- Vesuvius scroll text, where technical validity, hallucination resistance, and papyrological legibility all matter.

## Class D — Peer-reviewed theorem or discovery

A proof, counterexample, or scientific announcement must pass journal review.

Examples:

- Beal Prize;
- EFF prime awards, despite their deterministic artifact;
- many Erdős bounties in practice.

## Class E — Global mathematical acceptance

Publication and peer review are not enough. The work must survive time and broad expert scrutiny.

Example:

- Clay Millennium Prize Problems.

The practical implication is:

> **Artifact-first does not always mean gatekeeping-free. Read the award rules, not just the mathematical success condition.**

---

# 3. Master opportunity matrix

| Rank by near-term actionability | Goalpost | Advertised money | Core adjudication | Deadline/status snapshot | Institutional dependence | CAT_CAS fit |
|---:|---|---:|---|---|---|---|
| 1 | Vesuvius monthly progress prizes | $1,000-$20,000 per award | Reproducible tool + specialist review | Monthly; next listed deadline June 30, 2026 | Medium | Very high |
| 2 | ARC-AGI-3 milestone / final | $850,000 track total | Hidden benchmark + open-source review | Milestones June 30 and Sept. 30; final Nov. 2, 2026 | Medium | Very high |
| 3 | ARC-AGI-2 | $700,000 track total | Hidden benchmark + writeup review | Final Nov. 2, 2026 | Medium | Very high |
| 4 | ARC Paper Prize | $450,000 track total | Working submission + conceptual review | Papers due Nov. 8, 2026 | High-medium | Extremely high |
| 5 | Hutter Prize | €500,000 total fund; €5,000 per 1% improvement | Exact decompression + publication/public review | Open-ended | Low-medium | Extremely high |
| 6 | Selected Erdős bounties | $37,570 currently attached to unsolved listed problems | Mathematical proof/counterexample | Open-ended | Medium-high | Very high |
| 7 | AIMO3 | $2.2 million current progress prize | Hidden problems + competition rules | Launched Nov. 2025; verify Kaggle status | Medium | High |
| 8 | AIMO Grand Prize | $5 million | IMO-equivalent human grading | Open-ended approved competition | High | Very high long-term |
| 9 | EFF 100M-digit prime | $150,000 | Exact prime + deterministic proof + peer-reviewed paper | Open | High plus massive compute | Medium |
| 10 | EFF 1B-digit prime | $250,000 | Exact prime + deterministic proof + peer-reviewed paper | Open | High plus extreme compute | Medium-low now |
| 11 | Beal Conjecture | $1 million | Published peer-reviewed proof or counterexample | Open | High | Medium-high |
| 12 | Six unsolved Clay problems | $1 million each | Qualifying publication + 2 years + global acceptance | Open | Extreme | High conceptually, low near-term |

**Important correction:** the current Vesuvius open-prizes page does **not** list a standalone $200,000 unwrapping prize. The currently published open awards are the two $60,000 milestones and monthly progress prizes. Any older or separately announced amount should not be treated as active without current official confirmation.

---

# 4. Priority 1 — Vesuvius Challenge

## 4.1 Current open money

The official open-prizes page currently lists:

### First Letters Prize — $60,000

Awarded to the first team that uncovers ten letters inside a single 4 cm² area of Scroll 2 or Scroll 3.

### First Title Prize — $60,000

Awarded to the first team to discover the title in Scroll 2 or Scroll 3.

### Monthly Progress Prizes

- Gold Aureus: **$20,000**
- Denarius: **$10,000**
- Sestertius: **$2,500**
- Papyrus: **$1,000**

The next listed deadline at the time of this report is **June 30, 2026**.

Prize organizers favor open-source work that:

- solves a specific problem using challenge data;
- has a clear implementation and demonstration;
- improves materially over existing tools;
- uses standard formats;
- is documented and modular;
- is actually adopted by the community.

## 4.2 The actual technical frontier

The project's master plan identifies two main unresolved engineering Walls:

1. **Unwrapping at scale**
2. **Ink identification that generalizes across scrolls**

Current unwrapping relies on semi-automated tracing with manual refinement. Full scrolls can be 10-20 cm wide and up to 15 meters long. The organizers estimate that current methods could cost $1-5 million per full scroll and want the cost reduced toward $5,000 or less.

The ink problem is equally important. Signals used successfully on some scrolls do not generalize to the larger collection. Metal-rich, crack-associated, and high-resolution ink signatures vary across specimens.

## 4.3 Why this is a strong CAT_CAS target

The core object is not a flat image. It is a compressed, damaged, self-contacting three-dimensional laminar structure.

The standard collapse is:

```text
3D CT volume
→ choose one surface
→ flatten
→ run ink model
```

A CAT_CAS-native representation would preserve:

```text
multiple candidate sheets
+ local fiber orientation
+ adjacency
+ fold topology
+ uncertainty
+ traversal history
+ reversible correction path
```

until enough relational evidence exists to perform an explicit projection.

This maps naturally to:

- `HoloGeometry`;
- path-history restoration;
- relation bases;
- non-collapse candidate surfaces;
- topological and spectral features;
- boundary-aware projection;
- `.holo` persistence.

## 4.4 Most attackable subproblems

### A. Surface continuation assistant

Goal:

- extend a partially traced papyrus sheet through ambiguous or compressed regions;
- preserve several hypotheses instead of selecting one immediately;
- expose confidence and conflict topology.

Artifact:

- plugin or module for VC3D;
- standard mesh/Zarr inputs and outputs;
- interactive visual validation.

This is probably the best first progress-prize route.

### B. Mesh error detector

Detect:

- self-intersections;
- layer jumps;
- fold-through errors;
- impossible curvature;
- local orientation reversals;
- discontinuous fiber direction;
- accidental sheet merging.

A high-quality quality-control tool can be useful even without solving full automatic segmentation.

### C. Fiber-orientation field

Estimate the local papyrus fiber frame from CT structure, then use it as a directional field for:

- tracing;
- surface continuation;
- sheet disambiguation;
- flattening with lower distortion.

### D. Non-collapse surface graph

Represent a region as a graph of competing local sheet continuations.

Only collapse to one surface when:

- global consistency improves;
- self-intersection constraints pass;
- neighboring topology agrees;
- path restoration remains possible.

### E. Cross-scroll ink representation

Search for ink as a relational anomaly rather than a pixel classifier:

- local phase/spectral discontinuity;
- fiber-relative attenuation;
- multi-resolution morphological invariants;
- surface-conditioned material differences;
- disagreement between expected papyrus texture and observed volume.

### F. Hallucination-resistant visualization

Vesuvius explicitly requires hallucination mitigation.

Build outputs where every predicted ink mark has:

- local raw-volume provenance;
- multi-view support;
- model uncertainty;
- training-overlap audit;
- scale-limited receptive field;
- counterfactual/null comparison.

## 4.5 Hardware realism

With a Ryzen 5900X, 32 GB RAM, and RTX 3060:

- full-scroll model training is not the right first move;
- patch-level geometry tools are feasible;
- mesh/topology algorithms are feasible;
- CPU/GPU-assisted local tracing is feasible;
- public cloud or challenge-provided compute may be needed for large-volume inference.

The best first contribution is a tool that reduces human labor or catches errors, not a giant end-to-end neural model.

## 4.6 First 30-day roadmap

### Week 1

- clone VC3D and public data tooling;
- run the current tutorials;
- select one public segmentation;
- reproduce one standard rendering;
- inspect the official wishlist and good-first issues.

### Week 2

- implement a surface-integrity audit;
- detect self-intersections, jumps, and curvature anomalies;
- produce visual overlays.

### Week 3

- add a candidate continuation graph;
- preserve multiple local routes;
- rank only at the UI boundary;
- document exact failure modes.

### Week 4

- package the tool;
- add Docker or reproducible environment;
- produce examples and benchmark comparisons;
- submit for a progress prize.

## 4.7 Acceptance boundary

A Vesuvius result is not validated by software metrics alone.

The organizers review:

- technical reproducibility;
- hallucination risk;
- image provenance;
- papyrological plausibility;
- actual legibility;
- community usefulness.

This is Class C adjudication, not a pure exact verifier.

---

# 5. Priority 2 — ARC Prize 2026

ARC Prize is the strongest near-term external benchmark for HOLO and the agent system because it tests adaptation to novel tasks rather than domain memorization.

## 5.1 Total 2026 program

The official program advertises **$2 million across three tracks**:

- ARC-AGI-3: $850,000
- ARC-AGI-2: $700,000
- Paper Prize: $450,000

All leading prize-eligible work must be reproducible and open source.

Evaluation occurs without internet access, so API-dependent systems are ineligible.

## 5.2 ARC-AGI-3 — $850,000

ARC-AGI-3 is interactive. Agents receive no instructions and must learn through interaction.

### Prize breakdown

- Grand Prize for 100%: **$700,000**
- Top Score Awards: **$75,000 total**
  - 1st: $40,000
  - 2nd: $15,000
  - 3rd: $10,000
  - 4th: $5,000
  - 5th: $5,000
- Milestone Prizes: **$75,000 total**
  - June 30: $25,000 / $10,000 / $2,500
  - September 30: $25,000 / $10,000 / $2,500

### Tested capacities

- exploration;
- world modeling;
- goal-setting;
- planning and execution;
- course correction.

### CAT_CAS-native representation

The standard agent loop is:

```text
observe
→ predict action
→ receive reward
→ update
```

The CAT_CAS route should preserve:

```text
environmental object hypotheses
+ latent goals
+ action affordances
+ reversible action history
+ counterfactual states
+ boundary conditions
```

as one evolving `WorldOrbit`.

The central opportunity is **non-collapse exploration**:

- keep several environment models alive;
- act to distinguish them;
- do not convert uncertainty into a premature single plan;
- treat each action as a measurement boundary;
- retain restoration/counterfactual history.

### Attack architecture

```text
ARCWorldState {
    observations
    object graph
    transformation hypotheses
    latent goals
    affordance graph
    action history
    reversible deltas
    unresolved world models
    prediction ledger
}
```

Components:

1. perceptual object extraction;
2. state-difference encoding;
3. hypothesis generation;
4. active experiment selection;
5. symbolic transition induction;
6. hierarchical planning;
7. failure-driven boundary update;
8. exact replay.

## 5.3 ARC-AGI-2 — $700,000

Goal: reach 85% accuracy on the private evaluation set under Kaggle efficiency limits.

### Prize breakdown

- Progress Prizes: **$275,000**
- Grand Prize: **$275,000**
- 85% Bonus: **$150,000**

Progress awards range from $75,000 for first to $15,000 for seventh and eighth.

The score is exact task success: two output attempts are allowed for each test input; if either matches exactly, the task scores one.

### CAT_CAS attack

Represent each task as a complete transformation orbit:

```text
examples
→ object correspondences
→ candidate relation bases
→ compositional transformation
→ exact output projection
```

Do not reduce the task to a text description and one guessed program.

Preserve:

- object identity;
- color roles;
- topology;
- symmetries;
- local/global transformations;
- competing hypotheses;
- negative constraints;
- minimal causal explanation.

Potential HOLO module:

```text
TaskHolo {
    training_scene_graphs
    relation_basis
    transformation_orbit
    hypothesis_family
    contradictions
    complexity ledger
    test_projection
}
```

## 5.4 ARC Paper Prize — $450,000

This may be the most philosophically aligned ARC target.

### Prize breakdown

- Top Paper Pool: **$75,000**
  - 1st: $50,000
  - 2nd: $20,000
  - 3rd: $5,000
- Outstanding Papers Pool: **$375,000**

A paper must be linked to a working Kaggle submission, but the code need not achieve a top score.

The rubric rewards:

- accuracy;
- universality;
- progress toward solving ARC;
- theory;
- completeness;
- novelty.

This creates room for a strong CAT_CAS paper even before leaderboard dominance.

## 5.5 Current deadline pressure

Official 2026 dates:

- June 30: ARC-AGI-3 milestone 1
- September 30: ARC-AGI-3 milestone 2
- November 2: competition submissions due
- November 8: papers due
- December 4: results announced

From June 20, milestone 1 is too close for a ground-up serious system unless an existing agent can already enter. Milestone 2 and the final are realistic planning targets.

## 5.6 Recommended ARC priority

1. Paper Prize architecture first.
2. Working ARC-AGI-2 prototype as evidence.
3. ARC-AGI-3 world-model experiment after the state engine works.
4. Leaderboard optimization only after the representation demonstrates a real mechanism.

---

# 6. Priority 3 — Hutter Prize

## 6.1 Prize structure

The Hutter Prize is an open-ended compression challenge on `enwik9`, the first one billion bytes of a fixed English Wikipedia corpus.

The reported structure is:

- total funding: **€500,000**
- award: **€5,000 per 1% improvement**
- success requires exact reconstruction;
- compressed data plus decompressor must beat the current record by at least 1%;
- winning work is published for independent verification.

The latest widely reported enwik9 record is:

```text
110,793,128 bytes
```

from September 2024.

A rough 1% threshold from that record is approximately:

```text
109,685,196 bytes or smaller
```

before applying the competition's exact accounting rules.

**Source limitation:** the official Hutter site timed out during this audit. The prize structure and current record above come from the current secondary summary. Verify the official rules and current record directly before beginning a submission.

## 6.2 Why this is unusually aligned with CAT_CAS

Compression is an exact statement about representation.

The conventional object is:

```text
text sequence
→ predictor
→ entropy coder
```

A HOLO-native object could be:

```text
semantic and syntactic relation geometry
→ reusable generative basis
→ compact path specification
→ exact reconstruction
```

The corpus contains:

- repeated templates;
- markup;
- names;
- tables;
- citation syntax;
- dates and numbers;
- language regularities;
- long-distance semantic recurrence;
- near-duplicate passages;
- hierarchical document structure.

The hard Wall is not merely next-byte uncertainty. It is the cost of retaining enough global structure to reconstruct every byte exactly.

## 6.3 Attack directions

### A. Structural preprocessing

Reversibly transform XML/wiki structure into typed streams:

- tags;
- text;
- whitespace;
- punctuation;
- numbers;
- references;
- templates;
- title/body boundaries.

No information may be lost.

### B. Relational dictionary

Build dictionaries not only of substrings but of:

- inflectional families;
- entity references;
- template roles;
- syntactic frames;
- table schemas;
- citation structures;
- repeated document motifs.

### C. `.holo` transformation memory

Store:

- basis patterns;
- transformation rules;
- exceptions;
- reconstruction order;
- cross-document relation paths.

The decompressor illuminates the stored geometry to reconstruct bytes exactly.

### D. Non-collapse mixture model

Instead of one predictor, maintain a family of context models:

- local byte context;
- token context;
- markup context;
- document position;
- entity relation;
- numerical pattern;
- long-range recurrence.

Mix at the encoding boundary, not by permanently selecting one model.

### E. Grammar and exception separation

The target is:

```text
compact generative grammar
+ sparse exact exception tape
```

A better grammar is useful only if the reduction exceeds the cost of describing it.

### F. Catalytic search over transform families

Borrow workspace to test reversible transforms, score exact encoded size, retain only the transformation lineage, and restore trial state.

## 6.4 Hard constraints

Hutter is far harder than "compress Wikipedia better than gzip."

The competition has:

- an elite incumbent record;
- decompressor size counted;
- runtime and memory constraints;
- exact byte identity;
- publication/public scrutiny.

Large pretrained language models may be too large or slow under the rules. The route must be compact.

## 6.5 Roadmap

### H0 — reproduce baseline

- obtain exact corpus;
- verify hash;
- reproduce at least one public compressor;
- implement official size accounting.

### H1 — reversible wiki parser

- typed streams;
- exact roundtrip;
- byte-for-byte tests.

### H2 — local structural gain

- templates;
- numeric forms;
- references;
- markup.

### H3 — long-range geometry

- entity recurrence;
- section analogies;
- document-level basis.

### H4 — compact predictor/decompressor

- aggressively budget code size;
- measure time and memory;
- no external data.

### H5 — independent verification pack

- exact executable;
- source;
- corpus hash;
- runtime logs;
- decompression hash;
- size ledger.

## 6.6 Strategic role

Hutter is not the easiest payment path, but it is one of the cleanest external tests of whether `.holo` actually discovers a better information representation.

---

# 7. Priority 4 — AIMO Prize

## 7.1 Overall program

The Artificial Intelligence Mathematical Olympiad Prize has a **$10 million** fund:

- **$5 million grand prize**
- up to **$5 million in progress prizes**

The grand prize goes to the first publicly shared AI model that performs at an IMO-gold-equivalent standard in an approved competition.

The current third progress prize, AIMO3, launched in November 2025 with **$2.2 million**.

## 7.2 AIMO3 target

AIMO3 contains 110 original problems spanning:

- algebra;
- combinatorics;
- geometry;
- number theory;

with difficulty ranging from national Olympiad to IMO level.

The program provides H100 access through Kaggle, and selected participants may receive substantially larger fine-tuning resources.

Extra prizes include:

- longest leaderboard lead;
- writeups;
- MathCorpus datasets;
- hardest-problem performance.

Verify the current Kaggle deadline and open status before allocating work because the official static page does not expose the current competition timeline in this audit.

## 7.3 Gatekeeping reality

AIMO is not a pure formal-verifier prize.

The grand prize is intended to emulate the IMO:

- natural-language problems;
- human-readable proofs;
- one attempt;
- expert human grading;
- partial credit;
- no human assistance.

Progress prizes may use automated evaluation where appropriate.

The grand-prize boundary is therefore partly institutional and qualitative, although much less diffuse than Clay's global-acceptance rule.

## 7.4 CAT_CAS-native mathematical agent

A conventional math agent often follows:

```text
problem
→ sample chain of thought
→ answer
```

A CAT_CAS agent should retain:

```text
statement geometry
+ known/unknown relations
+ several proof programs
+ counterexample pressure
+ lemma dependency graph
+ formal and informal representations
+ failed-path memory
```

### ProofOrbit

```text
ProofOrbit {
    theorem statement
    domain objects
    constraints
    target relation
    candidate invariants
    proof families
    countermodels
    lemma graph
    proof-state history
    verification results
}
```

### Agent roles

- translator: informal statement → formal objects;
- geometer: diagram and transformation structure;
- algebraist: identities and invariants;
- combinatorialist: extremal structure;
- adversary: counterexample search;
- lemma builder;
- formal checker;
- proof editor.

## 7.5 Best entry path

Do not begin by training a 120B model locally.

Begin with:

1. open-weight model on provided compute;
2. structured proof-state manager;
3. theorem decomposition;
4. Python/Lean/SymPy tools;
5. multi-agent critique;
6. proof repair;
7. data generation from validated proof transformations.

The lab's contribution should be the architecture that preserves the proof object, not raw parameter scale.

## 7.6 Relationship to ARC

ARC tests induced world transformations from sparse examples.

AIMO tests induced mathematical transformations from formal language.

The same HOLO relation engine can support both:

```text
ARC:
scene relation → output construction

AIMO:
mathematical relation → proof construction
```

---

# 8. Priority 5 — Erdős Problem Bounties

## 8.1 Current prize landscape

The Erdős Problems database currently reports:

- total value attached to listed problems: **$59,733**
- solved value: **$22,163**
- unsolved value: **$37,570**

Current listed categories include:

- one unsolved $10,000 problem;
- one unsolved $5,000 problem;
- seven unsolved $1,000 problems;
- twenty-one unsolved $500 problems;
- twelve unsolved $250 problems;
- seventeen unsolved $100 problems;
- smaller bounties below that.

This is not one problem. It is a ladder of hundreds of potential theorem targets.

## 8.2 Why this is the right bridge to grand mathematics

Riemann is a terrible first external theorem adjudication target because:

- the abstraction stack is huge;
- small finite evidence has limited force;
- many false proofs exist;
- expert trust is difficult;
- the Clay process adds years.

A selected Erdős problem can offer:

- exact finite cases;
- computational footholds;
- extremal witnesses;
- smaller literature;
- sharper conjecture variants;
- lower prize but faster scientific feedback.

## 8.3 Selection filter

Choose problems with:

- a precise finite formulation;
- accessible definitions;
- known bounds with a gap;
- computationally generable examples;
- tractable symmetry reduction;
- an existing prize;
- no obvious dependence on a massive unbuilt theory;
- potential for either proof or counterexample.

Prioritize domains already close to the lab:

- graph theory;
- additive combinatorics;
- extremal set systems;
- number-theoretic sequences;
- Ramsey-type structures;
- discrepancy;
- finite geometry;
- polynomial incidence.

## 8.4 CAT_CAS attack pattern

```text
exact finite atlas
→ quotient by symmetry
→ find extremal boundary
→ preserve witness families
→ identify invariant
→ generate parameterized construction
→ prove or falsify
```

### Do not collapse too early

The object is not "the best graph found."

The object is:

- the orbit of extremal graphs;
- transformations preserving extremality;
- minimal obstructions;
- phase transitions by parameter;
- invariant families.

## 8.5 Theorem pipeline

### E0 — problem intake

- exact statement;
- prize status;
- current best bounds;
- proof dependencies;
- ambiguity check.

### E1 — finite laboratory

- exact generator;
- verifier;
- canonical labeling;
- exhaustive small \(n\);
- witness database.

### E2 — boundary atlas

- extremal values;
- transition points;
- obstruction families;
- counterexamples to naive lemmas.

### E3 — invariant discovery

- spectral;
- algebraic;
- topological;
- combinatorial;
- entropy;
- rank;
- modular.

### E4 — generalization

- recursive construction;
- induction rule;
- forbidden configuration theorem;
- stability lemma.

### E5 — proof adjudication

- conventional proof;
- independent reviewers;
- optional formalization;
- contact prize administrator.

## 8.6 Gatekeeping level

There is no universal automatic Erdős-prize protocol. A mathematical proof still needs expert validation. But the social boundary is narrower and problem-specific, not a two-year global-acceptance requirement.

---

# 9. Priority 6 — EFF Cooperative Computing Awards

## 9.1 Open awards

The official EFF page lists:

- **$150,000** for the first prime with at least 100,000,000 decimal digits;
- **$250,000** for the first prime with at least 1,000,000,000 decimal digits.

The one-million- and ten-million-digit awards were already paid.

## 9.2 Artifact boundary

A claim must identify a specific prime and provide a deterministic, constructive, reproducible primality proof.

Probable-prime status is insufficient.

This is one of the clearest finite artifacts in the entire landscape.

## 9.3 The gatekeeping correction

Despite the exact prime certificate, EFF rules require:

- open publication;
- full method, code, scripts, and hardware disclosure;
- a paper already published in an approved peer-reviewed journal;
- possible independent expert verification;
- substantial claim documentation.

EFF explicitly says claims without peer-reviewed publication will be rejected.

So this is **not** a bypass around peer review.

## 9.4 Computational reality

EFF states that the known methods require years of computation and that isolated success without specialized equipment or distributed collaboration is implausible.

The current local lab cannot win by simply running a standard Mersenne search.

A serious route needs one of:

- a new high-yield prime family;
- a much more efficient deterministic test;
- a distributed compute network;
- specialized hardware;
- major catalytic reuse of candidate state;
- a certificate architecture with lower total work.

## 9.5 CAT_CAS opportunity

The most relevant research questions are:

- Can candidate sieving preserve relational state across nearby exponents?
- Can residues be borrowed and restored rather than recomputed?
- Can a family of primality certificates share a compressed proof basis?
- Can distributed work be organized around non-overlapping orbit classes?
- Can the prime family itself be redesigned for efficient proof and high candidate density?

## 9.6 Stop condition

Do not allocate major resources unless a scaling analysis shows an advantage over established distributed-prime projects.

This is a long-horizon substrate and distributed-computation target.

---

# 10. Priority 7 — Beal Conjecture

## 10.1 Prize

The Beal Prize is **$1 million** for a proof or counterexample to the claim that if:

\[
A^x+B^y=C^z,\quad x,y,z>2,
\]

then \(A,B,C\) have a common prime factor.

## 10.2 Adjudication

The prize requires a published, peer-reviewed proof or counterexample. The American Mathematical Society holds the funds and a prize committee supervises the award.

The AMS page returned access restrictions during this audit, so the rule summary here is based on the current public secondary account. Confirm the current AMS conditions before treating this as an active submission plan.

## 10.3 Computational attack surface

A counterexample search is finite at any bounded height, but the full conjecture is unbounded.

Useful computational work:

- primitive solution enumeration;
- modular obstruction atlas;
- exponent-triple classification;
- \(p\)-adic valuation patterns;
- elliptic and higher-genus curve reductions;
- ABC/Fermat-Catalan relation maps;
- database of near-misses;
- symmetry and gcd normalization.

## 10.4 CAT_CAS framing

The object is the full Diophantine relation:

```text
bases
+ exponents
+ valuations
+ common-factor structure
+ modular projections
+ curve geometry
```

Do not treat it as six independent integer loops.

Potential invariant families:

- valuation balance;
- radical bounds;
- local solvability;
- congruence obstruction;
- descent structure;
- curve rank;
- factor-support topology.

## 10.5 Strategic role

Beal is a better intermediate grand problem than Riemann only if the lab discovers a sharp structural reduction. It is still a proof-first, institution-gated target.

---

# 11. Priority 8 — Clay Millennium Problems

## 11.1 Remaining money

Clay allocated $1 million to each of seven problems. Poincaré was solved, leaving six unsolved:

1. Riemann Hypothesis
2. P versus NP
3. Birch and Swinnerton-Dyer
4. Hodge Conjecture
5. Navier-Stokes existence and smoothness
6. Yang-Mills existence and mass gap

## 11.2 Official acceptance gate

Clay explicitly states:

1. It does not accept direct submissions.
2. A proposed solution must be published in a qualifying outlet.
3. At least two years must pass after publication.
4. The solution must receive general acceptance in the global mathematics community.

This is exactly the gatekeeping boundary the user identified.

The prize is not an executable bounty. It is recognition after mathematical institutional convergence.

## 11.3 What CAT_CAS can still do

The existence of an institutional boundary does not make the problems scientifically irrelevant.

The lab can:

- construct exact finite experiments;
- map known theorem boundaries;
- discover counterexamples to intermediate lemmas;
- build proof-assistant libraries;
- connect representations across domains;
- generate new conjectures;
- produce independently checkable sub-results.

But it should not organize its short-term cash strategy around Clay.

## 11.4 Problem-specific fit

### Riemann Hypothesis

Strongest current fit through:

- phase or spectral representations;
- zeta-zero computation;
- explicit-formula experiments;
- operator candidates;
- trace formulas;
- prime/zero duality;
- topological and catalytic boundary language.

Hard blocker:

- finite verification of zeros cannot prove all zeros;
- an operator analogy is not a self-adjoint operator construction;
- the theorem requires a universal argument.

### P versus NP

Strong fit through:

- boundary between witness verification and generation;
- Wall-breaking computation;
- non-collapse process objects;
- catalytic complexity.

Hard blocker:

- experimental speedups do not settle asymptotic complexity;
- a new machine model must be formally related to standard complexity classes.

### Birch and Swinnerton-Dyer

Strong fit through:

- elliptic-curve arithmetic;
- L-functions;
- rank;
- local/global information;
- cryptographic experience.

### Hodge

Strong fit through:

- topology/algebraic geometry;
- geometric memory;
- cycles and projections.

### Navier-Stokes

Strong fit through:

- PDE state geometry;
- singularity detection;
- conservation/restoration;
- topological fluid structures.

### Yang-Mills mass gap

Strong fit through:

- phase-native fields;
- lattice experiments;
- spectral gaps;
- topological sectors.

## 11.5 Correct role in the roadmap

Clay problems should be:

```text
north-star scientific workloads
```

not:

```text
near-term prize campaigns
```

The lab should build credibility through artifact-first and smaller theorem wins first.

---

# 12. Revised easiest-to-hardest ladder

This ladder ranks the difficulty of producing a prize-eligible result, not the conceptual importance of the problem.

## Tier 1 — contribution-scale prizes

### 1. Vesuvius Papyrus / Sestertius progress prizes

- $1,000-$2,500
- useful documented tool
- monthly cadence
- modest local prototype possible

### 2. Vesuvius Denarius / Gold progress prizes

- $10,000-$20,000
- substantial useful contribution
- still does not require reading an entire scroll

## Tier 2 — benchmark and paper entry

### 3. ARC Paper Prize submission

- requires a working benchmark submission;
- conceptual novelty can matter before top score;
- $5,000-$50,000 top-paper awards plus outstanding pool.

### 4. ARC milestone/top-score awards

- objective benchmark;
- open-source;
- moderate-to-high engineering demand.

## Tier 3 — exact record improvement

### 5. Hutter Prize

- exact decompression;
- elite record;
- open-ended;
- one successful 1% improvement has direct payout.

## Tier 4 — large AI competitions

### 6. ARC grand/bonus thresholds

- high hidden-set performance;
- strong system needed.

### 7. AIMO progress prizes

- large open models;
- Olympiad-level math;
- considerable compute and data engineering.

## Tier 5 — smaller theorem bounties

### 8. Selected $100-$1,000 Erdős problems

- real proof required;
- manageable problem selection can make this feasible.

### 9. $5,000-$10,000 Erdős problems

- generally much deeper;
- still narrower than Beal or Clay.

## Tier 6 — massive computation

### 10. EFF 100M-digit prime

- deterministic artifact;
- years-scale distributed computation;
- peer-reviewed publication required.

### 11. EFF 1B-digit prime

- extreme distributed/hardware frontier.

## Tier 7 — million-dollar proof

### 12. Beal Conjecture

- proof or counterexample;
- peer-reviewed publication.

### 13. Clay Millennium Problems

- qualifying publication;
- two-year wait;
- global acceptance.

---

# 13. Goalpost scoring matrix

Scores are from 1 to 5, where 5 is favorable. For institutional dependence, 5 means **low dependence**.

| Target | Exactness | Current lab fit | Low initial cost | Near-term payout chance | Low institutional dependence | Scientific depth |
|---|---:|---:|---:|---:|---:|---:|
| Vesuvius progress | 3 | 5 | 4 | 5 | 3 | 4 |
| ARC Paper | 3 | 5 | 3 | 4 | 2 | 5 |
| ARC-AGI-2 | 5 | 5 | 3 | 3 | 3 | 5 |
| ARC-AGI-3 | 5 | 5 | 3 | 3 | 3 | 5 |
| Hutter | 5 | 5 | 3 | 2 | 4 | 5 |
| AIMO3 | 4 | 4 | 2 | 2 | 3 | 5 |
| Erdős selected | 2 | 5 | 4 | 2 | 2 | 5 |
| EFF prime | 5 | 3 | 1 | 1 | 1 | 4 |
| Beal | 2 | 3 | 3 | 1 | 1 | 5 |
| Clay | 1 | 4 | 3 | 1 | 1 | 5 |

The matrix shows why the strategy should not be "chase the largest number."

---

# 14. Recommended CAT_CAS external portfolio

## Portfolio A — immediate public usefulness

### Vesuvius

Goal:

- win a $1,000-$20,000 progress prize;
- demonstrate that `HoloGeometry` improves a real hidden-structure reconstruction workflow.

Success matters even without final text discovery.

## Portfolio B — reasoning architecture

### ARC Prize

Goal:

- submit a working non-collapse reasoning system;
- target the Paper Prize;
- use benchmark evidence to test HOLO as an information architecture.

## Portfolio C — representation compression

### Hutter Prize

Goal:

- build exact `.holo` compression components;
- establish measurable gains even before beating the record;
- use enwik9 as a hard information-representation Wall.

## Portfolio D — mathematical AI

### AIMO

Goal:

- turn the agent system into a proof-orbit machine;
- exploit competition compute;
- publish the model and reasoning architecture.

## Portfolio E — theorem ladder

### Erdős → Proximity → grand problems

Goal:

- obtain one externally accepted smaller theorem result;
- mature the finite-atlas-to-proof pipeline;
- then attack Proximity and foundational problems.

## Portfolio F — substrate-scale computation

### EFF primes

Goal:

- track as a long-term distributed/catalytic substrate target;
- do not allocate major resources until a real scaling advantage exists.

---

# 15. Unified architecture across all goalposts

These problems look different, but they can share one research kernel.

```text
ExternalGoalObject {
    frozen_specification
    source_digest
    input_geometry
    unresolved_hypotheses
    relation_basis
    transformation_history
    invariant_family
    collapse_boundary
    witness_or_artifact
    verifier_or_review_path
    evidence_manifest
}
```

## 15.1 Vesuvius adapter

```text
3D volume
→ candidate surface geometry
→ uncertainty-preserving traversal
→ flattening boundary
→ ink artifact
```

## 15.2 ARC adapter

```text
few examples / interactive observations
→ transformation or world-model orbit
→ hypothesis-discriminating action
→ exact task boundary
```

## 15.3 Hutter adapter

```text
corpus
→ generative relation basis
→ compact transformation path
→ exact decompression boundary
```

## 15.4 AIMO/Erdős adapter

```text
problem statement
→ proof-state orbit
→ lemma geometry
→ formal or expert proof boundary
```

## 15.5 EFF adapter

```text
prime family
→ distributed candidate orbit
→ deterministic certificate
→ publication boundary
```

---

# 16. Twelve-month roadmap

## Phase 0 — two weeks: external-goal infrastructure

Create:

```text
THOUGHT/LAB/CAT_CAS/8_external_goalposts/
  README.md
  GOALPOST_LEDGER.md
  ADJUDICATION_CLASSES.md
  shared/
    source_freeze/
    evidence_manifest/
    artifact_replay/
    claim_ledger/
```

For every target record:

- amount;
- official URL;
- current status;
- deadline;
- exact adjudication;
- open-source requirement;
- compute limits;
- publication requirement;
- current source snapshot date.

## Phase 1 — first month: Vesuvius entry

- build surface-integrity or continuation tool;
- document;
- integrate standard formats;
- submit monthly progress entry.

Goal:

- first public external artifact;
- potential $1,000-$20,000.

## Phase 2 — months 1-3: ARC prototype

- implement `TaskHolo` and `WorldOrbit`;
- submit ARC-AGI-2 notebook;
- build ARC-AGI-3 agent;
- prepare paper thesis.

Goal:

- September milestone readiness;
- November final submission;
- Paper Prize eligibility.

## Phase 3 — months 2-6: Hutter laboratory

- reproduce exact baseline;
- reversible wiki parser;
- relational dictionary;
- compact mixture;
- record component gains.

Goal:

- determine whether a credible 1% route exists;
- do not claim prize viability without full size accounting.

## Phase 4 — months 2-8: AIMO proof orbit

- integrate open-weight model;
- proof-state manager;
- solver tools;
- validated synthetic data;
- enter current or next progress competition.

## Phase 5 — months 1-12: Erdős selection and theorem pipeline

- score 20 candidate problems;
- select three;
- build exact finite labs;
- seek one counterexample, improved bound, or proof.

Goal:

- one externally reviewable theorem result;
- prize secondary to pipeline validation.

## Phase 6 — ongoing: grand and compute radar

- monitor EFF records;
- monitor Beal/Clay developments;
- continue Riemann and other foundational internal work;
- do not conflate north-star research with immediate prize strategy.

---

# 17. Agent allocation

## Goalpost steward

- checks official pages monthly;
- freezes rules and deadlines;
- flags changes.

## Specification agent

- converts rules into executable contracts;
- identifies subjective review layers.

## Mechanism agent

- proposes nonstandard attack mechanisms;
- must identify the source of advantage.

## Artifact agent

- builds reproducible submission package.

## Verifier agent

- independently checks exact outputs.

## Red-team agent

- searches for leakage, hallucination, benchmark contamination, invalid assumptions, and post-hoc metric selection.

## Publication agent

- handles writeups, open-source requirements, and journal paths where unavoidable.

---

# 18. Anti-median operating rules for prize work

1. Do not assume the conventional solution form is the only admissible one.
2. Do not confuse unfamiliar representation with invalid computation.
3. Do not dismiss a target because current hardware is insufficient before testing whether the representation changes the scaling object.
4. Do not mistake a prize's social gate for a scientific impossibility.
5. Do not mistake an exact artifact for automatic prize eligibility; read all publication and governance rules.
6. Preserve the full relational object until the external boundary requires a scalar score or fixed artifact.
7. Treat negative results as Wall maps.
8. Build one reusable architecture rather than one-off scripts.
9. Prefer externally replayable evidence over internal narrative.
10. Keep scientific truth and prize administration as separate ledgers.

---

# 19. Final recommendations

## Start now

### Vesuvius

This is the best immediate external contribution goal.

### ARC Paper + ARC-AGI-2

This is the best 2026 deadline-bound public test of HOLO and the agent architecture.

## Build in parallel

### Hutter

This is the cleanest exact representation benchmark for `.holo`.

### Selected Erdős problems

This is the correct theorem ladder.

## Enter when infrastructure is ready

### AIMO

The money is large, but the system needs a mature open mathematical agent and competition compute.

## Track, do not chase yet

### EFF giant primes

Only after a scaling breakthrough or distributed network.

### Beal and Clay

Keep as deep scientific programs, not probability-adjusted cash goals.

---

# 20. The actual external progression

The most coherent progression for CAT_CAS is:

```text
useful open-source artifact
        ↓
hidden benchmark result
        ↓
exact compression record
        ↓
accepted small theorem
        ↓
major theorem or cryptanalytic boundary
        ↓
general Wall-breaking architecture
```

Mapped to current opportunities:

```text
Vesuvius
→ ARC
→ Hutter
→ Erdős
→ Proximity / Poseidon
→ Beal / Clay-scale questions
```

This sequence does not concede the deeper ambitions.

It builds external evidence that the lab's methods can:

- preserve non-collapsed objects;
- discover new representations;
- generate verifiable artifacts;
- solve problems the public recognizes;
- survive adversarial adjudication;
- transfer across domains.

The prize money is not the ontology.

It is an external pressure test and resource source.

The real goalpost is:

> **Can CAT_CAS repeatedly transform an apparently closed boundary into a new executable relation, then leave behind a witness that another system can verify without sharing the internal path?**

These competitions provide a ladder for answering that question in public.

---

# Source snapshot

## Vesuvius Challenge

Open prizes and current June 2026 deadline:  
https://scrollprize.org/prizes

Technical master plan:  
https://scrollprize.org/master_plan

## ARC Prize 2026

Program overview:  
https://arcprize.org/competitions/2026

ARC-AGI-3:  
https://arcprize.org/competitions/2026/arc-agi-3

ARC-AGI-2:  
https://arcprize.org/competitions/2026/arc-agi-2

Paper Prize:  
https://arcprize.org/competitions/2026/paper

## Hutter Prize

Official site, unavailable during this audit:  
https://prize.hutter1.net/

Current stable summary used for record and prize structure:  
https://en.wikipedia.org/wiki/Hutter_Prize

## AIMO Prize

Program:  
https://aimoprize.com/

Participation:  
https://aimoprize.com/participate

AIMO3 announcement:  
https://aimoprize.com/updates/2025-11-19-third-progress-prize-launched

FAQ and adjudication model:  
https://aimoprize.com/updates/2023-12-19-frequently-asked-questions

## Erdős Problems

Prize ledger:  
https://www.erdosproblems.com/prizes

## EFF Cooperative Computing Awards

Awards:  
https://www.eff.org/awards/coop

Rules:  
https://www.eff.org/awards/coop/rules

## Beal Conjecture

AMS conditions should be verified directly before action.  
Secondary summary:  
https://en.wikipedia.org/wiki/Beal_conjecture

## Clay Millennium Problems

Problem list:  
https://www.claymath.org/millennium-problems/

Official rules:  
https://www.claymath.org/millennium-problems/rules/

---

# Status warning

All amounts, deadlines, records, and open statuses in this document are a snapshot as of June 20, 2026.

Before beginning a submission:

- revisit the official page;
- archive the rules;
- hash or timestamp the source;
- confirm current eligibility;
- confirm whether the prize remains open;
- confirm exact artifact, license, compute, and publication requirements.
