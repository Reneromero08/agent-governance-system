# Related work on the Geometry of Knowability

[The Birth of a Compass](README.md) · Literature notes · 13 December 2026

**Can one observer teach another how to make a distinction that neither
could see at first?** This is a testable question within Generative
Platonism. Q31 asks which experiment is worth buying. Q34 asks whether
the resulting knowledge survives a change of observer.

The [four-port atlas](studies/geometry/geometry_of_knowability/README.md) measures how
often a probe reaches a requested confidence. The [eleven-site clock](studies/memory/autonomous_trust/README.md)
asks which hidden patterns a measurement protocol can distinguish at all.
Start with [LLM-IDEA](#1-when-should-a-scientist-change-the-experiment)
for the limits of an instrument or [Plato’s Key](#6-does-geometric-alignment-let-one-model-use-anothers-memory)
for transfer between observers.

## What can the current instrument reveal?

### 1. When should a scientist change the experiment?

[LLM-IDEA: Identifiability-Driven Experimental Agent for Autonomous Discovery of Mechanistic World Models](https://arxiv.org/abs/2610.11253)

Surya Shetty and Ulisses Braga-Neto · arXiv preprint · 8 October 2026

The authors distinguish three reasons progress can stall. The agent may
need a better search, another experiment within the existing protocol,
or a different protocol. In their *Alien Universe* test the force law
stays fixed while the observation rules change what can be inferred.
They distinguish symbolic proofs from numerical evidence over sampled
experiments. This is the closest precedent here for an agent diagnosing
the limits of its own inquiry.

In [Hidden groups](studies/geometry/hidden_groups/README.md), the Compass recognized 119
of 120 worlds with no usable comparison. In 86 other worlds a comparison
existed but the budget ran out. The learner received a specific law
relating calibration pulses to shared reversals. **Keep those two kinds
of abstention separate** when testing a learner that must discover the law.

### 2. Which patterns survive a change of coordinates?

[Estimation under group actions: recovering orbits from invariants](https://arxiv.org/abs/1712.10163)

Afonso S. Bandeira, Ben Blum-Smith, Joe Kileel, Amelia Perry, Jonathan
Niles-Weed and Alexander S. Wein · First posted 2017 ·
[Applied and Computational Harmonic Analysis 66, 236–319 (2023)](https://doi.org/10.1016/j.acha.2023.06.001)

An orbit contains all versions of a signal related by the allowed
transformations. The authors connect the degree of invariant statistics
to the number of noisy observations needed to recover an orbit in their
Gaussian model.

In the [Compass calculation](studies/memory/autonomous_trust/moments.py), the pattern
keeps its orientation within each event. The thresholds describe what
we could learn from the **distribution of replies across many events**.

| Replies per event | What the distribution reveals |
| --- | --- |
| 2 | Each of the 71 pure shapes has a distinct distribution. |
| 4 | We can tell whether the claimed shape is always correct. |
| 6 | We can identify the proportions in any mixture of shapes. |

The [ambiguity examples](studies/memory/autonomous_trust/spectrum.json) show why the
last step matters. Two mixtures give identical distributions through
five replies, yet a message claiming shape 12 is correct 20% of the
time in one and never in the other. Six readings in a single event
cannot estimate that rate reliably.

## How can an observer build a better representation?

### 3. Which predictions are worth remembering?

[Online Discovery and Learning of Predictive State Representations](https://proceedings.neurips.cc/paper/2005/hash/c3008b2c6f5370b744850a98a95b73ad-Abstract.html)

Peter McCracken and Michael Bowling · NeurIPS 2005

The learner discovers a set of tests whose predicted outcomes describe
the state of a dynamical system. It updates those predictions from a
stream of actions and observations.

[Anonymous memory](studies/memory/anonymous_memory/README.md) gives a concrete reason
to keep a distinction between two histories. Both can reject a rule
today while only one will reinstate it after the next match. A 60-byte
message supported 27 forgetting policies in the experiment. A useful
transfer test is to let the recipient choose its policy **after** the
sender has committed the message.

### 4. How far can better exploration take us?

[Fast exploration and learning of latent graphs with aliased observations](https://arxiv.org/abs/2303.07397)

Miguel Lazaro-Gredilla, Ishan Deshpande, Sivaramakrishnan Swaminathan,
Meet Dave and Dileep George · arXiv, version 4 · September 2023

Different locations can produce the same observation. Given the
observation probabilities, the authors’ eFeX algorithm chooses where to
explore to recover the hidden transitions efficiently.

[Blind geometry](studies/geometry/blind_geometry/README.md) shows where exploration
reaches a limit. Opposite corners give identical transcripts under every
adaptive sequence of the old actions. A new reversible operation
separates them. In [Instrument invention](studies/instruments/instrument_invention/README.md)
the observer constructs a measurement from simpler operations. Sealing
the coupling caused abstention in all 32 controls. Report the cost of
exploration and the cost of changing the instrument separately.

## What can another observer reuse?

### 5. When do different conventions preserve the task?

[Expected Return Symmetries](https://proceedings.iclr.cc/paper_files/paper/2025/hash/595a991a815e7a9d76a5580156d46f3d-Abstract-Conference.html)

Darius Muglich, Johannes Forkel, Elise van der Pol and Jakob Foerster · ICLR 2025

The authors study transformations that preserve expected return, a
broader class than symmetries of the environment. They report better
coordination between independently trained agents meeting for the first
time. Their method requires no list of the environment’s true symmetries.

In [Independent instruments](studies/instruments/independent_instruments/README.md), two
learners agreed in only 5 of 32 runs when four coordinates were equally
slow. Score **agreement on the coordinate** and **success on the task**
independently. A fresh task on which the candidate coordinates disagree
can reveal what the first task left ambiguous.

### 6. Does geometric alignment let one model use another’s memory?

[Plato’s Key](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key)

Vivien Cheng, Jerry Liu, Morris Yau and Chris Ré · Stanford Hazy Research blog · 25 November 2026

The authors fit a rotation and a global scale between hidden states of
language models. They test whether inserting a mapped state changes the
recipient’s factual recall on held-out subjects. Geometric similarity
alone was a poor guide to which layers would transfer well.

In [Forecast validation](studies/memory/forecast_validation/README.md), readers share
a rule for constructing a seven-bit codebook while using private site
names. A message names a shape. Local readings supply the orientation.
The [anonymous memory study](studies/memory/anonymous_memory/README.md) tests whether
a recipient can reuse a history. Both are finite models. Whether language
models use the same mechanism remains open.

## A comparison that would advance the Compass

The six sources establish precedents for parts of the proposed loop.
This review leaves priority open. The [trust experiment](studies/memory/autonomous_trust/LEARNING.md)
asks how much weight a reader learns to give a message under a supplied
model. At the [blind checkpoint](studies/memory/autonomous_trust/lock.json) the decisions
were sealed and the outcomes were unscored.

**Proposed follow-up.** Give two observers different site labels. Withhold
the correct geometry and the separating measurement. Ask the first
observer to exhibit two cases that agree under all old probes but require
different answers. Let it build a reversible measurement and send the
second observer instructions for constructing it. Choose the recipient’s
task after transmission.

Compare instructions, an answer alone, shuffled instructions and
independent discovery at equal measurement budgets. Count calibration,
search and communication separately. Require the recipient to succeed
on fresh cases and to abstain when the coupling is sealed. Include a
solver given the algebra. It tied the teacher on all 496 larger devices
in [Teaching instrument discovery](studies/instruments/teaching_invention/README.md).
Then ask whether the recipient can **build a further measurement**
within budget. In [The Birth of a Distinction](../birth_of_a_distinction/README.md),
two programs gave identical readings. Only the shorter one left room
for a further operation that exposed a hidden relation.

## Lab record

The replay below checks the local clock calculation and blind lock only.
Each external source describes its own methods and evidence.

```text
FRAME: calibration
CARRIER: catalytic_tape
REPRO: cd autonomous_trust && python3 -B run_trust.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 experiment selection and Q34 transfer between observers
BRANCH_STATUS: OPEN
OFF_MOONSHOT: literature notes on finite Compass experiments
```

## Next step

```text
carrier: catalytic_tape
geometry: distinctions preserved by a measurement and by a change of observer
tape-native loop: borrow, apply the probe, read, reverse, verify restoration
repro: cd autonomous_trust && python3 -B run_trust.py check
hardware dependency: none
```
