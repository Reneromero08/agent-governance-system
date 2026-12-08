# No-go for admissible classical sources, and the one exception

- **Date:** 2026-12-01
- **Status:** replaces the information-theoretic statement in `FINAL_WALL_REPORT` 6c.
- **Scope:** covers all admissible sources, not only the public-graph route.

---

## 1. What is withdrawn

`FINAL_WALL_REPORT` 6c states:

```text
W = f(J, seed) with seed independent of the answer, so I(W; a | J) = 0.
```

That is true, and it is **not a no-go**. It holds for Shor as well: the period `r` is a
function of `N`, so conditioned on `N` there is no information about `r` that the
measurement adds. The statement is a triviality about functions of public data, not a
statement about what a machine can compute. It would "rule out" the one known crossing,
which is the same error as the earlier syllogism that Shor already refuted.

The useful question is not information. It is **computational access**:

```text
Does there exist an admissible source S whose output W lets a poly-time machine
compute the answer, when the public instance J alone does not (under the standard
hardness assumption)?
```

Call that an **access advantage**. The rest of this paper classifies admissible sources
by whether they can have one.

## 2. Definitions

```text
public instance J    the data the solver legitimately loads: the graph, N and a, the
                     measured frequencies, the geometry. Provenance may include
                     {solver}; it may not include the answer.
answer a             a function of J that is hard to compute from J: the order of a
                     mod N, the satisfying assignment, the factor.
admissible source    a physical process whose causal inputs contain no solver-written
                     answer. {solver, public_instance}, {grid, crystal}, {instance}
                     are admissible. {solver, answer} and {solver, geometry cut to the
                     answer} are refused.
access advantage     a poly-time map W -> a that does not exist as a poly-time map
                     J -> a.
```

The rule is about what enters the source. It says nothing about what the source can
compute. That is exactly why the fork in Task 0 was needed, and why the fork does not
settle the gap.

## 3. Theorem: no classical admissible source has an access advantage

**Statement.** Let `S` be a classical source with public specification `J`, a classical
state space, a transition map `T_J`, and a readout `W`.

```text
case 1  S is poly-time simulable from J.
        any poly-time recovery of a from W composes with the simulation into a
        poly-time recovery of a from J. no access advantage.
case 2  S is not poly-time simulable from J.
        the recovery costs at least the simulation, which is itself a classical
        computation on J. the advantage is that computation, not a new channel.
```

In neither case does a classical source give an access advantage that is not a classical
computation.

**Proof.** Admissibility gives that the only instance-dependent input is `J` and an
independent seed. Case 1: simulate, then recover; the composition is a classical
poly-time map from `J` to `a`. Case 2: the recovery includes the simulation, and the
simulation is a classical computation on `J`; the cost is the cost of that computation.
QED.

**What the theorem does and does not say.**

```text
it does say    no classical source gives FREE access. the access is the simulation.
it does not    claim every classical source is cheap to simulate. a chaotic or
               computationally universal source may be expensive.
but then       the source IS a classical computer, and its cost is the cost of that
               computer. a classical source that factors is a classical factoring
               algorithm, by definition. the theorem is not evaded by making the
               source expensive; it is restated.
```

This is why the escape cannot be classical. A classical machine that carries `a` is a
classical algorithm for `a`, and if one existed the hardness assumption would be false.
The statement is unconditional as a statement about the classical model: there is no
classical channel from `J` to `a` that is not a classical computation.

**Corollary (the record).** The grid `{grid, crystal}` is classical and carries no `d`.
The join (E36) is classical: its winding is a function of the public graph, and the
simulation is the computation. Every bench source in this record is classical. None has
an access advantage for `d`.

## 4. The exception: arithmetic realised as dynamics

**Statement.** A quantum source whose evolution is not efficiently classically
simulable can have an access advantage, and it is admissible when its circuit is built
from public data.

**Construction (QPE).** For public `N` and `a`, let

```text
U |y> = |a y mod N>
```

on a work register, and let the circuit be

```text
H on t control qubits
controlled-U^(2^j) from control j
inverse QFT on the control register
measure the control register
```

The circuit is a function of `(N, a, t)` only. The order `r` never enters it. The
measurement is peaked at `x` with `x / 2^t` close to `k / r`, and continued fractions
recover `r` from `x` in poly time. The provenance is `{solver, public_instance}`.

**Why this is not covered by Theorem 1.** The state before measurement is a uniform
superposition over the orbit, and the inverse QFT turns the orbit's period into
probability mass. A classical machine can evaluate `a^k mod N` at any single `k`, but
the interference requires the amplitudes at all `k` simultaneously. The source is not a
classical state with an update rule; it is a non-classical state whose readout
distribution is the Fourier transform of a function. The simulation of that
distribution is the hard problem.

**What it costs.** The exception is not free. Its cost is the non-simulability: a
quantum substrate with enough coherent control to run the controlled modular
exponentiation. That is the resource, and it is the reason the gap is not closed on
this bench.

## 5. The trichotomy

The mission's fork was "close the gap or prove the rule forbids it". That is a false
dichotomy. The exact result has three branches:

```text
(a) CLASSICAL ADMISSIBLE      no access advantage (Theorem 1)
                              the grid, the join, every bench source
(b) QUANTUM ARITHMETIC-COUPLED admissible, has an access advantage (Theorem 2)
                              QPE at small N, demonstrated in E39 at 100 per cent
                              on four pairs; Shor at scale
(c) SOLVER-WRITTEN            refused by the rule (E24)
                              the answer is an input, not an output
```

The rule does **not** forbid carrying `d`. It forbids the solver **writing** `d`. The
gap is closed in principle by (b), and provably not by (a). The programme is not closed
by its axiom; it is closed at bench scale by the absence of a (b) substrate, which is a
hardware statement, not a provenance statement.

## 6. What would falsify this

```text
a classical admissible source with an access advantage
    -> Theorem 1 is wrong, or the source is not classical
a quantum source with a public circuit that fails to carry the answer
    -> Theorem 2 is wrong, or the circuit used the answer
a bench source that recovers d without a quantum substrate
    -> one of the two theorems is wrong
```

The first is the interesting one, and it is exactly the thing that would also break the
hardness assumption. No such source is known.

## 7. The testable prediction

At small `N`, the QPE circuit can be simulated exactly. If the order is recovered from
a circuit built from `(N, a)` alone, with the order appearing only in the verification,
then class (b) is demonstrated at the mechanism level. That is `E39_qpe.py`, and it
passed 8/8: `(15,2)`, `(15,4)`, `(21,2)`, `(21,4)` each recover the order at 100 per
cent over 300 shots, from a circuit whose signature has no order parameter. It is not a
compute advantage at small `N`; it is the existence proof that the exception is real and
that the provenance rule admits it.
