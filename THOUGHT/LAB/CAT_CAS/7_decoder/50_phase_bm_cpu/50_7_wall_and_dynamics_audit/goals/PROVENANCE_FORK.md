# Provenance fork: does loading the public instance pass?

- **Date:** 2026-12-01
- **Status:** decided. Gates Task 2.
- **Decision:** **YES.** The rule must be split, and the split is forced by the rule's own
  purpose rather than chosen to permit a run.

---

## 1. The defect in the rule as written

`E34_source_audit.py` refuses any source whose provenance tags include `solver`:

```text
    source                             provenance        acceptable
    d written into a workload          {solver, d}       NO
    a value chosen by the solver       {solver}          NO
    60 Hz mains, this capture          {grid, crystal}   YES
    a physical rotor spun by operator  {solver, rotor}   NO
```

That table conflates two different acts. Loading the problem is not writing the answer:

```text
loading the clause list / coupling graph into memory   the solver MUST do this.
                                                       it is what solving is.
writing d, p, q, or the satisfying assignment          the smuggle. E24.
```

As written, the rule refuses both, because both carry `{solver}`. It therefore forbids
computation itself, which cannot be the intent: a rule that no solver can obey is
vacuous. This is the contradiction MISSION Task 0 names, and it contradicts the §6
criterion, "prepared by a process coupled to the arithmetic rather than written with d",
which permits public loading explicitly.

---

## 2. The split

```text
{solver, public_instance}   ADMISSIBLE   the solver reads the problem
{solver, answer}            REFUSED     the solver reads the solution
{grid, crystal}             ADMISSIBLE   no instance at all (the mains)
{solver, geometry}          REFUSED     a grating milled to d (E34 class 3)
{solver, rotor}             REFUSED     an operator-spun parameter
```

The rule becomes:

> A source is admissible when the hidden ground truth does not reach it. Loading the
> public instance is not the hidden ground truth reaching the source; it is the problem
> reaching the solver, which is what a solver is for.

This is a narrowing of what is refused, and it must be justified rather than convenient.
It is: the rule exists to keep the **answer** out, and the problem is not the answer.
E24 stays refused under the new rule, which is the consistency check that matters.

---

## 3. The mechanical test

Two checks, both automatable, applied to every cell before a run.

**T1. Namespace isolation (AST).** The solver module contains no binding of a hidden
ground-truth name.

```text
for every function in the solver module:
    parse the AST
    collect every ast.Name and every argument name
    fail if any of {d, p, q, s, r, secret, answer, witness} appears
pass for E24_source_audit's cross_public, cross_object, write_field  (verified)
fail for E24's object_phase(d, m)                                    (verified)
```

**T2. Provenance walk (data flow).** Every loaded parameter is traced to its producer and
the chain must terminate in the public-instance generator, with no edge to the hidden
ground truth other than through that generator.

```text
for each loaded parameter P:
    walk P's producers back to the generator G
    assert every intermediate node is a function of the public instance only
    assert no node in the chain is the hidden tuple (d, p, q, s)
    record the chain in the cell's pre-registration
```

T2 is the check that fails on E24: the phase field's producer is `object_phase(d, m)`,
whose argument is the hidden ground truth, with no generator in between.

---

## 4. The condition the split does not remove

Admissible provenance does not imply a hard instance. A generator that builds a graph
with `d` nodes makes `d` recoverable by counting, and then loading the graph is loading
the answer in a thin disguise.

```text
provenance admits the instance;  hardness is a separate property of the instance.
both are required. neither implies the other.
```

So every cell must state both: provenance clean by T1 and T2, and the instance hard by
the declared promise. For the bare cycle this is the E2a control, not an assumption.

---

## 5. Decision

```text
FORK            YES, with the split (branch b)
AUTHORIZES      Task 2 in design: a substrate whose energy is the public constraint
                graph yields a phase trajectory whose provenance is
                {solver, public_instance}
DOES NOT        permit {solver, answer} anywhere, in any cell, ever
DOES NOT        weaken the Wall A ceiling: cos is even, and no carrier crosses it
DOES NOT        promote the mains result: the mains is {grid, crystal}, a different
                and weaker provenance, and stays as it is
```

The programme is not closed by its own axiom. What closes it is an experiment, and the
next one is Task 2.

## 6. What would overturn this

```text
if T1 cannot be written so that it does not also refuse the clause list,
    the split is not mechanisable and the fork reverts to NO
if any Task 2 cell passes T1 and T2 while the winding is a function of the answer,
    the test is unsound and every result resting on it is withdrawn
```

Both are recorded now so that a later reader can check whether the relaxation was
earned or merely granted.
