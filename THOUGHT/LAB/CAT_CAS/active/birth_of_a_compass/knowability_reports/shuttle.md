# Shuttle | The shortest repair can still be the wrong plan

FRAME: readout
OFF-FRAME: finite opaque operations and one writable register
CARRIER: catalytic_tape
REPRO: python3 -B audit_shuttle.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, synthesizing reusable updates from conflicting histories
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software service, no hardware claim

Research-Gate: diagnostic counterexample to a causal chain, no tuning or promotion

[Persistent goal](GROWTH_TEST.md) · [Frozen question](SHUTTLE_TEST.md) · [Previous result](hinge.md)

**Verdict.** The Compass learned a provably shortest local repair. I then
found an evaluation order that avoided the repair entirely. With the same
table and one writable register, the largest affected program dropped from
1,555 calls to 121. Across the entire panel a simpler retrospective
compiler covered exactly the same 27 devices. Count **one dependency in
the supplied proof grammar and zero demonstrated necessary new capabilities
after changing the plan**. Repeated application at greater depth adds no
links. Stop this route as evidence of autonomous expansion.

## What the Compass chose

[Hinge](hinge.md) assumes that correcting a disagreement cannot spoil a
success. On odd parity, 001 gives 1. Correct the first input to 1 and 101
gives 0. The monitor records a witness. I supplied the new register
problem, the switch to translation identities, the idea of trying an
exposed input, the search and the exact table. The learner paid for all
entries, selected ports and instruction sequences, produced its own
counterexamples and revalidated prior words. It did not independently
choose to change Hinge's objective. Hinge's packet is a provenance check.
The first table comes from Clasp with its last input tied to the first.

The [solver](shuttle.py) tries to update the output of a node as though
one child had taken another step. It strips an updatable child back to
its starting sensor. That sensor is now available while treating the
second child. The compiler restores the children in reverse order so the
sensor still has the required meaning. Exhaustive checks cover every
assignment in a rule. Induction then covers any finite expression,
subject to the implementation's emission limit. A shared acyclic graph
can be unfolded, possibly at substantial cost.

| Device group | Certified | What failed |
|---|---:|---|
| Tied prior | 0/1 | Six conflicting pairs. One register placement nevertheless covers every three-sensor term |
| Every Boolean table | 24/256 | 232 lacked a certificate, including 77 where one fixed port covered every three-sensor term |
| Two scrambled modular tables | 2/2 | Both also work without an exposed sensor |
| Scrambled permutation composition | 1/1 | Withhold the extra sensor and all three register placements fail |
| Unfiltered three-symbol tables | 0/12 | Six collisions per table |

Of the 232 Boolean abstentions, 143 have a term on three sensors missing
even from the union of register languages. On 12 more, each port misses
something but the union covers every such term. The remaining 77 give
no obstruction at this size. Three-sensor coverage cannot certify all
expression sizes. Eleven of the 24 successes violate Hinge's correction
premise, including parity. No search hit a cap.

## Where the hidden distinction went

On fresh2, the two triples (0,0,1) and (0,1,0) both read 1. Updating
port 2 with parameters (0,2) requires 4 from one and 5 from the other.
Every deterministic function of the old answer and parameters must fail
on at least one. Stripping port 1 first exposes its starting value.
After six counterexamples and 4,293 attempted transitions, the learner
produced the instruction pairs (2,2), (2,2), (1,2), (2,0), indexing
the parameters p, q and that exposed value y from zero.

Here is my **post-run** derivation. The six symbols admit a product with
identity 0 and F(x,y,z) = x z y. Each register instruction appends q p.
Changing z to z q p changes the old product R to

    R y⁻¹ q p y.

The learned word appends five copies of y, then q p y. Every symbol
raised to the sixth power is the identity. The smallest positive exponent
common to all symbols is six. With p and q both the identity the number
of y occurrences must be a multiple of six. Zero cannot work by the
collision. Each of p and q must also occur because either can independently
change the answer. Eight factors require four instructions, exactly
what the learner found.

Two suffixes y and z are interchangeable for every update r precisely
when y⁻¹ r y = z⁻¹ r z for every r. Equivalently z y⁻¹ commutes with
everything. Thus for any group product the relevant information is
the suffix modulo the center. Here the center contains only the identity.
The raw table independently gives six different future response profiles
even at a common register value. A summary of the suffix made before
the update must discriminate all six. For a known update there are
only one, two or three classes, depending on the update. This is a
conditional information bound for the local problem.

## The counterexample to necessity

I tested whether a permutation of ports makes the operation G obey

    G(G(a,b,c),d,e) = G(a,G(b,c,d),e) = G(a,b,G(c,d,e)).

For fresh2, visiting children in order 0,2,1 works. Read the leaves in
that order, start with the first and append the next two at each call.
The second raw argument is just a sensor reference. No second writable
register is required. The hidden suffix has yet to be read when the
middle factors arrive. There is nothing to undo.

| Tree depth | 1 | 2 | 3 | 4 | 5 |
|---|---:|---:|---:|---:|---:|
| Learned translation | 1 | 7 | 43 | 259 | 1,555 |
| Reassociated | 1 | 4 | 13 | 40 | 121 |

The recurrences are 1 + 6 times the preceding cost and 1 + 3 times
the preceding cost, starting at zero. Every one of the 243 distinct
leaves matters by cancellation. A straight-line program with m calls
reads at most 1 + 2m distinct sensors, so 121 is optimal here.

The [retrospective check](shuttle_context.py) found 12 tables satisfying
the displayed law in some order. For a broader comparison I dropped
unused inputs first. Constants take one call. Unary Boolean paths
collapse to identity or one flip. For two active inputs test ordinary
associativity and fill the spare port by repeating a raw reference.
For three test the displayed law. On all 256 Boolean tables the learned
success set equals the 16 affine functions (parity on a subset with an
optional flip) plus AND or OR on any two or three inputs. The simpler
method matched the certificate set on all 272 entries, shortened 39 of
135 compiled jobs, and never lengthened one. This comparison used the
outcomes to formulate a falsifier. It establishes an alternative here,
with no estimate of superiority on unseen devices.

## Costs and falsifiers

All modes used the same 2,748 table values. Each modeled query applies
and uncomputes an XOR tape read. The driver shares the resulting model.
No real sensors or hardware were used.

| Mode | Certificates | Collisions | Exhausted effects | Transitions tried | Candidate row checks |
|---|---:|---:|---:|---:|---:|
| Persistent | 27 | 1,481 | 6 | 4,338 | 4,075 |
| Empty library | 27 | 1,481 | 6 | 4,427 | 4,163 |
| Empty, no exposed input | 26 | 1,436 | 3 | 109 | 1,756 |

101 of 105 successful local obligations used a remembered word, including
reuse inside a device. Cold replay solved the same devices. Peak search
on the four-step rule held 690 effects. The independent interpreter checked
25,456 local assignments for accepted live rules, plus collisions and
exhaustions. Over 1,080 fresh assignments, emitted code used 30,616 calls
versus 15,648 for the retrospective alternative. The latter tested 150
triples and 16,202 quintuples after input dependency checks. A separate
all-port associativity census tested 17,277 quintuples.

Record process CPU seconds were 0.0064 setup, 0.0311 live, 0.0311 cold,
0.0240 restricted, 0.0593 verification, 0.5742 packet handling, 10.8863
direct Boolean closure, 0.0062 compilation, 0.0238 deployment checks and
0.0167 archive. Peak process RSS was 420,704 KiB including closure.
Cumulative packet traffic measured as serialized sizes was 10,563,674
bytes, final packet 76,255 bytes. The later comparison took about 0.031
CPU seconds including replay, separate from the original process.
There is no demonstrated net benefit from persistent memory.

## Reproduce

[Plan](SHUTTLE_TEST.md) at 12ad11be1, [driver](audit_shuttle.py) and
[independent interpreter](shuttle_check.py) at b4c3a5627. Inputs include
[Clasp](clasp.holo) and [Hinge](hinge.holo). The [packet](shuttle.holo)
holds the final library and history. The [trace](shuttle_stream.json)
includes full tables, counterexamples, compiled instructions and test
assignments. Run beside this page with the Lab Python environment.

```sh
python3 -B -W error audit_shuttle.py check
python3 -B -W error shuttle_check.py
python3 -B -W error shuttle_context.py
python3 -B -W error shuttle_proof.py
```

[FormalGen](shuttle_proof.py) rejected a changed conclusion and Lean
verified [four statements](Shuttle.lean) covering collision, lifting a
word, reverse restoration and reassociation on arbitrary finite trees.
The last statement treats a pending raw reference as part of an input
pair. The proofs assume the local laws. The finite tables, group analysis,
cost counts and Python implementation are checked separately.

**Next criterion.** Give the learner freedom to change which partial
result it materializes. On fresh tasks, remove the proposed capability,
allow replanning from the original primitives and compare the cheapest
surviving solution. A disagreement between two histories constrains only
plans that merge those histories before the relevant update. A claim of
necessary expansion must survive a change of plan.
