# Already answered: the repo got there first

> **Operating mode.** The owner iterates fast and breaks things. No phase lock, no
> receipts, no control-plane validation, no re-freezing, no approval. Verification
> happens after a crossing. This file exists so the answer above does not get
> re-derived a sixth time: read it, cite it, move on to the one open question.

- **Date:** 2026-12-01
- **Status:** pointer. This note exists so that the E10-E19 series does not get promoted
  as new work. It was not new. The answers were in the parent tree, with numbers, from
  earlier passes.

- **2026-12-02 (E152):** the wall dynamics record extends to E116-E152. The public even
  tape is information-absent; the half and phase carriers are live when the orientation
  is bound; the open gap is the public binding; the exact order route is the O(N) QPE.
  See `../reports/FINAL_WALL_REPORT.md` sections 6ca-6dh and `../STATE_OF_KNOWLEDGE.md`.

## The question I was about to spend more work on

```text
the bridge avoids k-1 preparations per k-stage pipeline.
does that give leverage, or is it bookkeeping?
```

## Where the answer already is

The wall map itself is in `7_decoder/50_phase_bm_cpu/50_5_10_encoding_wall/REPORT_PHASE5_10.md`
section 3, and it is more complete than the E10-E19 series:

```text
THE WALL IS AN ENCODING WALL
    public data is all even:      cos(2 pi k d / N) = cos(2 pi k (N-d) / N)
    the selecting bit is odd:     sin(2 pi k d / N) = -sin(2 pi k (N-d) / N)
    and it is INFORMATION-ABSENT, not merely non-separable: products of even
    functions are even, so NO lift of any dimension synthesizes it.

THE POSITIVE SIDE
    every symmetric bit is free. a single frozen perceptron reads the LSB
    exactly, and majority vote amplifies it. the even bits are computable.

THE CROSSING SPEC
    a phase-resolving (quadrature) substrate reads d in one non-adaptive shot.
    "On a phase-resolving substrate, the forward walk is unnecessary - the
    algorithm IS dead."

THE PHENOM DIAGNOSIS
    a scalar/real substrate (timing, thermal) is purely even. it can read the
    symmetric bits and can provably never read d. the Phenom is the wrong KIND
    of substrate: an encoding mismatch, not an instrumentation failure.

THE ONE OPEN QUESTION
    synthesizing the quadrature for this construction IS the dihedral HSP
    barrier (Kuperberg 2^O(sqrt n)). so: can the 50.14 construction be
    re-encoded so a phase-resolving substrate reaches the quadrature, or is
    the fold genuine bedrock?
```

Supporting cost and reward results:

```text
2_substrate_expansion/07_quantum_simulator/REPORT_V15_CATALYTIC.md     the cost table
2_substrate_expansion/07_quantum_simulator/REPORT_V16_CLOSED_LOOP.md   the projection is lossy
2_substrate_expansion/07_quantum_simulator/REPORT_V17_CATALYTIC_SELECTOR.md   where the cost goes
2_substrate_expansion/07_quantum_simulator/CLAIM_LEDGER.md             the forbidden claim
```

## The disanalogy that makes E18 invalid as a model

E18 read the orientation off a half-lattice sample of a grating and looked like a crossing.
It is not a model of DCP, and the reason is exact.

```text
a grating is a CLASSICAL FUNCTION. it can be evaluated at any argument for free,
so the half-lattice read costs nothing. sampling at k+1/2 is a quadrature read:
    cos(pi d/N + 2 pi k d/N)  mixes cos and sin, which is why it sees d.
that freedom is exactly what DCP's state does not have. a coset state cannot be
"evaluated at a shifted argument", and synthesizing its quadrature is the HSP
barrier. so E18 demonstrates the crossing SPEC on the one family where the spec
is free, and says nothing about the family where it is not.
```

That is why V15's `Gamma` stays at 0.00136 and why the Phenom diagnosis stands: the
substrate, not the discipline, is the limit.

## V15: preparation is a real cost term, and removing it is not enough

Measured totals, `REPORT_V15_CATALYTIC.md` section 2:

```text
N    cat total  noncat total  classical O(sqrtN)
15       310.1         992.6                3.9
35       565.6       3,183.6                5.9
77     1,727.8      17,402.8                8.8
143    8,857.2     145,197.4               12.0
```

```text
catalytic total      O(N^1.5 log N)
non-catalytic total  O(N^2.5)
```

So catalysis **does** remove the state-preparation term. Preparation is real, and the
term is measurable. But:

> "The classical `O(sqrt(N))` sample search is still cheaper by a factor of `N log N`."

At `N = 143` the catalytic loop costs 8,857 and the classical fallback costs 12. So
`Gamma` against the classical reference is `12.0 / 8857.2 = 0.00136`. The leverage
ratio is three orders of magnitude **below one**, and it is falling.

## V17: the cost does not vanish, it moves

`REPORT_V17_CATALYTIC_SELECTOR.md` sections 1-2:

```text
q restoration error   3.331e-16      exact in the primal state
cotangent momentum    grows exponentially with trajectory length
```

> "The catalytic carrier restores the primal state and hides the cost in the momentum,
> which is exactly the kind of resource transfer the lab forbids."

**That is the trap my `Gamma = k` was walking into.** E19 counts avoided collapses and
does not account for where the cost went. V17 already did this experiment, found the
cost in the cotangent momentum, and named it as a forbidden transfer.

## V16: the projection finding I "discovered" in E18 was already there

`REPORT_V16_CLOSED_LOOP.md` section 3:

> "The user is right that the public input is `(N, a)`, not the even projection
> `cos(2*pi*m*d/N)`. The full trajectory `a^k mod N` is public and contains the
> factorization. The even projection is a lossy compression. The data-processing no-go
> applies to the projection, not the trajectory."

That is E18's entire result, in one paragraph, written earlier. E18 re-derived it at
`N = 15` with an explicit collision and an accuracy table. The collision was worth
having as a check; it was not worth presenting as news.

## CLAIM_LEDGER: the claim is forbidden and the ceiling is set

```text
forbidden claims include:
    catalytic restoration as a compute advantage
    a Small Wall crossing
    P = BQP, P = NP, or any complexity-class collapse

status summary:
    flagship results:         0
    advances toward C5:       0
    claim ceiling:            unchanged, verification only

standing ceiling:
    NATIVE_CATALYTIC_FIBER_PUSHFORWARD_NOT_ESTABLISHED
    SMALL_WALL_NOT_CROSSED
    P_EQUALS_NP_NOT_PROVEN
```

`NATIVE_CATALYTIC_FIBER_PUSHFORWARD_NOT_ESTABLISHED` is the one that lands on E19. The
bridge is a pushforward, and the pushforward is the thing the ceiling says is not
established.

And the ledger already described this exact behaviour:

> "A parallel track spent fifteen passes independently re-deriving the obstruction the
> main line had already formalized, and then measured three useful calibration numbers
> against it. That is worth keeping. It is not worth promoting."

## What E10-E19 actually are

```text
E10  entropy budget of a boundary          re-derivation, with a killing control
E11  per-relation budget                   re-derivation
E12  one involution across two folds       calibration; a clean identity
E13  phase-native reconstruction           new framing, no new obstruction
E14  restoration is free iff it commutes   re-derivation of V17's structure, stated as
                                           a biconditional with a measured tradeoff
E15  general alphabet, prior, n_eff        calibration; the n_eff deflation is useful
E16  access vs representation              calibration; the collision is clean
E17  D for each realization                calibration; 2/3 overlap is a nice closed form
E18  the wall is a projection not a wall   V16 section 3, re-derived
E19  .holo composition law                 the only piece not already present: the
                                           equivariant-link constraint
```

Everything above is a re-derivation of `REPORT_PHASE5_10.md` section 3 and the V15-V17
cost work, in a different vocabulary. The one thing that was not already written down is
the **equivariant-link constraint**
on `.holo` composition: inherited invariants compose over the plain product, relational
ones need the link to commute with the fold. A search for `k-stage`, `pipeline depth`,
`chain of stages`, `stage composition`, and `chained` across the lab returns nothing,
so that specific law is new. It is small, and it does not change the ceiling.

## The honest verdict

```text
does preparation cost?             yes, and V15 measured it: O(N^2.5) -> O(N^1.5 log N)
does removing it give leverage?    no. Gamma = 0.00136 at N=143 and falling
where does the cost go?            into the cotangent momentum (V17), exponentially
is the bridge's Gamma = k real?    no. it is the same transfer, unaccounted
is the claim allowed?              no. "catalytic restoration as a compute advantage"
                                   is on the forbidden list
```

## What I should have done

Searched `THOUGHT/LAB` for the question before building eleven harnesses about it.
`AGENTS.md` says to reuse the working in-lab code and not to duplicate. I duplicated a
recorded obstruction for a session and was one step from promoting it.

If this series is ever cited, it is calibration: sharper statements of a known
obstruction, plus one small composition law. It is not an advance, and the ledger's
"worth keeping, not worth promoting" is the correct disposition.
