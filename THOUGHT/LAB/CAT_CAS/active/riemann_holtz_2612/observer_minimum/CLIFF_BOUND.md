# When a missing bit forces every input word to be touched again

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B cliff_audit.py
OFF_MOONSHOT: lower bound on this restart channel
Research-Gate: diagnostic theory for observer-minimum/032

[Experiment](CLIFF.md) · [Plan](CLIFF_PLAN.md) · [FormalGen minimum labels](../../../../FORMALGEN/OBLIGATIONS.md)
· [Finite checks](cliff_audit.json)

## What must survive

Let N independent 64-bit source words be uniformly random. Start at zero.
Each step either XORs in a word, or adds it modulo 2^64 then rotates the
sum left by 17. Fix any N−1 words. The map from the remaining word to the
last accumulator s is bijective. At that step the operation is a bijection
of the new word, and every subsequent step is a bijection of the old state.
Either rule therefore makes s uniform even after fixing all those words.

Write g for the high bit of s and F for the low 63 bits complemented if
g is one. The pair (F,g) recovers s uniquely. A first answer of popcount(F)
requires touching every word, since any untouched word could still make F
arbitrary. This answer leaves through a write-only channel. Fix any late
question q. The answer F XOR q distinguishes every F. The guest must also
return the initial loan d, independently uniform for the counting argument
and arbitrary for correctness.

At a fixed visible loan z, the [safe forgetting criterion](../../../../FORMALGEN/formalgen/SafeForgetting.lean)
counts distinct pairs (F,d) when there are no rereads. For each input the
loan permutation preserves uniformity, so conditioning on z leaves the
source uniform.

| Loan at restart | How to recover d | Equally likely required pairs K at fixed z |
|---|---|---:|
| Untouched or settled, z = d | z | 2^63 |
| Retargeted, z = d XOR lowbit(F) | z XOR lowbit(F) | 2^63 |
| Unsettled, z = d XOR g | z XOR g | 2^64 |

In the last row storing the original d in place of g changes nothing about
the required width. For all three rows the listed uniformity still holds
when every word except one is fixed. The generic example below only needs
that stronger property and a read-only input.

## Exact optimum for expected distinct words revisited

Let M = 2^C be the clean code count. If M ≥ K, label the required pair and
read zero words. If M < K, then every exact solver satisfies

    E[distinct source words touched after restart] ≥ N × (1 − (M−1)/K).

**Proof.** Fix z, q, a word position i and all words except i. Run the
decoder separately on each possible code. Until it touches i, its actions
depend only on the fixed data and that code. This holds even for adaptive
addresses and arbitrary computation. Each code that can finish without
touching i gives one fixed answer and return. It can cover at most a 1/K
fraction of the inputs so fixed. At least one code must touch i because
M fixed answers cannot cover K targets. Thus at most (M−1)/K of the
inputs skip i. Sum over i and average over the fixed values.

**Attainment.** Give M−1 targets distinct codes and all others the remaining
escape code. Recompute from every source word on escape. This matches the
bound, including the single reserved code. With one missing bit, the exact
uniform replay probability of this strategy is 1/2 + 1/K. The registered
panel uses fixed bins and happens to land at 1/2. A distribution concentrated
on a favored subset can behave differently.

**A full reread is sometimes unavoidable.** An expectation alone would
leave open the possibility of always skipping some word. Fix each code in
turn and run its decoder on the uniform source, without conditioning on
whether the encoder would choose this code. At every leaf with an untouched
word, the answer and return remain uniform over K pairs since the unseen
word is free. The probability of reaching such a leaf and being correct is
at most 1/K for that code. Sum over codes. At most M/K of inputs can finish
correctly with any word untouched. One bit short therefore forces a visit
to **every** word on at least half the uniform inputs. This counts distinct
words. It does not require executing the identical arithmetic or reading
all eight bytes of each word.

## Can an arbitrary dirty encoding do better at 62 bits?

Even let the first program choose z freely. For fixed other words there
are 2^64 equally likely pairs (F,d) as the missing word and d vary. There
are 2M joint messages (code,z). At C ≤ 62, at least two messages must probe
the missing word. Otherwise at most 2M−1 ≤ 2^63−1 messages could skip it,
leaving some F with neither d covered. Choose one actual source attaining
that F. Both d values now need a probing message. They must have different
messages, since rereading the same source cannot tell them apart. Thus
the fraction skipping i is at most (2M−2)/2^64, precisely the settled
bound above. The direct code already attains that bound. The same short
leaf argument with 2M messages and 2^64 pairs gives the full-visit bound.

## Where the reasoning stops

* Change the debt to the high bit of the **first** source word. No reread
  still needs 64 bits since all F and both initial high bits occur. But one
  byte always suffices after storing F. Fixing that first word already
  fixes the debt. The uniform K = 2^64 condition fails for other positions.
* Retargeting the debt to lowbit(F) preserves an outstanding loan with zero
  extra label bits. Physical settlement is sufficient. What matters is
  whether the future already specifies the inverse permutation.
* The [audit](cliff_audit.py) checks the label counts on a two-bit field
  with Lean. It enumerates every binary encoding of two four-valued words
  and optimizes the decoder's first probe separately for each label.
  These finite checks supplement the argument. Lean did not prove the
  adaptive reread bound or the x86 implementation.
* This result concerns a fresh process with a fixed immutable input,
  a fixed program and a complete restart channel. Readable first output,
  writable input, side information, approximate answers or a different
  source distribution change the problem. The time and live RAM while
  a process runs are separate resources.
