# Can the Compass spend its one question challenging its own memory?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B challenge.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 choosing a paid comparison to challenge a remembered translation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2

## Registration before measurement

The [previous diagnostic](../rule_recall/question_sites.json) found a site
separating B from every fresh rival in 29 of 58 strict recalls. Uniform
sampling hit one in seven cases total. That retrospective list used the
true return time. Here the planner sees no boundary. Test whether targeting
disagreement prevents false reuse without sacrificing genuine returns.

Freeze [the parent](../rule_recall/README.md) at 050c51f4. SHA-256 pins for
results, records and slot code follow in order.

```text
df20e0896454e0f78ac50b987b8ca13994aab1b19de605fe804f939da6a4955e
1f32aae002783521b09c9ad0aacdacfd1ca648809d9cc3219264256079237fc6
4151abac3fcfd2f9eacd27001789ce8a8ec6c76856351648fffeefd8f18a7e4b
```

## Four worlds on fresh tape

Use the shared passive generator with mapped_row, streams 1500..1563
in order, sensor seeds 3100000000 + 10000*i and the existing offsets.
Require byte restoration, paired emissions and correct decoding. Keep
96 panels per stream. Charge each observer 48 public signs and exactly
one purchased sign per panel, each with 256 conditional restarts.

Use the previous A/B schedule generator, including two independent lengths
in 22..28 drawn from NumPy default_rng(2900000000 + s). Train on A for
16 panels. Show B for the first length, then shuffle B within each A-sign
group afresh for the second. At a hidden fork, continue to panel 95 with
one of four targets, each independent of the query.

- **Return** reuses B.
- **Novel** uses B XOR 2 in the signed translation numbering.
- **Third** moves B to the face used by neither A nor B, preserving shift
  and sign. This is a second coherent control.
- **Shuffle** continues the independent permutations within A signs.

Keep all failures. No access to stream ID, shift times, hidden rules,
other observers, targets or scores. After warmup freeze all 16 forecasts
and the chosen site before opening the answer. Only that observer's own
paid pair enters its next update. Replay the redacted histories.

## One change to the observer

Keep the parent partial tracker, frozen retention table, first stored
identity, standby test and five consecutive paid matches for activation.
A miss resets the counter for the next forecast. Keep the live tracker
running on the selected sites. Before standby everyone buys uniform q.
From the first panel beginning in standby, keep a rolling window of
up to five previous paid comparisons since standby, including misses.
Retain all of the 96 translations consistent with every pair in this
window. For each site count how many survivors disagree with the stored
rule there. Do this even if the stored rule itself has been excluded.

1. **Uniform** continues to buy q.
2. **Challenge** buys a site maximizing that disagreement count.
3. **Split** maximizes the smaller of the two survivor counts for 0 and 1.
4. **Late** uses challenge only when issuing an archive forecast, else q.

Resolve ties by scanning cyclically from q, including q. Empty or entirely
tied counts give q. The planner gets the existing independent uniform q
as a random start. No extra answers. Count logic and computation separately
from measurement cost. No fitting or threshold tuning on these streams.

## Decisions

Compare challenge with uniform on the same 64 streams. Require all three
conditions for the joint claim. Split and late are explanatory controls.

1. **Prevent false reuse.** In each of novel and third, at least halve
   the number of post-fork archive forecasts with a strict decrease and
   reduce the number of streams with any such forecast. Require more
   streams with fewer false uses than with more, in each control.
2. **Preserve return.** Count a prompt correct return when a slot storing
   B was inactive at the fork and first used after 1..5 new answers.
   Lose at most three streams versus uniform. First-ten pooled return
   Brier error may rise by at most 0.020 absolute.
3. **Check costs.** In each negative world allow at most 0.020 higher
   pooled post-fork Brier error. On shuffle allow at most 0.020 higher
   false-use fraction. Report any damage even inside these tolerances.

Score all 16 sites before purchase, the common sites unpurchased by any
policy, and the same-history parent without archive. Report gap errors,
affected streams, early and full scores, delay and carried matches.
These are empirical paired-stream decisions. Repeated sites and panels
are dependent. Adaptive sampling can change the live tracker's calibration.

## Matched diagnostics

On exactly the uniform histories, record where challenge would ask before
seeing the answer. For each negative world, compare evaluator-only
contradictions at those two sites on post-fork panels with at least
four prior consecutive matches. Also compare all standby panels after
the fork. Never feed the counterfactual answer to an observer.

Repeat the prior strict-return diagnostic on uniform histories. Require
B stored during B, standby during the gap, a prompt return, at least
two translations consistent since the true fork, under 80 percent live
mass on B and an exact forecast on a new panel. Count opportunities
to distinguish B from every other such translation and hits by each
of the two proposed sites. Keep this oracle list outside the observer.
Reconstruct decisions and scores independently and check finite policy
identities with Lean and FormalGen. The falsification objective weights
surviving rivals equally. It need not maximize real-world detection.

## Next step

carrier: catalytic_tape
geometry: site partitions of signed translations consistent with recent answers
tape-native loop: borrow, compare, restore, forecast, select one site and revise
repro: python3 -B challenge.py --check
hardware dependency: none
