# Can the Compass learn when to forget?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B forget.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 learning when to retire evidence about exception locations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2

## Before any new measurements

Start from [online trust](../online_map/README.md) at `13629755`. Pin its
sensor journal SHA-256 to
`7ef0016b3a015feac45399631b15286e3a6f331c478477f076f5aa64f4afcbb6`.
The question concerns memory of **how useful the map is**. Freeze the
underlying partial tracker including its 1/32 prior refresh. Change
only the fraction of old evidence retained after each paid answer.
A calibration test on finite sign worlds carries the family of
possibilities forward at every step.

## What is supplied

Use the same exact 96 signed rules, 16 reliability levels, 16-step
warmup on A, learned reference, fixed-point probabilities and blend
as in the parent. On each remaining sensor issue forecasts for all
16 withheld signs from 48 public sites and past purchases before
uncovering the uniform site j and its decoded bit. Let p be the
probabilities of agreeing with the reference, m their mean, V their
variance and x the purchased agreement. Start G = D = 0.

```text
w = clip(1/2 + G / (2*(D + 1/16)), 0, 1)
forecast = m + w*(p - m)
g = (m-x)^2 - (p_j-x)^2
r = table[bin(g)]
G <- r*G + g
D <- r*D + V
```

Weight w scales the site's deviation from m. Retention r rescales
old evidence only. No rule can change the forecast that earned g.
Use exact accumulators, parent rounding (p to billionths, w to
1/65536, half up) and unrounded loss sums.

Bin g by the cutoffs -1/4, 0 and 1/8, putting equality on the right.
Search all 625 assignments of retention 0, 1/4, 1/2, 3/4 or 1 to the
four bins. Include constant rules. Also fit the best constant independently
on the finer grid k/16, k = 0..16. Minimize summed squared error at
the **paid sites only**, evaluated before each purchase and pooled
over four equally represented training histories. Select the
lexicographically smallest minimizer in order of increasing g. The
purchases and partial tracker are independent of these assignments,
so every candidate can use the same observations. Seal the two choices
and training results before generating the test tape.

## New tapes and timing

Training IDs 1000..1031 and evaluation IDs 1100..1131. Use the parent
public panel, A/B plan and sign-preserving permutation with fresh IDs
(including its independent site seed and permutation seed). Use tape
seeds 2500000000 + 10000*i for training and 2600000000 + 10000*i for
evaluation with parent offsets. One set of 96 templates per split,
256 conditional restarts per site. Require restoration and correct
decoding throughout. One answer per step beyond public readings per
history across every comparator. Count the training budget separately.

Both splits have mirrored coherent/shuffled/coherent and reversed
histories plus two controls that stay coherent or stay shuffled.
Introduce B or its shuffle at index 16. Using NumPy default_rng
with 2700000000 + stream ID choose two segment lengths, first then
second, independently and uniformly from sorted lists. For training
each list is 20..28 inclusive. For evaluation the first list is
14..19 plus 29..36, the second 8..19 plus 29..30. The third length
fills the remaining 80-step test. Start the next segment immediately
after each length. Evaluation also has a fresh fair independent choice
at every step from the next 80 binary draws (one for coherent).
No test history shares learned state with another. Strip the hidden
answers, identity, switch information and rewards from the observer's
input. Each observer sees only its own public views and purchases.

## Predeclared comparisons

Compare the frozen learned policy with the previous r = 3/4, the
training-selected constant and every other constant on the fine grid.
Include the learned table delayed by one answer (first r = 3/4, then
use the previous bin to update with the current g and V), plus fixed
map weights zero, half and one. Compare on identical samples. Report
the best fixed retention in hindsight as descriptive only.

Measure full-face pre-purchase Brier error (lower is better). Pool
the two mirrored histories in each stream. Treat streams as the unit
for counting strict wins, with ties separate. Report the first four
forecasts after each hidden change (including the unannounced first),
forecasts two through four, both directions separately, all 80 steps,
and the final 68 steps on each stable control. Report stable costs
even on a failed test. Report frequency of rapid forgetting (r <= 1/4)
and complete resets (r = 0) when no change occurs, and the coin control.

1. **Recovery** against the parent requires lower pooled error in the
   first four, strict first-four wins in at least 20 of 32 streams and
   no increase in pooled all-step error.
2. **Stability** requires the mature error in each stable control to
   increase by at most 0.002 absolute against the parent. This is a
   chosen tolerance, not a statistical equivalence test.
3. **Value of timing** requires a nonconstant table, recovery by the
   same criteria against the training-selected constant, and lower
   pooled first-four error than the delayed table. Require stability
   and parent recovery as well to call the overall test a success.

For a direct timing check pair the first change with the stable
continuation of exactly the same prefix. Verify identical first
forecasts. Report how much retention drops over the first four paid
updates relative to that continuation, by direction. A lower rate on
only one side supports asymmetric adaptation. Measure delay to three
successive map weights on the new side of half, counting the third
forecast and censoring at the next boundary. Keep the delay diagnostic
separate from probability error.

Replay the training selection, inputs, decisions and scores independently.
Check finite update identities in Lean and connect evidence via FormalGen.
Report context, training, implementation and generalization limits.

## Next step

carrier: catalytic_tape
geometry: memory of the predictive gain from exception locations
tape-native loop: borrow, compare, restore, forecast, buy one site and adjust retained evidence
repro: python3 -B forget.py --check
hardware dependency: none
