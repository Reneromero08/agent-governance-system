# Why fixing the hidden marginal can miss the best receiver

Research-Gate: diagnostic counterexample about the meaning of a score.

[Wave 5 product choice](../../wave5/qcat_v5_hyperbolic_holo_stack_suite.py#L202-L206)
· [Wave 8 maximum claim](../../wave8_meaning_waves/qcat_v8_meaning_waves_suite.py#L132-L162)
· [Independent circuit](witness.py) · [Trial results](CASES.md)

The squared fidelity between the reference and hidden state and the
product of its marginals is a useful benchmark. Labeling it the maximum
over all receivers requires another argument. Here is an exact reason.

Encode a diary basis vector d as

    √p |d⟩_Bob |flag⟩_lost + √(1−p) |flag⟩_Bob |d⟩_lost.

Use an orthogonal flag. Each side needs three levels and may be padded
to two qubits. Only one side carries the diary in each branch. No copy
is made. The two branches are distinguishable to Bob after tracing the
other side.

* With probability p Bob can output the diary exactly.
* Otherwise Bob gets a fixed flag. The reference is maximally mixed,
  independent of anything he outputs. Its Bell overlap with any such
  output is 1/4.

This proves and attains the maximum p + (1−p)/4. On the hidden side
the two corresponding blocks are a product with the flag and a Bell
state. Replacing the joint state by its product of marginals preserves
the same weights. The blockwise **root** overlaps are 1 and 1/2.
The squared fidelity of the fixed product is therefore
[p + (1−p)/2]². The gap is p(1−p)/4. It is positive at every interior p.

| Half erasure | Squared Bell overlap or product fidelity |
|---|---:|
| Product with actual hidden marginal | 9/16 = 56.25% |
| Attainable maximum | 5/8 = 62.50% |
| Gap | 1/16 = 6.25 percentage points |

The missing freedom is the comparison state on the hidden output.
Allow a flag weight q there, keeping the other block maximally mixed.
The root overlap becomes √(pq) + √((1−p)(1−q))/2. Cauchy–Schwarz
makes the optimum q = 4p/(1+3p). At p = 1/2 this is 4/5. Squaring
the optimum yields exactly the operational answer. The receiver never
alters or reads the lost register.

## Check against the actual functions

Run `python3 -B -m QCAT_HOLO.q57_recovery.exp32.witness` from the Lab.
The witness checks both peer source hashes and imports only the inspected
numerical function definitions. No full peer suite is run. Wave 5's
fidelity evaluated at its fixed product gives 0.5625000034218974 on this
machine. SciPy warns about a singular square root, expected for the exact
flagged state. Wave 8's six-place field gives 0.5625. An explicit partial
trace, flag test and output on Bob give 0.625. The rational proof is
independent of square-root numerics. This is a separate analytic check,
outside the timing race.

In the registered codes this distinction can also be seen without a flag.
At four emissions, case 1, the fixed product gives 0.9415418247, the
one-step polar decoder achieves 0.9385811621 and the optimized receiver
achieves 0.9427870602. Its numerical upper estimate lies within 8.1e−12.
These three procedures need separate names.

The conclusion concerns the **general interpretation** of a fixed
marginal score. It does not recalculate any historical Wave 5 or Wave 8
data, or establish the size of a correction on those encoders. Keep the
existing scores as product benchmarks. For a maximum claim supply an
achievable channel and a matching upper bound or optimize over the
comparison state with a proof.
