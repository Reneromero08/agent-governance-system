# Compass × Primon

[Persistent goal](GOAL.md) · [Blind protocol](PLAN.md) · [Results and costs](REPORT.md) · [Roadmap](../ROADMAP.md#L150)

The designer answers a practical question. Given a finite set of explanations,
the decisions they require and the readings each instrument predicts, which
instrument should we use next? It works without access to the actual source.
The caller supplies the model and assigns integer costs to the instruments.

## Try it

From this directory, run the following example with Python 3. The two
preparations are the completely mixed qubit and the positive Y eigenstate.
The three columns give their ideal X, Z and Y polarizations in quarter units.
Only the last column distinguishes the proposed explanations.

```python
from designer import design, trace, revise

panel = dict(rows=[[0, 0, 0], [0, 0, 4]], actions=[0, 1],
             prices=[1, 1, 1], budget=1)
tree = design(panel)["tree"]
assert tree["forecast"] == {"0": 1, "4": 1}
assert trace(tree, {}) == ([], ("request", 2))
assert trace(tree, {2: 4}) == ([(2, 4)], ("answer", 1))
assert revise(tree, [(2, 4)], 0, 0) == ([(2, 0)], ("answer", 0))
assert trace(tree, {2: 1}) == ([], ("conflict", 2))

panel.update(rows=[[0, 0], [0, 0]], prices=[1, 1])
assert trace(design(panel)["tree"], {}) == ([], ("answer", "?"))
```

A forecast counts the remaining rows predicting each possible reading.
Divide by the node's `n` for probabilities under a uniform prior. The
planner minimizes the **sum of acquisition costs over rows** subject to
a hard budget on every path. Divide by the number of rows for the mean.
An impossible budget raises `BudgetError`. Identical complete signatures
with opposite actions require `?` even with unlimited repetitions of
these deterministic instruments. A conflict calls for checking the
model or the record. A new request still requires a real measurement.

For a diagnostic before acquisition, call
`ledger.priority_certificate(panel["rows"], tree)` with the same panel
that produced the tree. A `witness` is a fixed priority list that makes
every one of those choices when constant probes are skipped. A `cycle`
means that this specific tree requires conflicting priorities. Another
tree might achieve the same cost. The [report](REPORT.md) proves the test.

Keep the original paid log, including readings beyond a revised stop.
Use `revise` on a consistent prefix. It validates the edited address,
keeps the earlier branch and consumes still relevant paid readings by
instrument. It never supplies missing data. This assumes stable readings
for the same source and setting.

## Verify the recorded trial

From the Lab root, with the source versions in [trial.json](trial.json),
Python 3.14 and the Lab's NumPy environment, run

```sh
python3 -B -W error QCAT_HOLO/compass_primon/trial.py --check
python3 -B -W error QCAT_HOLO/compass_primon/ledger.py
```

The first command checks the Git commitments, rebuilds the trees, regenerates
the readings and runs the independent checks. The second uses only the
stored experiment records to reconstruct the cost and decision ledger.
Host timings are observations from a single run. Both commands are read-only.
The original seal and opening are single-use.

The exact search can grow exponentially with the number of settings.
Use this as a small finite design and audit tool. Its result depends on
the supplied alternatives, cost model and sensors. A real instrument needs
its own calibration, quantization guarantee and response to model failure.
