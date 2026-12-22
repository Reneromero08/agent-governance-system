# Counting missing directions cannot measure the surviving signal

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: infer the obstruction to reflection from odd theta observations and transfer to complex gas
OFF-FRAME: signed unit residues, reciprocal heights, discrete exponent family, later odd character probes

Research-Gate: diagnostic post-score mathematical corollary and counterexample. No additional data acquisition.

## What the projection forgets

Let S be a unitary involution. In an orthonormal basis separating visible and hidden coordinates write its visible row as [A H]. Then

    H H* = I − A A*.

Thus the number of extra linear readings required in the [span model](LAW.md) counts the singular values of A below one, with multiplicity. Each squared singular value also measures the fraction of squared norm returned to the visible space along the associated input. The dimension counts partial and complete losses equally.

There is a sharp obstruction to interpreting the dimension as an energy measurement. For any real |a|<1 take the two-dimensional involution with rows (a,b) and (b,−a), b=√(1−a²). Retain the first coordinate. The exact relation between possible first readings x and possible returns y is the whole plane for every a, since the hidden input (y−ax)/b realizes any pair. Their ranks and the relations coincide, while the visible energy a² can take any value in [0,1). Metric information about the full state would change this conclusion.

## Arithmetic resolves a finer question

For an odd character induced from the primitive character ψ of conductor f, write q=fm. On the visible subspace the sine matrix sends the character to its conjugate times −i τq/√q. Distinct characters and their conjugates form orthogonal bases. The squared gain is therefore |τq|²/q.

Here is the evaluation without a table of Gauss sums. Impose coprimality to m by inclusion and exclusion. For each divisor e of m the term is

    μ(e) ψ(e) Σ_{b mod q/e} ψ(b) exp(2πi b/(q/e)).

Group the sum by b modulo f. The sum over lifts cancels unless q/e=f. Thus τq=μ(m) ψ(m) τf. The primitive squared modulus is f by unitarity in [the main argument](LAW.md). The result is f/q when m is squarefree and coprime to f, zero otherwise.

The [explicit check](angles.py) sums visible and invisible squared amplitudes directly for all 127 odd characters after opening the labels. [Observed counts](angles.json) include these two cases.

| q | Fully retained | Partially retained | Lost completely | Extra linear readings |
|---|---:|---|---:|---:|
| 25 | 8 | none | 2 | 2 |
| 33 | 4 | five at 1/3, one at 1/11 | 0 | 6 |

The equal-width examples differ in two independent ways. At 25 the obstruction is smaller and the two lost directions have no visible component. At 33 more directions need help, even though every one leaves a trace. This calculation used the arithmetic after opening. The observer inferred the dimensions from anonymous waves. It did not infer these energy fractions from the paired span.

Carrier: software_orbit
Geometry: row dependencies between two observed patches of an odd theta vector
Tape-native loop: sample, infer missing directions, commit requests, check reflected gas and roots
Repro: bash replay.sh
Hardware dependency: none
