# Can a single prime multiplicity resolve equal supports?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B radical.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 recover a hidden arithmetic identity from truncated counts
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite catalogue, restricted instrument family, supplied prime axes

## Discovery and transfer

For positive integers $a \le b$ with $\gcd(a,b)=1$ and $a+b=c$,
require every factor of $abc$ to lie in the chosen set of primes.
Include $1+1=2$. Use the normalized solutions in the
[public S-unit table](https://bmatschke.github.io/solving-classical-diophantine-equations/).
The table gives 63 triples for 2, 3, 5, 7 and 190 after adding 11.

The first case was explored before writing this note. We observed
52 ordered radical signatures, eleven of them doublets. Appending
$v_2(abc)$ distinguishes all 63. Clipping each prime exponent at two
in each term also works. Both observations were selected on those data.

Before computing the five-prime panel, test these two rules unchanged
there and report every remaining collision. Predict a collision in at
least one of them. Check that any counterexample uses the new axis.
For both catalogues measure three different losses of information.

- Collapse everything to $\operatorname{rad}(abc)$.
- Retain the ordered support of each term separately.
- Add the exponent of one fixed prime in $abc$, or raise every per-term
  cap to two. Count distinct readings, singleton identifications and
  pairs a deterministic observer cannot separate.

Also find the least uniform exponent cap and every smallest subset
of fixed prime exponents that separates the panel given ordered supports.
These searches are descriptive. Count an exact exponent as one
integer readout, with no claim that it is a binary measurement.

Generate the triples independently by bounded enumeration and compare
the sorted triples to the external table. Do not use the announced abc
or Vojta bounds to set a stopping condition. The finite score is about
these lists. The external enumeration is the source for completeness
outside the search interval.

carrier: catalytic_tape
geometry: prime support and multiplicity on coprime sums
tape-native loop: borrow, restore, group indistinguishable readings, check witnesses
repro: python3 -B radical.py --check
hardware dependency: none
