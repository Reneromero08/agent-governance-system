# Does a poorly estimated weight at 43 restore honest coverage at 41?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh local222.py local --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose wave readings before seeing the comparison values
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros

### Diagnostic proposed after opening 222–224

At the supplied centers, the original fixed two-column rule
returned 36 accurate estimates at 41 and a narrow interval
every time. Only 14 of those closed intervals contained both
catalogue values at 41. Only seven actual pairs at 37 and 41
met the strict residual test. The unrestricted cutoff study
found four cases where including the references conflicted
with rejecting a displaced trial. The [gauge](t222_gauge.json)
already includes 37, 41 and 43. It found 36 accurate fits at
41 and only three at 43 with those three columns. The ranking
on the two rivals at .0001 is already known.

I have not measured the full three-dimensional feasible
projections or the actual three-weight residuals. Test the
omitted coefficient explanation before extending to another band.

* Use all 36 centers and exactly the stored [gauge](gauge220.py)
  rows. Fix the original strict cutoff of .000005 and
  $[-2,2]$ per coordinate. Add the 43 column, with no further
  freedom. Check both catalogue triples, and separately ask
  whether the actual 37 and 41 can pass with **some** value at
  43. Keep excluded references as failures.
* Compute the full allowable ranges at 41 and 43. Use exact
  signed inequalities and independently check the extrema
  by eliminating coordinates. A strict fitted point justifies
  taking closure for the extrema. Where width exceeds .06
  give two strict fits whose values differ by more than .06.
  Count accurate midpoints at both primes and verified
  inclusion of each reference. Keep the two-column model as
  the control, with no use of reference values to shrink
  a range.
* On the four cases where no two-column cutoff could include
  both pairs and reject both rivals, compare the new optimum
  on each of the same rivals and the catalogue triples at
  the center. Count simultaneous inclusion, rejection and
  width at 41 at the original cutoff.

I expect both catalogue triples to pass on more than half
of the 36 centers. I expect the 41 width to stay at or
below .06 on at least half, with at least one of the four
formerly impossible cases meeting all three demands. I
expect a width greater than .06 at 43 on more than half.
This is an exploratory diagnosis of the known model, not
new blind credit.

carrier: catalytic_tape
geometry: use one more shared nuisance weight and recheck joint inclusion and worst-case width
tape-native loop: borrow, restore, infer the coefficients and compare withheld wave readings
repro: bash ../compass_cpu.sh local222.py local --check
hardware dependency: none
