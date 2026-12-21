# Cofactor | What did the Compass earn, and what did we give it?

FRAME: readout
OFF-FRAME: integer observations with diminishing returns
CARRIER: catalytic_tape
REPRO: python3 -B audit_cofactor.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, discovering equivalences before measuring extensions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software service, no hardware claim

Research-Gate: diagnostic registered stop on the first device and post-run theory

[Goal](GROWTH_TEST.md) · [Protocol](COFACTOR_TEST.md) at 33802b55f ·
[Compiler](cofactor.py) and [driver](audit_cofactor.py) at face77959 ·
[Receipts](cofactor_stream.jsonl) · [Pairs](cofactor_pairs.json) ·
[Packet](cofactor.holo) · [Stop](../../../../_research/gates/compass-counterfactual/019.stop.json)

**The model worked. Learning how to search for interactions lost to
midpoint search by 6,519 tariff units.** The first board ended the run.
No later boards opened. No evidence of transfer across devices.

## One discovery and its competing explanation

Handle 5 alone read four. With handle 13 it still read four. Under the
supplied diminishing returns law, adding 13 after 5 is now free in every
future context. Even before handle 33 was tried, the Compass could
substitute {5} for {5,13} in an experiment that included 33. The value
was unresolved. Give 33 a private contribution of one or two, and two
legal worlds predict five or six while preserving the entire past.

Both {5,33} and {5,13,33} actually score five. **Neither was bought
anywhere in the live log.** Now lower just {5,33} to four. Its strict
subsets score at most four, and all supersets still score at least five.
This is a normalized monotone device with the very same 3,183 receipts.
It invalidates the substitution. The conditional equality is learned
from experiments. Diminishing returns came from us.

## What crossed a boundary?

The Compass chose the probes, discovered factors and representatives,
and updated its estimates of interaction rates by factor size. We gave
it the closure rule, search grammar, tariff, update algorithm and
anonymous arrival stream. After every arrival it had to predict all
subset scores offline. The 192 handles came from sixteen shuffled hidden
blocks. A [separate checker](cofactor_check.py) verified 131,040 local
mask values per arm, including all intermediate local prefixes. It
checked that no predicted factor crossed a truth block, and rebuilt
unchanged blocks by retention. Both functions add across those blocks,
so equality extends to all 2^192 final masks by composition.

The final model has 617 rows in 17 factors. Their product gives
1,715,656,827,452,837,068,800,000 distinct continuation classes. The
compiler never needed that global table. Its biggest local product
had 68 rows. A single densely coupled system can still require an
exponential table, for example a cap near half the number of handles
where every subset below the cap is already closed.

There were 130 parent substitutions that shortened a paid first probe
and whose parent factor coupled to the arriving handle. Restoring each
full parent separately leaves the reading unchanged and adds 579 enabled
handles in total. The longest chain spans ten links at arrivals
27, 34, 72, 77, 82, 84, 112, 114, 145, 173, 192. From 77 onward the same
pair {24,77} keeps representing the growing group. A post-run check
requiring the new handle to enter the next representative leaves five
links and a maximum consecutive depth of **one**, at 27 to 34.
Neither measure proves necessity to a different search strategy. We
have no evidence of ten independent inventions.

## What cost more?

| Search | Calls | Enabled visits | Tariff | CPU seconds on record |
|---|---:|---:|---:|---:|
| Learned | 3,183 | 30,405 | 234,117 | 0.139 |
| Midpoint, larger groups first | 3,147 | 26,190 | 227,598 | 0.048 |
| Individual deletions | 5,478 | 142,149 | 492,741 | 0.124 |
| Learned, direct local reads | 3,587 | 31,593 | 261,161 | 0.123 |
| Invert and decode wire | 3,183 | 30,405 | 234,117 | 0.132 |

The live tree evaluated 276,263 split candidates and filled 404 interior
marginals by bounds. Midpoint also used those bounds. It saved 36 calls
and 4,215 enabled visits. Its ordering differs too, so the comparison
tests the combined search rule. The wire twin reproduced the full log.
Readings are ten bits each, 31,830 live payload bits. The borrowed
two-byte register was restored on every call. Setup took 0.00014 CPU
seconds, archiving 0.005, validation of five arms 3.176 and sealing
0.014. Peak process RSS on record was 420,704 KiB and 52,108 on replay.
These include imports and checking. Archive size was 1,674 bytes for
search statistics. The 1,766,627-byte stream includes every model
update and all five arms. Tariffs exclude computation and storage.

## Why the deductions work

Let f be normalized, monotone and submodular. Write + for set union.
If A is inside B and f(A)=f(B), then for every T the increase from
A+T to B+T lies between zero and f(B)−f(A). This proves persistent
substitution. All additions free at A are jointly free. Their union
with A is its closure. Two sets have identical continuation values
exactly when their closures agree. Unequal values separate immediately.
Otherwise a handle in just one closure distinguishes by one addition.

The deficit f(A)+f(B)−f(A+B) is nonnegative and increases weakly
with either argument by diminishing returns. A zero deficit therefore
certifies additivity on every subpair. For old independent factors A
and B, the new handle t has the same marginal on B and A+B precisely
when the deficit between A and B+t is zero. Hence A can be omitted.
Several individually omissible factors stay omissible together by
peeling them off one at a time on subpairs. Conversely omitting a
group containing a coupled factor changes the marginal. This justifies
search by groups even if every pair of individual handles looks
independent. A cap of two on three handles defeats a pairwise check.

On the affected product, comparable old states X inside Y constrain the
new marginal h by h(Y) ≤ h(X) ≤ h(Y)+f(Y)−f(X). The first inequality
is diminishing returns and the second is monotonicity of the new total.
Resolve remaining entries by reading their generators. Old closures
gain t precisely at zero marginal. For states already containing t,
join all old superstates preserving the new total. This includes every
free old addition. Thus the update is exact by induction from the empty
model for **any** compatible submodular device, without assuming the
hidden blocks. Reading all inputs through a representative is justified
even before the next marginal is known.

## The price of checking the supplied law

Once the receipts single out a unique model conditional on a law,
certifying the law among all fitting alternatives is equivalent to
certifying the entire model, provided that model satisfies the law.
This applies to any law. The previous induction supplies conditional
uniqueness here. The generating coverage, graph rank and capped counts
are submodular because each marginal can only decrease as more sets,
edges or handles are present.

For normalized monotone integer devices, an exact certificate needs
every nonempty minimal or maximal member of each equal-value plateau
unless the public lower or upper bound already pins that side. Omit a
minimal member above zero and it can drop by one alone. A maximal member
below the ceiling can rise by one alone. Every other point lies between
equal endpoints, proving sufficiency. Here every singleton is positive
and the maximum is 64, well below 1023. Empty is public.

Endpoints of additive products are products of endpoints. Count the
lower and upper families, subtract their intersection and remove the
empty mask and 2,366 already purchased endpoints. The exact remaining
price is **1,590,420,019,745,646,585,738,765,651,816,872,001 additional
readings** or 167,614,099,132,305,486,196,226,229,717,743,198,720 tariff
units for the final device. This is a worst-case certainty requirement
with monotonicity and point queries only. It says nothing about the
cost of finding a particular violation, approximate prediction, or
checking a mechanism through an independent channel.

[Lean](Cofactor.lean) checks the plateau and group identities under
their inequalities, bracketing, single-point perturbation, and the
conditional uniqueness argument. The algorithm induction above and
product arithmetic are outside Lean. [Price checker](cofactor_price.py)
also tests the endpoint rule on all 719 normalized monotone tables on
three handles with ceiling three.

## Replay from this directory

    python3 -B -W error audit_cofactor.py check
    python3 -B -W error cofactor_check.py
    python3 -B -W error cofactor_price.py
    python3 -B -W error cofactor_proof.py
