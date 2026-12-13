# Why these trees require three quadratic questions

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, synthesize probes that distinguish response costs invisible to every affine request
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software planners with a hidden change of origin and an aggregate purchase counter

This argument was developed after scoring. It applies to the
two verified tree geometries at ranks r = 4 and 5 and any tree
with the same cost decomposition. Calibration by a zero and a
linear request is uninformative about a translation. All bounds
count additional aggregate prices.

## What the integer reveals

Write the internal world as (x,y), two r-bit words, and the
unknown translation as (a,b). The [structural audit](width_audit.py)
checks every internal node. A family containing both wirings
of some world always pays. All other internal nodes consist
of two worlds under one wiring. The charge for separating such
a pair across its two occurrences is four. Once a node agrees,
all of its descendants agree. Adding the costs of the nodes
that disagree therefore gives the actual stopping bill.

For each i from 0 through r-1, layer i consists of pairs with

* all x and y bits below i equal to zero,
* y bit i equal to one, with the two endpoints differing in x bit i,
* higher x and y bits freely varying.

There are 4^(r-1-i) pairs in that layer. Their full charge is
4^(r-i). The whole matching has (4^r - 1)/3 edges. Translation
only moves these pairs. All prices are unchanged by flipping the
highest x bit of the origin, since that bit is free above the
lower layers and swaps the endpoints of the top pair. The
three-question construction below distinguishes every other bit.
Thus the cost quotient has 4^r / 2 classes.

For completeness, the cost of a singleton toggle less the
reference cost is its weighted degree. The sum of two degrees
minus the excess cost of toggling both is twice their common
edge weight. Hence distinct matchings imply different price
functions. The [meter](price_oracle.py) uses the entire matching
for the equivalence check independently of the question search.

## An upper bound

A question is a Boolean function f. The desired route is the
wiring XOR f on the translated world. Use three fixed questions.
All sums in the next list are XORs. Products are ANDs.

1. Sum x_i y_i over all i. In layer i the derivative along x_i
   is 1 XOR b_i. The weighted integer encodes all y translation
   bits in distinct base-four positions.
2. Sum x_i x_(i+1) for even i with i+1 below r.
3. Use the same products starting at odd i.

For the last two questions the derivative in the lower layer
of each adjacent pair is the higher x bit, uniformly distributed.
Subtract the resulting known half charge. In the upper layer
the derivative is the lower x bit, now fixed to a_i. The binary
digits in distinct powers of four reveal all lower x translation
bits. Each question uses at most r products. The procedure used
by the fitted reader was discovered separately and is checked
on every origin.

## A lower bound even with adaptation

Consider an arbitrary scalar Boolean quadratic, allowing even
more terms than the actual search budget. The derivative in
x_i is affine in the remaining bits. If any x or y coordinate
above i occurs in the derivative, it is balanced in that layer
for every translation. Call the row blocked. Otherwise the row
reveals at most one affine bit of the translation. Giving the
observer each such bit separately can only improve its access.

A quadratic containing a product of distinct x bits blocks at
least one row. Moreover an unblocked row involving a lower x_j
requires the cross term x_i x_j, which blocks row j. If there
are B blocked rows, the rank contributed on the x coordinates
is at most both B and r-B. Repeated terms are canceled before
this argument. Squared bits reduce to linear terms.

* If both questions involve x cross terms, together they have
  at most 2r-2 unblocked rows.
* If at most one does, their combined rank is at most r on y
  plus floor(r/2) on x. For r at least three this is below 2r-1.

Fix any actual two-question path, including the second request
chosen in response to the first price. The stacked affine system
on that path has rank strictly below 2r-1. Its null space therefore
contains a direction other than the invisible top x bit and zero.
Moving along that direction preserves the first price, the choice
of the second request and the second price, while changing the cost
class. Two questions cannot guarantee identification.

Even without the quadratic restriction a single binary request
gives only the number of separated pairs in addition to the known
base. There are fewer possible bills than classes here. A
two-question protocol would therefore attain the unconditional
minimum in this binary, unweighted interface.

## Scope of verification

[Width.lean](Width.lean) checks the numerical rank inequalities,
one-bill count and the implication of an adaptive collision.
The layer decomposition, derivative reasoning and null-space
argument above are mathematical arguments outside that Lean
certificate. The script independently checks the exact layer
sets and the derivative prices of every executed program at
every node where it was used. The two shared calibration bills,
access to full-precision integer prices, scalar output and
uniform population are assumptions. Different price channels
can have different bounds.

carrier: catalytic_tape
geometry: translations of an inherited search with equal affine prices and different nonlinear prices
tape-native loop: acquire replies on software decks and reverse borrowed registers with digest checks
repro: python -B run.py check
hardware dependency: none
