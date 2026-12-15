# Study 267. Computing the midpoint from seven projections

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify267.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 isolate every recoverable finite wave zero from log magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves locations for finite waves under bounded observation error

[Study 266](STUDY266.md) / [Sensor model](BASIS264.md) /
[Geometry plan](PLAN267.md) / [Test plan](TEST267.md)

The Compass now sends a complex midpoint with **31.967171 millionths**
of guaranteed error using the same 92 readings. The old decoder
guaranteed 62.022431. Both apply to the two zeros counted with
multiplicity within .2 of the baseline double zero at $s_0=.75+10i$.
Individual roots and wave identity remain open.

![The worst linear triangle and the tested decoder](DISK267.png)

## What changed

The previous diameter bound of 62.022429 guaranteed by Jung's theorem
that a center within 35.808667 exists. The reader still needed a way
to locate it. Seven directions in the complex plane give enough
information to build a disk directly.

The [reader](pick267.py) removes the known log baseline and the common
gain. Each zero-sum weighted sum of readings places the linear midpoint
inside one strip. Round the normals at scale $10^{15}$ and add two
trillionths to each halfwidth for rounding. Intersect those strips
using exact fractions and find the smallest circle containing the
vertices. At most three contacts determine this circle. Two suffice
for a diameter, including the collinear and obtuse cases.

For a guarantee covering **every** translation, form the polygon $P$
with doubled halfwidths and strips centered at zero. Move a triangle's
first vertex to zero. Its remaining corners $a,b$ obey
$a,b,a-b\in P$. Interpolating the enclosing centers shows the radius
is convex, so a maximum occurs at a vertex of this four-dimensional
constraint set. Four independent tight constraints distributed over
three edges force two independent normals on one edge. After relabeling,
$a$ is a vertex of $P$. Only the vertices of $P\cap(a+P)$ remain to
check for $b$.

The [enumeration](geom267.py) used 14 corners and 144 candidate
triangles, including 68 acute ones. Projected midranges realize the
maximizing triangle for freely translated strips. Its linear radius
rounds up to **31.620845**. A single physical input column may constrain
the translations further. Using the nonlinear difference bounds from
Study 266 gives **31.670574** for existence. Those bounds describe
differences and provide no absolute center to transmit.

## Paying for the nonlinear terms

Write $P_v=z^2 U_v/F_0$ and denote its coefficients by $P_k$. The
linear center estimates $-P_1/2$. Two amplitude rows estimate $P_0$
after division by $a_2$. The affine frequency approximation from
[Study 263](jet263.py) supplies estimates of $P_2,P_3$ with bounded
remainders. Add the estimated $(P_0P_3+P_1P_2)/2$ to the center.

For each product, prior bounds $B_i$ and estimation errors $r_i$
give error at most $(B_i+r_i)(B_j+r_j)-B_iB_j$. Keeping the cross
term cuts the quadratic allowance from 1.759645 to .341207.
Higher orders and the analytic tail take the total allowance to
.346324. Two final ticks give 31.967171. Paying for every nonlinear
term in full would give 33.385609. See the [budget](shape267.json).

## Can three waves force a larger error?

One linear program sought three waves sharing a column, accounting for
both half-differences and their difference. After rounding, the actual
nonlinear logs admitted one common message. Just two contacts determined
the disk of their three midpoints. Its radius lay in
[30.953920, 30.953925]. The earlier two-wave lower bound of
**30.9890475** remains stronger. Whether 31.013999 is attainable
remains open. Below that threshold the earlier obstruction requires
all 92 visits on this list. The new guarantee misses it.

Two fresh randomized controls, one shifted copy, this three-wave
column and six known replays yielded ten [sealed replies](pick267.json).
The [independent grader](judge267.json) checked all 14 compatible cases
by residues and direct root disks. All passed, no refusals. Both gain
shift tests returned identical points. The largest observed error
bound was 30.994168.

The total was 920 visits and 24,840 depth units. Sensors used 57,960
raw bits and responses used 810. With padding, setup cost 2,744 bits
and each column cost 5,888, totaling 61,624 bits. The public uniform
bound travels with the decoder. Individual circles are diagnostics.

## Scope and replay

The finite order-64 model varies 139 real prime coefficients within
the normalized box. The 92 sites come from 10,240 times at
$s_j=7+.87ij$. Signed 63-bit log readings use scale $10^{18}$ and
error cap $9.5\,10^{-6}2^{-27}$ including rounding. The archive stays
at 76 numerical Picard levels and .03 per weight. No new bands.
These are finite analytic controls. The test gives no physical
black-hole measurement or universal optimality result.

[Lean](CompassCenter267.lean) checks six algebra and contact lemmas.
FormalGen checks two linked receipts and eleven transfers including
the uniform bound. Exact polygon enumeration and analytic enclosures
run separately. [Delegate review](delegate267.json) records the checks.
Use the Lab Python environment with python-flint, NumPy, SciPy,
Matplotlib, Lean and managed disk Scratch.

~~~sh
bash ../compass_cpu.sh verify267.py --check
bash ../compass_cpu.sh ../../../../../FORMALGEN/cli.py audit ../precision_limits267 --strict --verify-lean
bash ../compass_cpu.sh plot267.py --check
~~~

At resumption, the open issue is which extreme triangles survive the
requirement that all seven projections come from one column.

carrier: catalytic_tape
geometry: relative orientation across Gaussian split primes
tape-native loop: borrow the centered log packet, shift gain, project, undo and verify restoration
repro: bash ../compass_cpu.sh verify267.py --check
hardware dependency: none
