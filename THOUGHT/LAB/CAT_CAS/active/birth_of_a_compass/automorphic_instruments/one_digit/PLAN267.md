# Study 267. Can the Compass compute the smaller circle?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh shape267.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 isolate every recoverable finite wave zero from log magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves locations for finite waves under bounded observation error

[Earlier matching proof](STUDY266.md) / [Sensor model](BASIS264.md)

## Goal

Build a decoder of a complex point from measurements alone.
No actual posterior centers or held-out waves may enter its
construction. Keep the exact Study 266 control with the 92
selected times, the same free constant gain, signed 63-bit
readings and $E=9.5\,10^{-6}/2^{27}$ including rounding.
Same 76 numerical Picard levels, .03 per weight, no new
band. This is a calibration on the analytic finite family.

The previous proof guarantees a 62.022429 millionths
diameter. It implies a point of radius 35.808667 exists.
An abstract existence theorem does not transmit its center.
The accepted point guarantee was 62.022431. A pair already
forces 30.9890475. Below 31.013999, the shared-tape
obstruction forces all 92 times even adaptively, **if** such
accuracy is attainable. Take these thresholds as fixed.

## Uniform price of translated projections

Start with the seven *linear* halfwidths $w_i$ recovered
from the actual equation packet. For normalized data $y$ in
[BASIS264](BASIS264.md), the unknown linear midpoint $L v$
has projection within $w_i$ of the corresponding zero-sum
price applied to $y$. Use the Laurent series convention
$P_v=z^2 U_v/F_0$, $L v=-[z]P_v/2$.
All coefficients and intermediate distance bounds use balls.
Round normals to integers at scale $10^{15}$ and centers to
trillionths. Widen each halfwidth by two trillionths. A
center-rounding allowance of one and a verified
$|Lv|\le .01$ suffice. Reject ill-formed inputs. Detect any
empty outer intersection. For consistent packets the
enlarged strips have interior.

Intersections of the strips are exact rational polygons.
Find the minimum enclosing circle of their vertices and use
its center. A bound on the diameter alone wastes shape.
For all possible translations let $P$ be the symmetric
difference polygon given by the **doubled** halfwidths.
Bound every triangle with differences in $P$. Place one
vertex at zero. The radius is convex in the others by
averaging feasible centers. At a vertex of this four-dimensional
polytope at least four independent facets are tight. One
of the three difference vectors has two independent active
normals and is a vertex $a$ of $P$. Relabel to make it
the first edge. The third point ranges over the plane
polygon $P\cap(a+P)$. Check every vertex $b$ there. Use
the exact three-point disk of $0,a,b$ including degenerate
cases. Retain a maximizing triangle and realize it by
translating the strips. This gives a sharp worst case for
arbitrary translations. Actual log readings may correlate
these translations.

As a separate existence check replace the linear widths by
the seven mixed bounds from Study 266 plus the higher-order
charge on each difference. Compare with ordinary Jung on
the same diameter. The mixed strips constrain differences,
not their absolute centers.

## Quadratic correction without a measured wave

First charge the full absolute prior for all orders above
one. Then estimate $P_0$ from the two transmitted amplitude
rows divided by $a_2$ and $P_1$ from the linear disk center.
For $P_2$ and $P_3$ use the public affine interpolation in
frequency from [jet263.py](jet263.py). Propagate errors
using the radii for $P_0$ and $P_1$ and the interpolation
remainders. Clip estimates to each known prior disk, or
pay explicitly for overflow. Add the estimate of
$(P_0P_3+P_1P_2)/2$ and cover all higher orders absolutely.
Retain separate bounds including numerical and output
rounding. No fit or labeled training set. Reuse the exact
Study 266 instrument message and charge all fields.

Predict a worst translated linear radius below 34, a mixed
existence radius strictly below 35.808667, and a constructive
corrected point bound below 35.808667 with unchanged sensors.
Expect the proof to miss 31.013999. Seek an opposition by
three compatible waves since two alone cannot exclude that
radius on this schedule. Freeze the proof and its controls
before any new simulated delivery. Register the challenges
and corresponding blind tests separately. A worst triangle
for unconstrained translations alone proves nothing about
realizability.
carrier: catalytic_tape
geometry: relative orientation across Gaussian split primes
tape-native loop: borrow the centered log packet, shift gain, project, undo and verify restoration
repro: bash ../compass_cpu.sh shape267.py --check
hardware dependency: none
