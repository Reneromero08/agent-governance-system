# Spatial projection, return and bounds

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: single-channel Picard direction from spatial translation and modular inversion
OFF-FRAME: occupied full-level Gaussian waves, registered order four, bounded degree and frequency search

Research-Gate: diagnostic derivation for [the spatial test](REPORT.md). No optimization.

## Source and angular convention

Use the full-level unit-invariant Gaussian Fourier convention of [transport](../picard_transport/TRANSPORT.md) and [the critical pair](../picard_pair/PAIR.md). Write π for a Gaussian prime, π₀ for the circle constant. The spectral parameter r lies in the inherited 10⁻¹⁰ half-width window. Every assertion about a real eigenfunction uses those upstream existence results. For an anchor a, W(a)=1, set d²=C(a)²−C(Na), using coprimality of a and its conjugate. This calibrates the parent from a supplied Hecke relation. No claim of independence from the Hecke framework. The code uses C±dW and the separate comparison uses a square relation instead.

Let J be 24/π₀⁴ times the h⁴ coefficient under the local complexified displacement (z,bar z,Y) ↦ (z,bar z+Yh,Y). Divide the Fourier field by four and multiply by exp(π₀r/2). At z=0 the vertical response is

    F(u) = Y⁵ Σ c(m) conjugate(m)⁴ K*(2π₀ |m|Y),    Y=exp u,

where K* includes the exponential normalization and m runs through one representative per unit orbit. At general z the Fourier exponential is exp(2π₀ i Re(mz)). Inversion implies F(−u)=conjugate F(u). For q=Nπ define G by subtracting the mean of the q translates by s/π. The sum keeps precisely multiples of π before subtraction. Integer s modulo q suffice for these split primes. Units combine four nonzero translates per orbit. Mirroring the coefficients and conjugating the answer gives the other ideal by reflection.

Write D=diag(π,1/π), S the inversion and Wπ=S D. For each nonzero s choose t with st=−1 mod π. The translation by s/π after Wπ equals the full-level matrix with rows (s,(−1−st)/π),(π,−t) after translation by t/π. Thus on the un-differentiated fields

    G(Wπ Z) = G(Z) + (1−1/q)(F(D Z)−F(Z)).

Here the same symbols denote the full fields. Under D the normalized angular coefficient picks up conjugate(w)² and height shifts by 2L, with L=log √q and w=exp(−4i arg π). Inversion interchanges the two angular signs. For the real fields this gives

    G(−2L−u) = w² conjugate G(u)
              + (1−1/q) (conjugate F(u+2L) − w² conjugate F(u)).

Integration with exp(itu) yields the identity in the [report](REPORT.md). The actual Hecke operation on F at u is the sum of the dilated term w F(u+L) and the conjugate(w) weighted sum of translated jets at u−L, divided by √q. Its transform is √q (F̂−Ĝ)/(w z) + w z F̂/√q, z=exp(−itL). The independent matrix test evaluates this operation without the depleted return.

## Translated derivatives and charges

The reduced path is (z+YA h/(1+ch), bar z+YB h/(1+ch), Y/(1+ch)). Start A=0, B=1, c=0. Reduce the base point by Gaussian translation and inversion. Direct substitution gives the update in [spatial.py](spatial.py). It preserves AB+c²=0, |A|+|B|=1 and |c|≤1/2. For example under inversion the transformed A,B are the two squares of a unit spinor after the corresponding unitary change, or check by substituting into |A|²+|B|²+2|c|²=1. Only Y>0.70 and the looser tested coefficient bounds 1.0001 and 0.5001 are needed.

With x=2π₀|m|Y and g=iπ₀Y(mA+conjugate(m)B), expand

    (1+ch)⁻¹ K*(x/(1+ch)) exp(gh/(1+ch)).

For gⁱ/i! the multiplier in degree four is c^(4−i) Σⱼ (−1)^(4−i−j) binom(4,4−i−j) (−x)ʲ K*⁽ʲ⁾(x)/j!, j from 0 to 4−i. Opposite units pair into real and imaginary parts. The j=0 mesh point checks the translated projection against direct deletion. The point u=−L checks the return against itself. Neither check alone tests the entire interior.

[Arb kernel](radial.py) uses the modified Bessel equation at integer centers and degree 160. On a radius-two circle the real argument part is at least two. The cosh integral gives a bound below 10⁴⁶ after normalization. At distance ≤0.51 both the geometric Taylor remainder and its first derivative are below 10⁻⁴⁴. For x>155 direct absolute integration bounds the value and first derivative by 10⁴⁶ exp(−x). For spectral motion shift the whole-line integral by i(π₀/2−a). Differentiation costs at most a+|t| with Gaussian decay from cosh t≥1+t²/2. For one x derivative, spend δ=min(1,x sin(a)/2) of the decay and use cosh(t)exp(−δ cosh t)≤1/δ. The minimum of the resulting upper bounds times 10⁻¹⁰ is added before using the differential equation with the full r interval.

For omitted norms m>484 now use m as the squared modulus. The inherited coefficient bound is √2 m. For the odd chart alone use four times this by d>1/4. Put v=2π₀√m Y sin(0.82)>70. After the same contour shift the combined linear term in the exponential is bounded by 1.001 x cosh t. The degree-four majorant Σ binom(4,j)(1.001 x cosh t)ʲ/j! is below 2(x cosh t)⁴/24 for x>96. Use cosh⁴ t≤exp(2t²) and integrate the Gaussian. The resulting bound per orbit for either normalized branch is at most

    64 Y⁵ m³ exp(65·0.82−v) √(π₀/(2(v−4))).

Sum explicitly to radius 25 exclusive, then use at most (j+1)² orbits in [j,j+1) and a geometric bound with ratio (27/26)⁸ exp(−2π₀Y sin(0.82)). For the operator test W/4 and C separately satisfy the same bound. No restriction to a finite Euler product.

For Mellin quadrature use the strip |Im u|≤0.6. On Re u≥−L bound the high series directly, elsewhere use the analytic reflection with conjugation of the argument. The total absolute coefficient mass per return is ≤3. The Bessel integral on either strip edge costs at most 10⁴⁶ exp(−4.8 jY) at shell j, since Y≥1/√17. After factoring Y⁵ the shell coefficient is bounded by 6(j+1)⁸. Its integral against exp(−4.8jY) d log Y costs 24/(4.8j)⁵. Sum through shell 15 and bound all later shells from 16 by a factor three at each height. The integrand modulation costs exp(14.4). Sum the two geometric alias tails from shifting the Fourier contour by 0.6, using step ≤1/64. Both ends past log height 4 (or its return) use Y≥54 and exp(−6jY). The endpoint bound in certify uses a factor 100 covering both ends, return weights and the decreasing shell and mesh sums. A missing shifted F past this height is below 10⁻⁴⁵. Total integration charge is below 10⁻²⁰.

## Evidence budget

Per window the (k,end) pairs are (52,259), (83,259), (91,257), with step L/k. Each pass uses 778 direct vertical heights and 673 translated orbit evaluations including endpoint checks (53+252+368). Both orientations share work. The initial and corrected integrations both run in the replay. The independent reference adds 257 full heights per window. The action check adds three heights per norm with 3+(q−1)/4 jet calls each, 51 per window. Each point uses all orbits through radius 22 with tails. One low-priority process at a time.

The [free reader](reader.py) receives only rounded unit directions D and sine tolerances ε. For a rectangle centered at h with outer radius r, omit it if |h|≤r. Otherwise use ε≥r/|h| plus rounding error. Any possible P must satisfy |Im(conjugate(D)P)|≤ε|P|. For each integer q from 3 through 20 fit P=1+A z+B z². The four real unknowns start inside component boxes from |A|≤2 and |B|≤1. Bound |P| by four and by its interval enclosure. Multiply each slab by 1/(ε+10⁻⁶) and apply the interval left inverse of the full-rank weighted matrix. Intersect five times. This can retain false alternatives but cannot discard an admissible fit under these assumptions. Sign of Im B selects the ray among the two at the surviving norm assuming positive determinant and registered angular orientation. The full determinant error uses |q B conjugate(w)²−1|. The direct baseline instead fixes B and intersects real trace slabs with cap √q+1/√q. The input key was stored separately with a hash. The readers use a Python file audit hook after imports. The observer did not select its own functional family.

Carrier: software_orbit
Geometry: spatial residue projection and the phase of an angular Mellin integral
Tape-native loop: fold translated points, integrate signed heights, seal directions, fit free polynomial, grade
Repro: bash replay.sh
Hardware dependency: none
