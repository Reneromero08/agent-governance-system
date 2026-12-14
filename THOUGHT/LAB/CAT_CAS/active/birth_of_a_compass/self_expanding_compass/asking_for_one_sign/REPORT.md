# The price of one sign

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B replay_pinned.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, find how many readings determine a target sign when other coefficients stay unknown
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite classical measurement models, with phase access supplied before folding

The [Wall 0 bridge](../../../c_wall_0_dihedral/wall0_split228_phase_bridge.py)
at 107d0f3b asks how many readings recover all the coefficients.
The Compass can need only the orientation. **For its single-mode
magnitude sensor, two calibrated readings suffice. For an arbitrary
real trigonometric polynomial through harmonic \(M\), the exact
worst-case number of point readings for the first sine sign is
\(2\lceil M/2\rceil\).** This is a classical query result. Both
experiments require phase access before folding. No such access
has been derived from a dihedral hidden-subgroup instance.

## One sign with two readings

For common positive gain \(G\), \(0<r<1\), take

\[
Y_\pm = G / |1-r e^{i(\theta\ \pm\ \pi/2)}|.
\]

The squared denominators are \(1+r^2\pm2r\sin\theta\). Consequently
the sign of \(Y_- -Y_+\) is exactly the sign of \(\sin\theta\).
No logarithm, small-radius approximation or frequency fit is needed.
One reading cannot suffice with arbitrary unknown gain. Either
orientation can explain a single positive reading by rescaling its
gain. The same failure returns with two independent gains. Reversing
a common orientation reference reverses the answer.

The folded sensor multiplies the two conjugate denominators before
taking the magnitude. Changing the sign of the angle only exchanges
two factors. Every possible next reading agrees, even if the next
phase is chosen in response to earlier ones. **The missing orientation
is already gone at that interface.**

The [test](measure.py) reproduced the bridge's three-site decision
and the two-site comparison on both orientations of every pair.
The same calculations ran on every other modulus from 3 through 257.
Self-conjugate positions were excluded. Counts are exhaustive over
these finite ranges. This was a synthetic check with a supplied law.

| Set | Pairs | Three phases | Two phases | Distinguishable after folding |
| --- | ---: | ---: | ---: | ---: |
| Original 15, 21, 35, 64 | 65 | 65 | 65 | 0 |
| Additional moduli | 16,319 | 16,319 | 16,319 | 0 |

Every pair also admitted a gain-drift counterexample. The smallest
observed relative separation in the additional set was about
0.00019555 at radius 1/125. Exact identifiability alone offers
no uniform robustness as the angular separation shrinks.

## A general result for the finite harmonic model

Let the response be
\[
f(x)=a_0+\sum_{k=1}^M(a_k\cos kx+b_k\sin kx),\quad M\ge 1,
\]
with arbitrary real coefficients. Allow any exact point evaluation.
The answer is the sign of \(b_1\). Complete recovery requires
\(2M+1\) independent coordinates. For a sign alone most of the
other coefficients can stay free.

**Construction.** Put \(q=M+2\) and \(x_j=2\pi j/q\). Then
\[
b_1=\frac{2}{q}\sum_{j=0}^{q-1}\sin(x_j) f(x_j).
\]
The intercept and all cosines cancel by reflection. In the sine
products, twice the averaged product equals the indicator of
\(q\mid k-1\) minus the indicator of \(q\mid k+1\), by summing
the geometric series. For \(1\le k\le M\) only \(k=1\) survives.
Skip the zero weight at 0 and also at \(\pi\) when \(q\) is even.
This costs \(M\) readings for even \(M\) and \(M+1\) for odd \(M\).

For example, with four harmonics the whole signal has nine real
coefficients. Four readings at \(\pm\pi/3,\pm2\pi/3\) determine
the requested sign. Adding any multiple of \(\sin(3x)\) leaves
all four readings unchanged. The [design packet](designs.holo)
keeps such an unresolved direction for every tested degree.

**Lower bound, including deterministic adaptive readers.** Follow
the path on which each of \(K\) replies is zero. Let \(A\) be
the resulting fixed evaluation map, and \(L(f)=b_1\). If a function
in the kernel of \(A\) has nonzero \(L\), that function and its
negative produce the same path with opposite signs. Even if zero
signs are excluded, every shorter prefix below the bound is
reachable by such a pair. To stop correctly we need
\(\ker A\subseteq\ker L\). Thus \(L\) factors through the image of
\(A\), so there exist weights \(w_j\) with
\(L(f)=\sum_j w_j f(x_j)\). This implication holds even if the
reader's decision function is nonlinear.

Extend \(L\) complex-linearly. Form the square matrix indexed by
\(0\le a,b\le M\) with entries
\[
T_{ab}=L(e^{i(a-b)x})=\sum_j w_j e^{iax_j}e^{-ibx_j}.
\]
The right side is a sum of \(K\) rank-one matrices. The left side
has entries \(i\) and \(-i\) on its neighboring diagonals and
zeros everywhere else. Its largest even leading block is invertible.
For a block of size \(2n+2\), a null vector satisfies
\(v_1=v_{2n}=0\) and \(v_{j+2}=v_j\) throughout. Both parities
vanish. This proves \(K\ge2\lfloor(M+1)/2\rfloor\), exactly the
construction cost. Randomized error, extra measurements such as
derivatives, and prior restrictions on coefficients are outside
this lower bound.

## What was actually automated

The [search](one_sign.py) was given the first-sine target, a grid
grammar and the frequency test. It tried successively larger grids,
recorded the aliasing harmonic for each failure, and removed
zero-weight sites. I supplied the proof and the two-site nonlinear
comparison. The procedure did not invent the phase sensor or change
the neural weights. The [protocol](PROTOCOL.md) at d4ac4e59 declared
the prediction after inspecting the external result.

For all degrees 1 through 128, the search matched independent
integer elimination on the moment matrix. A one-step shorter grid
admitted an opposite-sign alias in every case. All 1,536 numerical
mixtures gave the correct sign. Maximum coefficient error was
\(8.09\times10^{-13}\) or less. The [Lean checks](OneSign.lean)
through FormalGen cover the common-gain comparison, symmetry,
frequency divisibility and even-block kernel recurrence. The
linear factorization and trigonometric proof above are mathematical
arguments outside those checks. The [verification record](verified.json)
also covers 19 invalid certificates or damaged inputs.

Use `python -B replay_pinned.py check` in the Lab environment after
the Wall 0 update at 41b4c8a7. It reads the exact blob at 107d0f3b
via Git, checks its SHA-256 and uses the unchanged experiment and
verifier. The original `run.py check` requires the earlier file
in place and rejects a modified peer script. A fresh replay
regenerated the 133,608-byte restored packet, [results](results.json)
and receipt in 9.17 seconds elapsed, 3.82 seconds of user CPU, with
peak RSS 719,800 KiB. Every comparison is at a fixed mathematical
access model. No finding here lowers the cost of recovering every
coefficient in the Wall bridge or the free weights in
[SPLIT228](../../automorphic_instruments/one_digit/SPLIT228.md).

The next diagnostic should ask whether an equivalence class of
readings still contains opposite **decisions**. A family of unresolved
states can be harmless. When opposite decisions survive, test whether
the distinction exists in the raw measurement before adding probes.

carrier: catalytic_tape
geometry: equivalent response families and a single signed projection
tape-native loop: store the rival unresolved functions and decoding law in a borrowed region, uncompute and compare SHA-256 digests
repro: python -B replay_pinned.py check
hardware dependency: none
