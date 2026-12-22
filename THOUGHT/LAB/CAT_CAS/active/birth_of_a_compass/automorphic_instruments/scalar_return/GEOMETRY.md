# The sign cube behind the critical values

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: recover the trace geometry from one spatial wave and actively split genuine oldforms
OFF-FRAME: normalized equal trace, bounded dimension and level, divisor law family, rational commuting involutions

Research-Gate: diagnostic inverse calculation designed **after** seeing the critical values. The test is a blinded file interface on known data, not a new independent holdout. No tuning.

For a given base let B be its primitive completion at 1+i. In a complete block for one r let Vⱼ be the contribution to B from the j-th Galois orbit, including normalization by the entire dimension. Each orbit has one root sign because its root number is rational. Complex conjugation and the functional equation imply Vⱼ is real for a positive sign and purely imaginary for a negative sign. Thus the plotted values are

    z = B + exp(−i log r) Σⱼ σⱼ Vⱼ,              σⱼ ∈ {−1,+1}.

The centroid recovers B. Uniform coverage cancels all mixed terms in the ordinary complex second moment

    M = mean((z−B)²) = exp(−2i log r) Σⱼ Vⱼ².

The last sum is real, with opposite signs for the two sets of axes. This uses a complex square, not an absolute square. Provided M≠0, testing whether exp(2i log m) M is real can isolate an integer m within a bounded search. Equal energies on the two axes make this test silent. A finite precision search over an unbounded range cannot assume a separated phase. Rotation of an unknown measuring frame also invalidates the absolute labels.

Give the reader each complete single-r block in isolation, shuffled, without r, sign labels, sizes of the other blocks, period data, base level or pairing. Supply axes calibration, the template above, integer range 2 through 6000 and 10⁻⁷ quadrature uncertainty. Keep only the complex midpoints rounded to 10⁻⁷ from the longer path calculation with charge for rounding. Predict that the moment identifies every r and that the reader can recover both the number of axes per root sign and the unordered flip graph. Compare to the shorter series' arithmetic orbit labels only after freezing predictions. An unresolved rotation, cluster, pair, wrong edge or wrong root count is a failure on that block. Keep all failures.

The inverse uses three facts. First, separation of all rotated observations implies no true sign combinations coincide under the stated model. Second, the axis projections are complete signed subset sums, with the product of their distinct counts equal to the number of points. If the product of the numbers of disjoint interval clusters already equals that number, each cluster must denote exactly one value. Third, the least positive displacement from the minimum is twice the shortest remaining generator. Pair points at that displacement using the least unmatched point first. It must be on the lower side, since its lower partner would otherwise still be unused. Refuse ambiguous matches. Repeat on the lower halves, assigning the removed coordinates back to both halves. This recovers only unlabeled axes and adjacency up to permutations and flips. Four independent signs give a 4-cube even when the planar picture is simply two rows. Orthogonal lengths in four dimensions and continuous four-dimensional motion are not inferred.

Carrier: software_orbit
Geometry: rank of the scalar Hecke trace pairing, opposite-sign lifts and spatial return
Tape-native loop: acquire scalar samples, infer pairing and return, commit binary questions, audit exact path actions
Repro: bash replay.sh
Hardware dependency: none
