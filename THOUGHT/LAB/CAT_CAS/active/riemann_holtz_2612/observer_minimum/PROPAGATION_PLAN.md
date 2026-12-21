# Can an initial distance map predict where a bit goes?

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B propagation.py --verify
Research-Gate: diagnostic prospective theory test of a response law and its counterexamples

Continue the [standing goal](ENTANGLEMENT_GOAL.md). OFF-FRAME for
a complexity crossing. This tests identifiability, with no optimization,
parameter search or timing claim. No spatial coordinates, edge list or
fitted interaction weights. Label the qubits only to send and receive.
We supply a clock, a preparation promise and a law of motion. Test their
necessity separately. No inferred distance may enter the Hamiltonian.

Use all 512 random pure singlets of [the first test](ENTANGLEMENT.md)
and 32 fresh draws for each of N = 4, 6, 8, 10 by the same generator
with seeds 61000 + 1000 N + trial, trials 0 to 31. Include the complex
conjugate of each state as a matched control. Do not select samples.
Check the regular four-mode case with equal amplitudes on complementary
weight-two words and relative phases 1, omega and omega squared on
the three pairings, omega a primitive cube root of unity.

Write a random classical sign b locally using (I + i b Z_i)/sqrt(2).
Observe only Z_j on the receiver. Use half the signed difference of
the two expectations as response D. Include every ordered distinct
pair. Verify zero before motion and check total conservation including
the sender. Test times 0, pi/6, pi/2 and pi in dimensionless units.

Start with J = sum of Pauli vectors divided by two and H = J squared / 2.
Predict D_ji = sin(t) (1 - d_ij squared / 2) using only the original
one-axis distance map, a uniform interaction and the known time.
Compare to the exchangeable prediction -sin(t)/(N-1). At pi/2 score
the largest absolute response against smallest distance and largest
absolute correlation. Count a top hit only for unique winners with
gaps above 1e-9. Report ties and signed errors separately. Include
an operational write by replacing the source with the Z eigenstate b.
Predict -C_ij sin(t/2) squared off site for this second channel.
Check both writes after complete Z dephasing, which keeps all Z
distances. Separate failure to write from failure to transmit.

Then keep the initial states fixed and distinguish just one mode k by
adding S_k dot J to H. Try every k, with unchanged permutation symmetry
among the rest. All singlets still have zero energy. No pair layout.
At pi/2 count changes to the strongest receiver, including swaps between
conjugates with identical complete pair data. Count ordered source and
marked-mode choices with i different from k. Include k as a receiver.
Report separately the effect of changing the law and the effect of
conjugation. A single strict reversal refutes universal routing by pair
geometry. For distinct i,j,k test the more discriminating prediction

    D_ji = -Im( (A+2B) C_ij/3 + 2(A-B) i chi_ijk/3 )
    A = exp(-2it), B = exp(-it/2), chi_ijk = expectation of X_i Z_j Y_k.

Here i multiplying chi denotes the imaginary unit. For the regular
four-mode control use also the unmarked check on the original and
conjugate states. Test the symmetric part (set chi to zero) against
the conjugate mean. Require agreement with independent matrix
evolution to 1e-9, including relabeling, with no adjustment after
observing outcomes. Record any failure. These tests concern finite
signals, not physical photons, propagation speed or general spacetime.
