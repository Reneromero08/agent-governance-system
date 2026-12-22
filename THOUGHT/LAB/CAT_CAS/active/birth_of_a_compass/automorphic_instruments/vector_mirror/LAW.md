# An arithmetic table inside a reflection

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: reconstruct an unknown vector reflection and test the recovered arithmetic
OFF-FRAME: integer scale window, homogeneous inversion, real orthogonal involution, optional quadratic translation prior

Research-Gate: diagnostic theorem. The analytic source and numerical error bounds are in [SOURCE](SOURCE.md). All uniqueness statements here specify the allowed transformations.

## Before using arithmetic

The trial model is F(y)=t^(−k) M F(1/(Ny)), t=√N y, with a real orthogonal involution M. At a positive real anchor write f=F(y), g=F(1/(Ny)). Then

    (fᵀ f)/(f* f) = (gᵀ g)/(g* g),       ||g||² / ||f||² = t^(2k).

The first complex number records the normalized difference of the squared lengths of real and imaginary parts and twice their normalized inner product. It loses the rotation, scale and weight together. It is constant on a real wave. If y=1/√N the test is tautological, so use 1/y²=1024.5. For the 2,201 permitted integers the norm quotient alone always admits a real k. On these two sources both the shape and the integer-weight shortcut select the correct scale independently. No general claim of a unique scale from one shape comparison follows.

For complex heights let x=t^k F(y), z=F(1/(Ny)). Then z=Mx. The real and imaginary parts of x+z are positive eigenvectors, those of x−z negative, allowing zero vectors. Every other real orthogonal involution giving the same pairs agrees on their joint span. Conversely any orthogonal involution on its orthogonal complement is free. This is the missing-information invariant before using a source dictionary. A single complex pair supplies at most two real dimensions per sign.

[infer.py](infer.py) uses midpoint orthogonalization to select columns only. For a square matrix P of the selected interval columns with signs J, it encloses M=P J P⁻¹ by verified ball inversion. This is conditional on an exact involution fitting the readings. [The lattice proof](SOURCE.md) supplies existence. The exact trace is p, since each diagonal entry is the orbit size divided by p. Thus the positive and negative dimensions are (p+1)²/4 and (p−1)²/4. With the pairs alone at least 5 and 8 are necessary on these examples because fewer cannot span the positive space. The observed prefixes attain both bounds. This lower bound excludes the separate scale probe and any knowledge of trace or arithmetic.

If given the trace, identifying just the negative space suffices. With A containing a basis of negative directions as rows,

    M = I − 2 Aᵀ(AAᵀ)⁻¹ A.

[economy.py](economy.py) verified this after two and five pairs. Fewer cannot fill either space, so without any other prior a positive and a negative line can still rotate together while preserving their multiplicities. The trace is a powerful extra assumption. No end-to-end cost advantage is claimed.

## From continuous readings to finite products

The even harmonic identifies opposite residues r and −r. For the true operator let o denote the origin and define

    V[i,j] = M[i,j] M[o,o] / (M[i,o] M[o,j]).
    V[i,j] = cos(2π det(i,j)/p).

Only the origin column is strictly positive, since a nonzero vector pairs onto every residue. The cosine product rule yields

    2 V[:,a] V[:,b] = V[:,a+b] + V[:,a−b]       (pointwise product).

The [reader](algebra.py) first discovers the positive column, normalizes and inverts the column basis. It checks whether the coefficients admit unique integer multiplicities summing to two. Exactness on this source follows from the formula. Starting at o,a and removing the predecessor from each product with a walks through multiples of a. First return to o gives p. Nothing here fixes which member of a product is the sum. The common alternatives are a useful part of the output.

## A scale hidden in the phase

For each channel define Q(r) mod p by F_r(y+i/p)=exp(−2πi Q(r)/p) F_r(y). The exponential series shows why all terms in the channel turn together. A quadratic phase satisfies

    Q(a+b) + Q(a−b) = 2Q(a) + 2Q(b).

The reader tests this prior with linear algebra over the recovered prime. It finds dimension three and selects independent a,b and one of the two product channels. Call that third channel a+b by choosing the sign of b. The three readings determine the phase on the whole table. More generally the parallelogram identity gives Q(0)=0, Q(na)=n²Q(a) and
Q(na+mb)=n²Q(a)+m²Q(b)+nm B by taking constant second differences along each direction, where B=Q(a+b)−Q(a)−Q(b). These are three free coefficients for odd p.

**With the determinant constraint, only the orientation of the cross term can remain.** In the basis of [SOURCE](SOURCE.md), Q(x,y)=2x²+xy+cy² and D=8c−1. The measured N implies D=N/p² under that source normalization. The entry V[a,b] determines det(a,b) up to sign. Therefore

    B² = 4 Q(a) Q(b) − D det(a,b)²    mod p.

If this vanishes the third value is fixed. Otherwise the two alternatives are opposite and the sign of the imaginary part of the third phase after removing the first two phases distinguishes them. In particular two zero phases in the first system do not imply a zero phase on their sum.

Both signs occur in the orbit of the form under determinant-one relabelings in [the exact checks](orbit.json). Across all ordered independent pairs and both third choices the first system has 32 forced and 208 two-way cases. The second has 108 forced and 900 two-way cases. In the separate interface with **only** the table and determinant, the split orbits here have 30 and 56 distinct phase assignments. Two adaptive p-valued answers label at most 25 and 49 leaves. Some ambiguity is inevitable. Two independent answers plus one conditional binary answer always suffice. This concerns discrete replies. Reading the sign in the retrospective calculation still used an actual complex measurement.

## Two independent anchors do not fix the registration

Suppose two banks share the exact operator but differ by an unknown permutation preserving it. An origin is recognized by its positive column. Fix two nonparallel channels a,b. In coordinates x=ra+sb the pair V[a,x],V[b,x] fixes r,s individually up to sign. Hence each channel has at most the two possibilities [r,s] and [r,−s]. The mixed channel [1,1] goes either to itself or to [1,−1]. The second possibility is realized by flipping one axis, which negates every determinant and preserves all cosines.

After composing with this flip if necessary, [1,1] is fixed. Its pairing with x then distinguishes s−r from −s−r up to sign unless 4rs=0. For those exceptional points one coordinate is zero and the two labels already coincide. Thus **exactly two** registrations preserve the two anchors for every odd prime here. They fix the p channels on the two axes, counting the origin once. Arbitrarily long histories on those channels agree because the labels themselves are fixed. One additional known mixed correspondence suffices.

[anchors.py](anchors.py) enumerates compatible permutations on the measured matrix using entry overlaps. Any exact symmetry must survive. There were only two in each system, with the actual flip certified by the proof. Every recorded pilot separates the two proposed third channels in both systems. A single binary comparison to the two known alternatives can therefore settle the registration. The second bank has withheld the unanchored histories in this test. The registrations describe different bindings of the same functions. The distinction matters for choosing the next channel, with no assertion of different intrinsic spectra.

## A second reading of the discriminant

Let T be diagonal with entries exp(−2πi Q(r)/p). Take p odd with p not dividing D. On the full unquotiented space the finite kernel is exp(2πi det(r,s)/p)/p. Completing the square gives, for each nonzero l modulo p,

    (M T^l M)[r,o] / M[r,o] = g exp(2πi Q(r)/(l D p)).

The exponent means the residue Q(r) times the modular inverse of lD, divided by p. Indeed the linear term in s is det(r,s), and the optimum shift is the inverse Hessian on (−r₂,r₁) divided by l. The corresponding quadratic value is Q(r)/(l²D), giving the stated sign after multiplying by l. Opposite vectors have the same result, so normalization survives the quotient. For these split forms Q is a nonzero scalar times the product of two independent linear forms over the finite field. Summing over one coordinate makes the normalized origin sum g=1. The [audit](orbit.py) recovered D mod p as 1 and 5 from all nonzero l without passing D to the search. This is a consistency check using the inferred translations. It is not an independent dataset.

[FormalGen and Lean](Mirror.lean) checked the determinant identity, the factorization of the two-branch condition and the dual quadratic substitution over commutative rings. Interpreting a zero product in a field, the analytic statements, registration argument, rank computations and finite enumerations remain outside that kernel check.

Carrier: software_orbit
Geometry: reflection of partial theta waves and arithmetic of channel products
Tape-native loop: find a scale, infer a mixing law, predict hidden transforms, audit against the lattice
Repro: bash replay.sh
Hardware dependency: none
