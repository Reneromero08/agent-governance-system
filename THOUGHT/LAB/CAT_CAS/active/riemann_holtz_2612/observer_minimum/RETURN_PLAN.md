# Does reversibility defeat the shortcut?

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B return_map.py --verify
Research-Gate: diagnostic prospective comparison for observer-minimum/015

OFF-FRAME for discovery. Keep the [nonlinear block decoder](BEND.md)
unchanged, including all costs, ties and the 32/64-site input families.
The burst family has a known sender ambiguity. Test recovery of the
received input, never claim to recover the pre-noise sender by inversion.

Test an overlooked possibility first. Replace each pair of normal and
inverted costs by the sign of their difference. At a common level all
nonzero differences have equal magnitude. Thus the two child signs a,b
give T(a,b)=(sgn(a+b),sgn(a-b)), with zero preserved. Enumerate the
nine transitions and test self-inversion. Reverse axes from all the
previous decoder's final differences, without using the minima or the
source. Count distinct phase fields versus terminal answers for 16
sites. Test every ternary field at eight sites. Try to falsify recovery
by cycling one terminal trit after observation. Verify all cost fields.

Also construct a reversible full state on N trits and N byte accumulators.
Use stride s=1,2,...,N/2. At each low index i<s, mix the phase pairs
(i+j,i+j+s) over all block origins j divisible by 2s. Count opposite
nonzero inputs for the sum branch and equal nonzero inputs for the
difference branch. Multiply these counts by one at s=1, two thereafter,
giving L and R. Shear the charges modulo 256 in this order.

    c[i+s] += c[i] + R
    c[i]   += L

This accumulates each frequency's minimum over all current blocks,
starting at zero. Terminal charges and phase preferences give every
score. Reverse T, recompute L,R, subtract L then the recovered old
c[i] plus R. Check arbitrary nonzero initial charges in addition to
the decoder's clean initialization. No saved input or history.

Time two reversible constructions including readout and actual return.
First run the full field forward, emit and invert. Also time its
forward-only version as a diagnostic. Second, compile each eight-bit
group into the previous table of eight minimum/trit pairs, use the
ternary shortcut to emit the answer and reverse the encoded groups
from their phase digits. Require a genuine left inverse on the
entire valid source domain and clear its workspace. Distinguish this
encoding from the full permutation on arbitrary ternary fields and
charges. Confirm the inverse cannot consult the source. Include the
previous direct tiled, looped and fixed ternary baselines without any
obligation to simulate a return for a state they never constructed.

Use fresh reduced-priority headless QEMU boots 15361 to 15366. For
each length use 512 uniform, 512 planted N/8 single-flip, and 512
planted N/32 eight-site burst plus N/16 single-flip jobs per boot.
Complement input and guards for controls and resolve tied signs by
the same rule. Rotate method order and reverse by boot. Equal 224
stack/work bytes plus 32 register bytes per method. No dirty bits.
Read-only image cap 61,568 bytes. Charge workspace clearing, switch,
all input and table accesses, every transition, output, inversion and
return. Report integrity checking separately and combined. Exclude
fixture and truth construction, extra interventions and trace checks,
host verification, logging and boot. Inventory static constants and
build work. No calibration. One batch, two reversible variants.

Require zero faults, every targeted corruption detected and a timing
margin of at least five percent after maximum deviation from each
paired median across all cells. A cheap compiled inverse could avoid
replaying the full trajectory. The direct decoder can still skip the
inverse and most intermediate states. No speed inference from recovery
alone. Stop after this test.
