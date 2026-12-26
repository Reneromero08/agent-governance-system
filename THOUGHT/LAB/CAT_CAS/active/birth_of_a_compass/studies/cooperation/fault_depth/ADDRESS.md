# Full recovery takes ten replies on the minimum bank

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B adaptive.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 compare the number of installed observers for partial and full recovery
BRANCH_STATUS: OPEN
OFF_MOONSHOT: one faulty peer and unknown common drift on finite trays

After the [installation result](INSTALLATIONS.md) at `12a749b9`,
the same 108 registered peers can identify both the primary offset
and the common drift in **ten adaptive binary replies** with at most
one adversarial reply. This additional search was exploratory.

The [partial task](README.md) takes nine replies and requires only 93
installed peers. No strategy with that original bank can recover the
drift in every case. Adding the 15 registrations changes what can be
inferred even if the controller can contact every installed peer.
When access is adaptive, the extra worst-case communication is one bit.

## Counting the replies

A controller that always finishes in nine replies could pad all
short replies to a common depth of nine with unused binary questions.
For each of 62 settings it must then recognize the honest transcript
and the nine ways to flip one bit. These ten paths differ at the first
flipped position, even though later questions can change. Different
settings need disjoint paths. This requires 620 strings where only
512 exist.

[Address.lean](Address.lean) handles early stops directly. With h
replies left, a setting that can still tolerate an error needs h+1
units of capacity. One that requires honest replies needs one unit.
At an internal node the honest branch of a protected setting needs h
and the flipped branch needs one. At a leaf only one address can be
right and h+1 is at most 2^h. Summing over the distinct addresses gives
the lower bound for every binary tree, irrespective of its inventory.

The [constructor](address.py) balances these capacities while tracking
every installation used. It returns an address only when one setting
remains. As in the earlier search, only a successful witness is
conclusive. In [the saved policy](adaptive.json) an internal node is
`[t, code, zero, one]`. A leaf is the address d+15+A, where A is 0 or
32. Recover d by taking the residue modulo 32 and subtracting 15.
Each pivot is contacted in copy order. Pivots -15 through -1 have
four peers each and the remainder have three.

[The certificate](address_proof.py) projects each leaf to a Boolean
test of equality with the true address, reuses the equivalence of the
single-error checker to actual runs and supplies the tree to Lean.
FormalGen verifies 26 imported declarations and eight new theorems,
including `tenNecessary` and `tenSuffice`. The upper bound checks
all 62 addresses, the maximum path length, valid requests, the copy
limits and every allowed error schedule.

## Replay

[The simulator](adaptive.py) regenerates and checks the registration
receipt, then tests every setting with no inversion and with each of
108 potential inversions. All 6,758 outputs were exact. Exactly 496
assignments flipped a contacted peer. The resulting 558 distinct
paths cover every leaf. This includes all clean paths.

| Path length | Clean settings | All distinct clean or single-error paths |
| ---: | ---: | ---: |
| 7 | 2 | 2 |
| 8 | 58 | 61 |
| 9 | 2 | 269 |
| 10 | 0 | 226 |

Each path was also replayed through private operands and permutations
at seeds 2581000 and 2581001. A wrong bit was induced by an actual
offset change to the target observer. Replays used 5,183 replies,
335,528 ordinary pulses and 821,789 composed-input pulses. The 62
clean runs used 496 replies and 108,592 pulses. Request contents,
training and computation are outside the proof of reply optimality.

Use the same Lab environment as [the first experiment](README.md).

```sh
python3 -B resolution.py --check
python3 -B adaptive.py --check
```

carrier: catalytic_tape
geometry: separation of neighboring residues by single-use binary reports
tape-native loop: borrow, disturb, extract, restore, calibrate, compose, compare, replay
repro: python3 -B adaptive.py --check
hardware dependency: none
