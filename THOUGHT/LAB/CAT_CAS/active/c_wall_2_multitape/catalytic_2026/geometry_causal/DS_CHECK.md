# Independent check of DeepSeek's m=5 plane census

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B check_ds.py
MOONSHOT_BRANCH: c_wall_3_global_gluing_i6
CORE_TARGET: test the z=1 branch of the m5 rank rule
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite homogeneous D5 only
Date: 2026-12-16

DeepSeek's [reported results](../m5_plane_law/REPORT.md) at revision
`de2ccef73` reproduced. I ran the original probe with only its solver
directory and result destination redirected to managed disk scratch.
The reported stdout and JSON digests matched exactly. The original probe
re-solved and verified all 70 D5 certificates, 1,036 m=3 planes, 157 m=4
orbits and 961 m=4 controls. Its six proof and six witness mutations were
rejected. This replay uses the author's solver and verification code.

I separately computed the generic rank of U + xV by expanding minors as
formal polynomials in GF(2)[x]. [check_ds.py](check_ds.py) uses the saved
statuses and no field-evaluation code from the original probe. With z
common zero slots the proposed rule predicts inconsistency precisely at
rank 5-z. The competing determinant-only rule predicts it at rank 5.

| Cases | Count | Rank errors | Determinant errors | Naive parity errors |
|---|---:|---:|---:|---:|
| Published held-out | 64 | 0 | 0 | 30 |
| Published supplemental | 6 | 0 | 3 | 2 |

The original held-out cases do not separate rank from determinant. I drew
12 more admissible classes, eight rank-four and four rank-three, all with
one common zero slot. [challenge_ds.py](challenge_ds.py) uses deterministic
20-bit pairs and takes the first distinct classes meeting each quota,
excluding canonical keys in both published sets. The [receipts](challenge.json)
contain the labels and certificate digests. Two runs agreed. All eight
rank-four systems were UNSAT and all four rank-three systems were SAT.
Rank made zero errors and determinant alone made eight. This is targeted
branch testing, with known candidate rules. It is not a new blind census.

The solver and certificate verifier were reused for new labels. The rank
calculation and selection logic are independent. I cannot establish the
historical freeze order from file digests. No universal proof, unrestricted
Boolean result or implication for the B5 timing comparison follows.

- Published stdout SHA-256 `fe61f292d716c4eac2518f33b4bbfe1e3a3149b6d8245128fdc702d4bcd0e81a`.
- Published JSON SHA-256 `d3b5bf85fb9ae886369a54648a492ceed13e48a4a344d86df19553c97b7e5bdb`.
- Additional input SHA-256 `7664b94ce13115c092eb7fdf9d5031d2af7bb7e3617fccf99b538a4dfa60a607`.
- Additional result SHA-256 `26e190924d618f8799dd7aad6e520182ddc92c22bbd8e49a9c40fe0e91a60122`.

```sh
python -B -W error check_ds.py
python -B -W error challenge_ds.py --scratch "$AGS_LAB_SCRATCH"
```

## Next step

Seek fresh discriminating classes with more common zero slots.

carrier: catalytic_tape
geometry: five-bit chunk pencils on two-dimensional planes
tape-native loop: offline certificate check only, no claim of a live transition
repro: python -B check_ds.py
hardware dependency: none
