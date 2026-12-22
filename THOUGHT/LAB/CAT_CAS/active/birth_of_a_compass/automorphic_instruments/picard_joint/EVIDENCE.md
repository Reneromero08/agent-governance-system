# Verification and provenance

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: decide joint equality of two infinite angular gases at a common complex argument
OFF-FRAME: occupied full-level Gaussian windows, normalized Hecke branches, supplied angular laws and reciprocal root bounds

Research-Gate: diagnostic theorem replay. No optimization. Prior tables and their occupancy claims are inputs. No new spectral band, neural retraining or changes to the frozen nuisance series.

Run `bash replay.sh` from this directory using the Lab Python environment with python-flint 0.9.0, Pillow, DejaVu Sans and the installed FormalGen Lean toolchain. Replay took about six seconds with one numerical thread at reduced priority. This excludes the earlier occupancy and spatial solves. OpenCode review was unavailable because the managed Scratch allocator could not attribute the turn. Separate code paths here are local checks by the same author. No independent reviewer or priority claim.

## Proof ledger

1. [Opening test](PLAN.md), [joint.py](joint.py) and [original margins](joint.json). The failure at 9 remains recorded. [exact.py](exact.py) separately checks the projection constants from integer tables with rational arithmetic. See [DUAL.md](DUAL.md) for the scale elimination and [LAW.md](LAW.md) for angular and tail arguments.
2. [Scalar challenge](SCALAR.md) and [scalar.py](scalar.py). The angular interpolation and local bounds use only three small split norms. The infinite existence argument uses the [earlier disk transfer](../picard_turn/ZEROS.md), following the classical [vertical-limit mechanism](https://www.math.u-bordeaux.fr/~ayger/GT-Dirichlet/DocumentsAnnexes/dirichlet-Heddelman.pdf#page=10). Neither the scalar theorem nor its transfer assumes that the three local terms form the complete gas.
3. [Switch calculation](switch.py). Replays the preceding panel with [the earlier code](../picard_turn/cross.py). The third window supplies the necessity theorem. The other three are controls against treating it as universal.
4. [Lean source](Joint.lean) and [FormalGen certificate](kernel.json). The check locks the statement skeleton, rejects a changed inequality and checks the four named declarations. The final one is the binary switch. [verify.py](verify.py) checks the earlier three-statement digest and certificate as well. The proofs use Std. They cover finite algebra and the conditional scaled inequalities. No formal kernel claim for the analytic argument.

## Explicit witnesses

The [locator](disks.py) removes the nonzero common factor i p^(−w/2), with p the first surviving norm. It uses the first two terms for starting points and twelve Newton steps on the truncated polynomial in exponentials. Floating candidates carry no authority. For the [saved decimal centers](disks.json) use radius ρ=.02. If the scaled retained terms at a center are tⱼ with frequencies fⱼ=log(nⱼ/p)/2, put

    L=ρ |Σ fⱼ tⱼ|,       B=Σ |tⱼ| (ρ fⱼ)² exp(ρ fⱼ)/2.

On the circle compare the true linear term to the remaining terms with Rouché. If L exceeds |Σ tⱼ|+B+tail throughout the balls, exactly one zero lies inside. Conversely, if the constant dominates all remaining terms, none does. The complement is checked separately with its own scaling. For the omitted contribution use the [power bound](LAW.md) with the all-integer integral starting at 484 plus the known-prime powers k≥9. Multiply by the row norm upper bound 2 and p^(s/2) where s is the left edge. This works since all omitted norms exceed p. A formula using the right edge only on the scaling factor would be looser.

| Contrast | Confirmed disks | One center, approximately |
|---|---:|---|
| Z₄ | 3/4 | 8.23518 + 7.48070i |
| Z₈ | 4/4 | 10.71459 + 6.23838i |
| Z₄+i Z₈ | 4/4 | 9.02621 + 4.93049i |
| 14 Z₄/25 + Z₈ | 0/4 | unresolved |

The exact centers are in the JSON. These are examples with no ordering claim about the first zeros. Initially the complex row was encoded as (1,1) rather than (1,i). [Initial output](first_disks.json) and [digest](disks_first.pin) are retained, and replay reconstructs that source digest, checks the three unaffected rows and verifies the corrected angular quadrature explicitly.

The [second implementation](audit.py) evaluates the actual local log ratios from paired denominators directly at each of 128 arc enclosures per confirmed circle. For x=q^(−w/2), a=xz, b=x conj(z), let D=(1−ca+a²)(1−eb+b²). Reversing the angle changes D by (c−e)(a−b)(1−x²). Apply log1p to this difference divided by D. The code checks the increment is small. The Euler branch also follows by the absolute log bound. Add an enclosure of the entire missing tail before checking each rectangle excludes zero. The true boundary arc and the segment between chosen adjacent intersection points lie in the same convex rectangle. Straight-line homotopy preserves winding. A positive-ray count on the dyadic polygon uses exact rational arithmetic. [All eleven counts](audit.json) are one. The [audit protocol](AUDIT.md) provides no rescue for unresolved disks.

Manifests are input and output consistency checks, not externally timestamped preregistrations. The transfer and stronger scalar question were derived after the first three margins were known.

Carrier: software_orbit
Geometry: shared prime phases and linear projection of two angular log contrasts
Tape-native loop: derive prime directions, eliminate one contribution, certify the remaining gap against infinite tails
Repro: bash replay.sh
Hardware dependency: none
