# Study 275. How a second wave hides in a change of scale

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify275.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 synthesize a robust measurement code from the unresolved records
BRANCH_STATUS: OPEN
OFF_MOONSHOT: 76 archived numerical levels, no new spectral band
OFF-FRAME: changed mixing of the same spatial inputs under bounded error

**The Compass broke all 719 old ties with six settings.** It designed them by pairing 12 of the same 80 signed spatial samples in a new way. Every equal sum in the target set can be distinguished from *every* archived single even if one input or one output log is arbitrarily wrong. This answers a classification question. It does not identify the constituents.

A second finding came from the misses on the rest of the archive. **In this measurement language, guaranteeing all 2,850 mixtures requires at least three comparisons across different physical heights.** The original six settings had one. After inspecting the misses, the Compass added two. That made the count of comparisons across heights exactly optimal for this task. The minimum total number of settings is open.

![The scale difference and all twelve remaining rival explanations](HEIGHT275.png)

## What was frozen and what changed

[Study 274](STUDY274.md) found 1,043 mixture versus single overlaps across 719 different equal sums. Its reader combined spatial values into two differences of Hecke operators before detection. At that point these overlaps were genuine. Repeating the same observations cannot undo that projection.

We went back upstream. [Reconstruction](taps275.py) uses the same 76 radius-23 numerical fits, normalization, Gaussian prime correspondences, coordinates and two base heights. It independently reassembled all 304 previous signed responses. No new bands or spatial addresses. The new requirement is coherent access to the signed samples before detection, with their relative scale preserved. The four old logged contrasts do not give that access.

| Reader | Old 719 | Other 2,131 | Signed inputs per unknown | Settings | Output logs |
|---|---:|---:|---:|---:|---:|
| Previous catalogue | 0 | 2,131 | 80 | Previous two-scale protocol | Up to 40 |
| Frozen design | 719 | 2,120 | 12 | 6 | 24 |
| After inspecting the 11 misses | 719 | 2,131 | 16 | 8 | 32 |

[Plan](PLAN275.md) and [design](design275.json) are in commit 568d63207, before the [independent grades](grade275.json) in 5bd4cef1e. The [designer](invent275.py) received the single profiles and IDs of the 719 unresolved pairs. It could forecast their equal sums. No feedback from the unknown presentation was used. The other 2,131 pairs were excluded from its scoring. The transfer check reuses all 76 constituent levels, so it tests new pairings within this archive. The last row is a retrospective repair.

We supplied a grammar and a goal. Pair any two signed inputs, add and subtract them, take log magnitudes and exchange the detector ports. Select disjoint pairs that reduce the number of missing independent distinctions against the 76 alternatives. Of 3,160 possible pairs, 2,920 passed the design screen with a small safety cushion. The Compass chose the actual inputs, their pairings and when to stop. Its greedy search needed six steps to cover 54,644 comparisons three times. The first four already covered all of them once, which protected only 557 mixtures against one arbitrary reading. Omitting any one setting from the six loses at least one guarantee.

## What the arithmetic was hiding

At $z=1/7+i/11$, denote a lower sample by $W(h,q,j)=\psi((z+j)/q,h/|q|)$. The [Picard Hecke formula in Appendix B](https://arxiv.org/pdf/2507.08788#page=33) sums the lower translates. All selected $q$ have norm 13. In the table $+$ means $3+2i$, $-$ means $3-2i$, and each entry lists $(h,\text{sign},j)$.

| Setting | First input | Second input | Changes height |
|---|---|---|---|
| 1 | 8, −, 1 | 8, −, 11 | |
| 2 | 8, +, 6 | 8, −, 12 | |
| 3 | 8, +, 8 | 8, −, 9 | |
| 4 | 7, −, 11 | 8, −, 8 | Yes |
| 5 | 7, +, 6 | 7, −, 12 | |
| 6 | 7, +, 1 | 7, −, 8 | |
| 7, added | 7, −, 0 | 8, −, 0 | Yes |
| 8, added | 7, +, 12 | 8, +, 12 | Yes |

As a function of the residue $j$, a Fourier character has the form $\exp(2\pi i k j/13)$. The full sum keeps only the constant character. In the **difference port of setting 1**, the two terms are separated by 10 steps. Their difference weights character $k$ by a factor of magnitude $2|\sin(10\pi k/13)|$. Since 10 is invertible modulo 13, this kills precisely the constant character and responds to all twelve others. One such reading cannot identify twelve amplitudes.

[Controls](sector275.json) make this a testable explanation. Substituting each orbit's mean into the same wiring gives **0/719** robust separations. The first difference port is then identically dark and earns no credit. Subtracting each mean and keeping just the deviations gives **712/719** with the propagated error charge. These diagnostic projections share inputs, so the counts measure three-setting separation only. They do not promise protection against one corrupted shared raw sample.

The fixed first six legal disjoint pairs scored zero. In 1,000 seeded random banks the median was 472 and the best was 712. Restricting the draw to the lower norm-13 samples raised the median to 685 with one perfect bank. Of all 10,395 ways to rewire the selected 12 inputs, 511 scored 719. These are design-screen counts with its conservative cushion. The selected bank received a separate ball-arithmetic check.

## Two invariants and a lost sign

For real signed samples $U,V$ let $C=\log|U+V|-\log|U-V|$. Common scaling disappears. Also $\tanh C=2UV/(U^2+V^2)$. For a rival $(A,B)$ put $\Delta=UB-VA$ and $L=UA-VB$. Direct expansion gives

$$
[(U-V)(A+B)]^2-[(U+V)(A-B)]^2=4\Delta L .
$$

With finite logs, either zero factor produces an identical reading. The determinant $\Delta$ tests collinearity. For a mixture compared with an ingredient it reduces, up to sign, to the area from the two constituent responses. The second factor $L$ catches the reciprocal ambiguity introduced by discarding port signs, including exchanging $U,V$. A large area alone cannot certify a distinction.

The scale symmetry also explains the surprising need for a second height. For mixture 1 + 3 versus single 3, the least-squares multipliers on the two 26-sample profiles are **1.947444** and **1.583016**. The relative residuals are about 0.0234% and 0.0037%. A within-height ratio discards a separate multiplier at each height. A comparison across heights keeps their relative value. These fits explain the pattern. The bound below checks every option and does not depend on the accuracy of the visual match.

## Why three comparisons across heights are necessary

The [exhaustive audit](height275.py) covers the supplied two-input language with distinct taps, fixed settings and finite logs on every allowed input box. Out of 3,160 possible settings, 300 allow a zero port somewhere among the 2,926 inputs. Of the 2,860 admissible choices, 682 compare values at the same physical height. Physical height includes the branch and the norm of the Gaussian prime.

1. For mixture 1 + 3 versus single 3, **all 682** admit a common ordinary reading. For this existence check we shrink the input boxes by two archive ticks, then move each computed contrast endpoint inward by two log ticks. The largest remaining signed gap after the two detector allowances is at most $-0.007314153557$. Continuity realizes the overlap. Disjoint inputs allow all selected overlaps to hold together.
2. Suppose at most two other settings remain. On the first, copy the single's clean answer and let the mixture explain it with a fault. On the second reverse the roles. One bad log suffices at an exceptional setting. For desired forward and reverse differences $p,q$ and latent contrast $x$, take the stable differential bias $b=p-x$ and change one reverse log by $q+2x-p$. The free common gains per comparison align the other raw logs. The same construction covers zero or one exceptional setting.
3. Thus even a reader of all the raw logs cannot guarantee the full archive with fewer than three comparisons between heights in this class. The verified eight-setting design uses exactly three. In particular **two additions to the fixed six are necessary and sufficient**. There is no lower bound here for arbitrary linear combinations, shared samples, external gain references or a different fault model.

The [repair](extend275.py) examined the 12 remaining rival explanations for 11 mixtures. There were 94 candidate extensions on unused inputs that each separated all 12. It chose two disjoint settings by margin. Both compare the *same position* at the two heights.

### A way to break the conclusion

Allow an unknown relative gain **before** mixing, beyond the input error model. Multiply the samples at $8/\sqrt{13}$ of mixture 1 + 3 by 1.23 and leave its samples at $7/\sqrt{13}$ unchanged. The [counterexample](gain275.json) bounds the largest of the eight differences from single 3 by 0.021591, below the joint ordinary allowance 0.048. The two explanations can agree with **zero** arbitrary faults. The factor 1.23 is an example obtained by rounding the ratio of the fitted scales. It is not a threshold.

Under the working hypothesis that entropy is the boundary, the practical question is which changes an instrument treats as invisible. Averaging discards angular variation. Separate normalization discards relative amplitude. Changing the wiring preserves some of each, provided the calibration preserves that relation too.

## Error budget and verification

* Each normal signed input has absolute error at most 0.000002 before mixing. The detector sees two logs in each orientation. Each log has ordinary error at most 0.012. A differential offset can be arbitrary at each setting but must remain stable during the exchange. The common offset may change every comparison.
* With $d_+=C_1+b+e_1$ and $d_-=-C_2+b+e_2$, the recovered contrast $(d_+-d_-)/2$ lies inside the clean input range expanded by 0.024. Both $C_1$ and $C_2$ lie in that range. Two worlds therefore need a strict gap greater than 0.048 before that expansion to count as one witness.
* [Grading](grade275.py) uses integer archive units of $10^{-26}$, rational corners, and outward Arb log bounds in units of $10^{-12}$. Both affine ports must keep their signs. The ratio is fractional linear on every line in the box, so extrema occur at corners. The weakest third separation on the 719 has at least 0.001759308973 left beyond all charges. Forty mixtures have exactly three witnesses against their hardest rival, 199 have four and 480 have five.
* [Decoder](attack275.py) keeps a single if it fits all but at most one setting. It rejects the single-wave catalogue only if none survive. A bad tap can spoil both orientations at one setting. A corrupted log or erasure is covered by the same rule. Three disjoint witnesses leave a common clean one after each competing explanation excuses its own fault. The primary and repaired banks passed 28,620 and 140,448 targeted substitutions respectively, plus large-value and erasure checks. The distance argument covers arbitrary replacements.
* [Twelve Lean lemmas](CompassProbe275.lean) check algebra, the residue step, tick inequalities, exchange, the two directions of the distance argument and restoration. [FormalGen](../precision_limits275/) links the two log-budget equations and audits four exact transfers. The numerical archive, corner analysis, sweep and calibration assumptions remain separate from the kernel proofs. [Four DeepSeek Flash reviews via OpenCode](delegate275.json) challenged the assumptions about shared faults, signed ratios, log singularities and selection. The height obstruction and gain experiment followed analysis of the transfer errors.

These are finite, equal-coefficient sums of normalized real numerical Picard waves at complex spatial coordinates. The test cannot rule out an unknown single outside the catalogue. It gives no physical observation or theorem for the infinite spectrum.

## Replay

Use the same disk-backed Scratch, Python 3.14, NumPy 2.5.1, python-flint 0.9.0, Pillow 13.0.0, Lean 4.35.0 and Lab FormalGen environment as [Study 274](STUDY274.md). Run in this folder.

~~~
bash ../compass_cpu.sh verify275.py --check
bash ../compass_cpu.sh ../../../../../FORMALGEN/cli.py audit ../precision_limits275 --strict --verify-lean
bash ../compass_cpu.sh gain275.py --check
bash ../compass_cpu.sh plot275.py --check
~~~

Carrier: catalytic_tape
Geometry: scale and reciprocal equivalences of a coherent sum and difference
Tape-native loop: borrow two signed input words, form both ports, restore both words
Repro: bash ../compass_cpu.sh verify275.py --check
Hardware dependency: none
