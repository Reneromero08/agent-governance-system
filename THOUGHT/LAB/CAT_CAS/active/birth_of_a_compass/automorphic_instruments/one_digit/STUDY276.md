# Study 276. The wave can calibrate its own instrument

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify276.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 infer a blind transformation and design its calibration
BRANCH_STATUS: OPEN
OFF_MOONSHOT: 76 archived numerical levels, no new spectral band
OFF-FRAME: unknown stable gains, controlled routing on two existing heights

**The Compass recovered the hidden relative gain without knowing the incoming wave.** It found 52 ways to send the same unknown sample through both amplifiers. Eight measurements of the wave and three such controls separated every one of the 2,850 equal sums from every one of the 76 archived single profiles, under ordinary noise and one arbitrary replacement. The two positive path gains can be arbitrarily different as long as they remain stable for the trial.

[Study 275](STUDY275.md) showed how a 1.23 gain change before mixing could hide a second wave. This time we let the instrument choose what to measure about itself. The change in access is important. We gave the Compass two independently addressable input selectors before amplification and allowed direct magnitude readings. It found the wiring, its use as a calibration and the necessary repetition count. The old readings alone cannot do this.

![How one unknown input measures relative gain and why the third control matters](GAUGE276.png)

## What it discovered before seeing waves

We used only the two physical heights $7/\sqrt{13}$ and $8/\sqrt{13}$ from the previous study. Each has 26 signed spatial samples from the conjugate pair $3\pm2i$ on the complex plane. The underlying numerical waves, all 76 levels and all coordinates are unchanged.

The [bench](bench276.py) supplies anonymous exact unit responses in log amplitude coordinates. Its rows say what changes when each of 54 knobs moves by one unit. Knobs and selectors are permuted. The [learner](symmetry276.py) receives only two integer matrices. It computes the passive nullspace, seeks commands that see a previously invisible direction, and prefers ones that involve the fewest knobs. It receives no profile, example failure, gain label, height assignment or target answer.

* The 1,326 passive differences have rank 51. Equal signatures in their nullspace divide the variables into groups of 26, 26, 1 and 1.
* Of 2,704 commands, 2,028 increase the rank to 52. The 52 shortest depend on precisely two knobs. Decoding them after selection shows that they all route one signal to both amplifiers.
* With no new routing, rank stays at 51. Forbidding copies still permits rank 52, but every shortest useful command then involves four variables. Other calibrations may exist. [Integer rank checks](audit276.json) also reproduced the rule under relabeling and on two smaller artificial wiring diagrams.

This is discovery from an exact model of the available interventions. Learning the response matrices from noisy hardware is a different problem. The synthetic knob tests are model inputs, not live readings counted in the deployment budget.

## The invariant

Suppose path A has amplitude gain $A$, path B has gain $B$, and $x_i$ is a signed spatial sample. Looking only through the native paths, multiplying every input on one path by $t>0$ and dividing that path's gain by $t$ leaves its entire amplified signal unchanged. This is a symmetry of the passive instrument. The source and the amplifier can trade scale without leaving evidence.

The decisive experiment holds the input fixed while changing the path. The same perturbed value $x$ is routed to both sides, so

$$
\log |Ax|-\log |Bx|=\log(A/B)=g .
$$

A subsequent detector swap cancels stable differential output bias. Common signal scale and common amplifier scale remain invisible. Only one previously hidden direction becomes observable. That is the direction the task needed.

Within the working hypothesis that entropy is the boundary, the experiment gives a practical way to locate one part of that boundary. Find the joint changes to the world and observer that preserve every passive answer. Choose an intervention that keeps the world fixed and exposes the observer's contribution.

## Cost of one arbitrary failure

The [design](design276.json) selects five within-height sum and difference comparisons and three direct comparisons between heights. Archived tap indices are zero-based. The five pairs are (61,76), (59,79), (38,39), (16,33), (14,35). The three between heights are (15,54), (17,55), (18,56). The three controls use distinct additional inputs 22, 21 and 75. Total deployment cost is **19 signed samples, 11 settings and 44 output logs**. Each setting uses both detector orientations. This increases cost by 12 logs over the final Study 275 reader and relaxes its reliance on known relative gain.

| Active controls | Output logs | Sums cleared with ordinary noise only | Sums cleared with one arbitrary reading | Remaining rival pairs with one arbitrary reading |
|---:|---:|---:|---:|---:|
| 0 | 32 | 2,848 | 2,842 | 14 |
| 1 | 36 | 2,850 | 2,846 | 7 |
| 2 | 40 | 2,850 | 2,848 | 3 |
| 3 | 44 | 2,850 | 2,850 | 0 |

The [plan and structural response](PLAN276.md) were committed in 9b4a75b4b. The [numerical designer](design276.py) then saw the 76 profiles, generated all equal sums and chose a single fixed bank for the whole catalogue. It greedily reduced the missing votes, removed redundant choices and added controls while rivals survived. Commit 37004e56e froze the bank before [independent grading](grade276.py) in 07f54d45f. This is exhaustive classification of a familiar finite catalogue. None of the 2,850 sums is an external generalization test.

### Why three are necessary in this language

[The passive audit](wall276.json) checks every available direct log ratio and every within-height coherent sum and difference that keeps both ports nonzero throughout all input boxes. There are 1,768 admissible choices and 208 excluded choices. Cross-height interference can have a zero port at some gain and is excluded in the unbounded-gain model.

Mixture 1 + 3 versus single 3 admits a common clean answer on **every admissible passive choice** for the same range of differences between the rival log gains, from 0.159779918371 to 0.254519912759. This includes $\log(1.23)$. We used inward enclosures to show attainable overlap. Disjoint samples allow any selected passive settings to agree simultaneously. The interval is a certified subset of the ambiguity range.

If there are at most two active settings, take the single's answer on one and the mixture's on the other. The mixture can blame the first, the single the second. One bad raw log can generate either exceptional answer. For a latent contrast $x$ and desired forward and reversed differences $p,q$, take the stable detector bias $p-x$ and change one reversed log by $q+2x-p$. Free common offsets align the other raw logs. Three controls break this construction, since at least one must be clean in both explanations. A shared clean control requires a log gain difference of at most 0.048.

**Three is the minimum number of active settings** for guaranteed separation in this fixed, disjoint, two-height language. The minimum total number of settings remains open.

## The law behind the counts

For a given mixture and single, let $s(\theta)$ count the science settings whose possible answers are disjoint when $\theta=g_{\rm single}-g_{\rm mix}$. Define $d=\min_{\mathbb R}s(\theta)$ and $D=\min_{|\theta|\le0.048}s(\theta)$. Then the smallest number of forced disagreements after $k$ split controls is exactly

$$
d(k)=\min\{D,\ d+k\}.
$$

Inside the control interval, all controls can agree. Outside it, all $k$ must disagree. Taking the better of the two cases gives the formula, including when the free minimum lies inside. Every extra control buys one more unavoidable disagreement until the remaining ambiguity is intrinsic to the science settings and ordinary noise. To tolerate one bad setting in each explanation, require $d(k)\ge3$. No number of identical controls can repair $D<3$.

Normal input error is at most 0.000002 before gain. Each ordinary log can err by 0.012. Exchanging ports and halving the difference of the two measured contrasts leaves at most 0.024 log error, giving the joint 0.048 allowance. For two latent contrast intervals $[l_m,h_m]$ and $[l_s,h_s]$ already expanded for ordinary noise, the common-gain condition on a cross-height comparison is

$$
\theta\in[l_m-h_s,h_m-l_s].
$$

A within-height comparison tests whether this interval contains zero. The grader independently intersects subsets of intervals over the entire real line. No finite gain grid. It uses rational input corners, Arb logs rounded outward in $10^{-12}$ ticks and inward boxes for actual counterexamples. The [runtime decoder](attack276.py) searches directly for a gain compatible with each single after at most one exception. It never needs the actual gain or a label for the bad reading.

### Where calibration itself fails

A separate stress test allows a constant log gain ratio during the science measurements and a different one during calibration. Bound their difference by $r$ in each possible history. A control can then allow $|\theta|\le0.048+2r$. The **first possible loss of guaranteed separation** lies between $r=0.041910698584$ and $0.041910698586$. The upper endpoint corresponds to a factor of about 1.042801 or its reciprocal. This is a worst-case ambiguity threshold with drift included in the model. The deployed decoder tested above assumes stability.

The [shared record](witness276.json) at that endpoint is mixture 0 + 2 versus single 2. Their science log gains differ by 0.131821397172. Opposite calibration drifts shrink the difference to 0.048. The mixture blames setting 5, the single setting 8, counting from one. All other observations can be identical. The same replay constructs witnesses for all 14, 7 and 3 surviving alternatives in the shorter runs.

## What still cannot be observed

The data here are real signed wave values evaluated at complex coordinates. Flipping every sign at just one height preserves direct magnitudes, within-height interference and the calibration. Across the whole passive grammar the generic sign graph has two connected components of 26 samples. Even a perfect split control cannot recover relative sign. The selected bank has still more sign freedom. The next question is how to measure a relative sign without relying on the unknown amplitude ratio.

[Attack replay](attack276.json) preserved all 76 singles and rejected a single explanation for all 2,850 sums. It checked 55,594 input substitutions and 128,744 targeted log substitutions, plus erasures and extreme values. The distance argument covers arbitrary replacements. [Thirteen Lean lemmas](CompassGauge276.lean) check the algebra, distance law given its minima, drift bound and fault construction. [FormalGen](../precision_limits276/) checks two linked integer budget laws and four exact transfers. The numerical sweep, assumptions and completeness of the physical grammar remain separate from the kernel proofs. [Four OpenCode Go DeepSeek Flash reviews](delegate276.json) challenged the nullspace, shared faults, continuous nuisance interval and graph argument.

Ideal linear paths, shared pre-split input noise, no saturation and no unknown attenuation in the splitter are essential. Unknown relative splitter loss would itself become a new gain ambiguity. No inference here identifies both constituents, excludes an unseen single, or certifies an infinite automorphic spectrum.

## Replay

Use the [Study 275 environment](STUDY275.md) with Python 3.14, python-flint 0.9.0, NumPy 2.5.1, Pillow 13, Lean 4.35.0 and the Lab FormalGen package. Run from this folder with managed disk Scratch.

~~~
bash ../compass_cpu.sh verify276.py --check
bash ../compass_cpu.sh ../../../../../FORMALGEN/cli.py audit ../precision_limits276 --strict --verify-lean
bash ../compass_cpu.sh plot276.py --check
~~~

Carrier: catalytic_tape
Geometry: relative gain as the missing direction in a passive measurement kernel
Tape-native loop: route a borrowed input through two paths and retain its original word
Repro: bash ../compass_cpu.sh verify276.py --check
Hardware dependency: none
