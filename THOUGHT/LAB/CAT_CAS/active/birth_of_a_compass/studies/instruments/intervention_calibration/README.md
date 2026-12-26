# Can the Compass calibrate its own interventions?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 calibrate interventions on hidden primitive sums
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact synthetic measurements on primitive sums

**The Compass can recover a scrambled command table from the effects of
pairs of commands on copies of one unknown sum.** It needs a stable
command map, additive composition and faithful answers to two divisibility
questions. It can recover the whole table precisely when every coefficient
is reachable, assuming the first term is invertible modulo the chosen prime.

The Compass knows the operation law and the meaning of the two questions.
It receives no hidden equation, actuator parameters, fault labels or
examples of correctly executed commands in the local tests. It calibrates
a stipulated instrument. Its success does not establish that the instrument
acts on the intended object.

[Original protocol](PROTOCOL.md) · [Original results](results.json) ·
[Exploratory protocol](WALK.md) · [Exploratory results](walk.json) ·
[Lean](Calibration.lean) · [FormalGen receipt](verification.json)

## One counterexample explains the extra access

The hidden sum is $17+63=80$. The report says $17+5103=5120$.
Clipping each prime exponent at two gives $(17,63,20)$ for both rows.
A pulse adds a multiple of the first term to both the second term and
the total. Each bit says whether the changed second term or total is
divisible by 11. The Compass never sees the changed integers.

At 11 the reported sum predicts a second-term hit at coefficient 2.
The true sum needs coefficient 6. Consider a mislabelled instrument
that executes command $m$ as $m+4$ modulo 11, except that it sends 0
to 0 and 7 to 4. This permutation makes both single-pulse readings
agree with the honest reported world for every command. Appending a
zero pulse also preserves the illusion.

| Test of the second term | Honest reported world | Mislabelled hidden world |
| --- | --- | --- |
| Command 2 | $5103+2(17)=5137$, hit | $63+6(17)=165$, hit |
| Command 2 then 0 | $5137$, hit | $165$, hit |
| Command 1 then 1 | $5137$, hit | $63+10(17)=233$, miss |

Giving the controller arbitrary pairs changes the answer. It recovers
that **command 9** delivers coefficient 2. Now $63+2(17)=97$ misses, so
the controller can flag the report. This example is a single-prime
distinction. The formal statement concerns these two worlds and the
specified local queries. Other instruments may also distinguish them.

## Why the paired walk works

Write $F$ for the unknown command map. Let $r=-b/a$ modulo $p$.
On any copy of $a+b=c$, a second-term hit occurs at net coefficient
$r$. A total hit occurs at $r-1$. The difference is known even when
both locations are unknown.

Find a command $u$ that hits the second term. Find $z$ so the pair
$(u,z)$ does too. Then $F(z)=0$. Starting at command $x=z$, ask for
a total hit on $(x,y)$ and a second-term hit on $(y,x')$. These give

$$
F(x)+F(y)=r-1,\qquad F(y)+F(x')=r\pmod p.
$$

The shared command cancels. **$F(x')=F(x)+1$ modulo $p$.** The sequence
of labels now lists the commands for 0, 1, 2 and so on. The unknown sum
supplies a unit of measurement through its own addition rule. There is
no need to know which command, if any, was correctly labelled.

If every coefficient is reachable, each required search has a solution.
Conversely a complete sequence exhibits every coefficient. With $p$
labels and $p$ coefficients this means the map is a permutation.
The proof only needs coprimality of $p$ and $a$ and existence of a root.
It also applies to composite moduli under those conditions. The earlier
[prime result](../../inquiry/selective_resolution/Resolution.lean) supplies root
existence for unused primes.

## Frozen experiment

Commit `f1d0fb49` specified this experiment before the measurements in
`e8bed0e1`. The [previous intervention test](../coherent_substitution/README.md)
recorded 102 false alarms on 102 honest probes when every command slipped
by one. Here a command executes $F(m)=gm+d$ modulo $p$ in the affine
conditions. The healthy values are $g=1,d=0$.

* **Reference** uses two other hidden sums selected by public prime
  support. A prime dividing their second term or their total provides a
  known result at coefficient 0 or 1 respectively. Finding the two
  preimages calibrates any invertible affine map shared by the references
  and the target. The same occupied primes that failed to separate
  substitutions now serve as calibration points.
* **Local** uses only copies of the target. It finds $u$ for a second-term
  hit, $v$ for a total hit and $w$ for a second-term hit after $(w,0)$.
  Then $h=u-v=1/g$ and $j=u-w=d/g$. To deliver $t$ it sends $ht-j$.
  This adds the option to read the total and to append a real zero pulse.
  Both policies buy a fresh challenge after calibration.

For each of 32,000 presentations the controller chose three distinct
unused primes from the previous panel. Each job asks for delivery of
$t=-B/A$ computed from the report $(A,B,C)$. Any completed disagreement
flags the report. Acceptance requires three completed passes. The
remaining reports are unresolved. All three jobs are charged. There
are 3,200 false and 28,800 clean reports across 16 seeds on **six
repeated synthetic twin pairs**. The earlier exhaustive check showed
three primes suffice on these pairs. This guarantee is specific to that
panel and cohort. No method here reconstructs the original sum.

| Condition | Method | Correct deliveries / 96,000 | False reports flagged | Clean reports flagged | Reports unresolved | Mean pulses per job |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Slip on target only | Reference | 0 | 3,200 | 28,800 | 0 | 3.00 |
| Slip on target only | Local | 96,000 | 3,200 | 0 | 0 | 55.01 |
| Shared slip | Reference | 96,000 | 3,200 | 0 | 0 | 35.50 |
| Mixed affine | Reference | 96,000 | 3,200 | 0 | 0 | 23.27 |
| Mixed affine | Local | 96,000 | 3,200 | 0 | 0 | 42.15 |
| Stuck | Local | 0 | 0 | 0 | 32,000 | 32.54 |
| Cycle fixing 0 and 1 | Local | 88 | 3,200 | 28,800 | 0 | 23.58 |

In the mixed case both correcting policies identified the 23,892
unmodified and 72,108 altered command maps without error. The gate that
checked only zero falsely trusted 23,981 jobs. The two-point gate had no
such errors but left 29,821 reports unresolved. On the original 102
clean probes Local eliminated every false alarm for either slip. The
reference correction eliminated all alarms for a shared slip and kept
all 102 when the slip occurred only on target.

The enumeration covered 46,325 combinations of gain, offset, true
root and requested coefficient per policy over primes through 13.
Reference and Local each corrected all 42,294 invertible combinations
and abstained on all 4,031 stuck cases.

## Exploratory follow-up

After seeing the nonlinear failure, commit `21f8b1c3` specified the
[paired walk](walk.py). It permits any two commands followed by either
bit. This is a stronger interface. It recovers a full inverse at every
job and abstains if any label is missing. It uses affine spacing only
to guess which command to try first. Every guess requires a measurement.

| Condition | Exact tables / 96,000 | Correct deliveries | False reports flagged | Clean reports flagged | Reports unresolved | Mean pulses per job |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Identity | 96,000 | 96,000 | 3,200 | 0 | 0 | 131.67 |
| Slip on target only | 96,000 | 96,000 | 3,200 | 0 | 0 | 210.27 |
| Mixed affine | 96,000 | 96,000 | 3,200 | 0 | 0 | 175.24 |
| Cycle fixing 0 and 1 | 96,000 | 96,000 | 3,200 | 0 | 0 | 1,516.36 |
| Fresh random shuffle | 96,000 | 96,000 | 3,200 | 0 | 0 | 2,549.92 |
| Two labels merged | 0 | 0 | 0 | 0 | 32,000 | 71.61 |
| Forged feedback | 0 | 0 | 3,200 | 0 | 0 | 131.67 |
| Act on substitute | 96,000 | 96,000 | 0 | 0 | 0 | 129.98 |

The exhaustive follow-up varied the hidden root for every map on 2,
3 and 5 labels and every permutation on 7 labels. It recovered all
35,902 invertible instances and abstained on the other 15,092.

The cost can be high. In the random condition the controller used
244,791,888 pulses and 123,246,124 bits, with a maximum of 5,845 pulses
in a single job. The search cap per job is $4p^2-p+1$ pulses. Prices
are stipulated at four credits per pulse and one initial ordinary
credit per report. Repeated simulations are charged in full. There
is no claim of cost optimality.

### What trust still requires

* **Forged feedback** executes every pulse one step off and simulates
  the truthful responses to the requested pulses on the actual sum.
  The Compass gets every verdict right and every command wrong.
* **Act on substitute** executes commands perfectly on the reported
  equation. Every physical command table is correct. All 3,200 false
  reports are accepted.

Every purchased response in each control matched its honest
counterfactual. Deciding whether the response reflects actual delivery,
and whether the intended preparation was reached, requires evidence
outside such an identical transcript. A correct verdict alone tests
neither. The simulations also assume fresh copies, stable command effects
within a job, additive composition and exact binary sensors. They make
no claim about the behavior of physical equipment.

## Verification and reproduction

[FormalGen](verify.py) checks Lean 4.35.0 and audits the axiom dependencies
of 14 declarations. The main ones are `localCorrection`, `successor`,
`walkInverse` and `traceIffCovers`. The last theorem characterizes existence
of a full sequence of valid hits. The aliases prove the loss of information
in the restricted interfaces. These arithmetic proofs are separate from
the Python controllers, the empirical counts and the pricing model.

From this directory with the Lab's managed disk-backed Scratch environment,
Python 3.14, NumPy, SciPy, FormalGen and Lean 4.35.0, run

```sh
python3 -B experiment.py --check
python3 -B walk_test.py --check
python3 -B verify.py --check
python3 -B test_calibration.py -v
```

[Controller](calibrate.py) · [Instrument](instrument.py) ·
[Frozen replay](experiment.py) · [Paired replay](walk_test.py) ·
[Independent checks](test_calibration.py)

Both evaluations borrow and restore the same 320 tape blocks. The
controller receives only the chosen prime, the requested coefficient
and its responses. Replay consumes the paid transcript in order.
The frozen source manifest uses relative paths. The follow-up pins
that manifest via the original results and verifies its hashes.

carrier: catalytic_tape
geometry: primitive sums under modular shears and composition
tape-native loop: borrow, disturb, extract, restore, calibrate, challenge, replay
repro: python3 -B experiment.py --check
hardware dependency: none
