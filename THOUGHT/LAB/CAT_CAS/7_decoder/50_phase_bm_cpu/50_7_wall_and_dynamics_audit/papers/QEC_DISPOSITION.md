# FORMULA / QEC line: disposition

Goal item 4c. The line is neither submitted nor retired, and leaving it that way is how a
record accumulates claims that nobody has decided about. This note decides.

## What the line is

A single functional form, `R = (E / grad_S) * sigma^Df`, tested against known suppression
laws in several domains. The QEC track is the most developed: nine sweep versions against
Stim/PyMatching surface-code data, `d = 3..11`, DEPOL and MEAS noise, up to `10^5` shots.

## What it established

```text
Df = t (correctable errors), not Df = d (code distance)
   this moved alpha from 0.66 to 0.82 and R2 from 0.72 to 0.94; it is the one
   non-obvious correspondence the line found

the empirical predictor fits the SHAPE
   DEPOL alpha 0.780, bootstrapped 95% CI [0.58, 0.86], R2 0.885 pooled

the closed form does not
   sigma = sqrt(p_th / p) gives alpha 1.01 but R2 0.46; seven candidate closed
   forms were investigated and none beats the empirical calibration out of sample

nine claims were falsified inside the line
   including Df = d, sigma = p_th/p, sigma = I(S:F), and fractal decay in sigma
```

## Why it is not being submitted

```text
1  the object is bespoke. R = (E/grad_S) sigma^Df is not a known object outside this
   corpus, and a referee in QEC has no stake in whether it fits.
2  the central quantity is unresolved. The paper would have to report either a shape
   match with the wrong exponent (alpha 0.78, CI excluding 1) or a scale match with
   the wrong shape (alpha 1.01, R2 0.46). Neither is a result.
3  the positive content is already covered. Df = t is a re-description of the known
   suppression law; it does not predict anything the standard law does not.
4  the two deliverables that ARE being submitted do not need it. The methods paper's
   taxonomy and the negative paper's dynamics stand without the formula.
```

## What would revive it

```text
a closed form that achieves both alpha ~ 1 and R2 > 0.9 out of sample. That is one
specific open problem, stated in chronoflux/CLOSED_FORM_SIGMA_REPORT.md, and it is
not solved.

or an external collaborator with a stake in the functional form, which is not
something this record can manufacture.
```

## Disposition

**Retired from the submission path. Archived with the record.**

The sweeps, the falsification list and the DEM partition computation remain in
`FORMULA/v4/qec_precision_sweep/` and are citable as an internal result: nine versions of a
single-domain precision test in which the practitioner falsified nine of his own claims.
That is the same asset the methods paper is built on, and it is honest to say so rather
than to present the formula as a result.

**Not retired from the record.** Nothing is deleted. If a closed form appears, the line
resumes from the nine sweeps rather than from scratch.

## One thing worth carrying forward

The DEM partition computation is the only part of the line that produces a number not
available from the standard law:

```text
detector error model for d=7: 6,025 mechanisms
   Omega_1 192, Omega_2 1,902, Omega_3 1,291, Omega_4 2,640
partition function correlates with the empirical sigma at r = 0.89
```

That is a real computation of a real code's error combinatorics. If the line is ever
revived, that is the thread to pull, not the formula.
