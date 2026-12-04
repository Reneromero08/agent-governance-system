# PREREG E158 - the fixed-budget random-base phase-source probe

**Status:** declared before the first E158 run. E157 showed the phase source needs at
least `r` control/sample states. E158 asks the next question: can a fixed-budget public
preparation, the E85 recursive power state or sampled Kitaev rungs, supply the phase
source for a random 2048-bit base without the `2^2048` eigenstate?

**Frame:** bridge. It carries the small-order control, the random-base fixed-budget
family `T=18/20/22`, and the Kitaev phase-oracle control.
**Carrier:** catalytic_tape
**Geometry:** the fixed-budget public state and the random-base null
**Repro:** python3 experiments/E158_fixed_budget_phase_source.py
**Hardware dependency:** none

**Hypothesis:** the E85 recursive power state with `T=18/20/22` covers only `2^T`
powers of a random 2048-bit orbit whose order divides `lambda` of 2038 bits. The FFT
has no order peak and the blind recovery fails. The E156 full-orbit control (r=1024)
passes, and a Kitaev rung control with the true phase `c/r` passes only because the
phase is supplied. The fixed budget cannot prepare the `2^2038` phase source.

**Predicted outcome:** the random-base E85 state fails at T=18,20,22; the E156 control
passes; the Kitaev control with `c=3` and `T=22` recovers r=1024; the random-base
Kitaev budget T=22 is 22 bits of a 2038-bit phase source. This is a negative: the
`2^2048` phase source is not prepared by the fixed-budget public state.

## The object

```text
N:          2048-bit semiprime (the E156 instance), lambda 2038 bits
small:      public base a with exact order r=1024; E156 full orbit M=2r
random:     public base a=2; order divides lambda ~ 2^2038
E85 state:  1/sqrt(2^T) sum_x |x>|a^x mod N>, T=18,20,22
blind:      limit_denominator(2^T), minimal-order reduction
Kitaev:     sampled rungs with the true phase c/r, c=3, T=22; phase-oracle control
null:       the random-base fixed budget 2^22 vs the 2038-bit phase source
```

## Tests

```text
T1  N is 2048 bits and p, q are prime.
T2  the small-order base has exact order r=1024.
T3  the E156 full-orbit M=2r passes with the blind bound.
T4  the Kitaev phase-oracle control c=3, T=22 recovers r=1024.
T5  the random-base E85 state has 2^T amplitudes for T=18,20,22.
T6  the random-base E85 blind recovery fails for all three T.
T7  the fixed budget 2^22 is far below lambda ~ 2^2038.
T8  the Kitaev T=22 budget is 22 of 2038 phase bits; no public phase source.
T9  the E156 control passes while the random-base fixed-budget probe fails.
T10 no general RSA or poly(log N) claim.
```

## Kill controls

The E156 full orbit is the positive control; the Kitaev `c/r` control separates the
rung method from the phase source; the random-base E85 state is the public preparation
null. A pass means the fixed-budget public state does not supply the random-base phase
source. It does not break a random RSA instance.
