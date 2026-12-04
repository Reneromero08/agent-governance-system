# PREREG E152 - the Wine half-carrier on a live port

**Status:** declared before the formal E152 verifier run. The hardware data are the Wine
even and half runs (`results_even_wine`, `results_half_wine`).

**Frame:** readout, OFF-FRAME. A physical carrier test on the live Wine port.

**Hypothesis:** the Wine Windows binary is live for the even hidden control (0.911/0.928),
unlike the Linux port (E140 dead). If the half-frequency carrier is a live encoding, its
hidden control should also be live under Wine; the E139 "half carrier not live" reading
was a Linux-port artifact, not a carrier result.

**Predicted outcome:** the Wine half hidden control is live (>= 0.8), the half candidate
hidden gate is live, but the public half and the half candidate search stay at chance.
The half carrier is a live encoding; the public tape still carries no orientation. The
exact order route remains the QPE.

## The object

```text
source: chiral_pdn_half.rs -> Windows .exe (Docker/mingw), run under Wine
even Wine:  results_even_wine (hidden 0.911/0.928, public 0.596/0.613)
half Wine:  results_half_wine (public_half, hidden_half, candidate_search_half)
Linux:      E140 even hidden 0.592/0.627 (dead port)
exact:      toy base 3 mod 256, r=64; pow and minimality
```

## Tests

```text
T1  the Wine even hidden control is live (both n=8 and n=10 >= 0.8).
T2  the Wine half hidden control is live (>= 0.8).
T3  the Wine half public is at chance (<= 0.65).
T4  the Wine half candidate search is at chance (<= 0.65).
T5  the Wine half candidate hidden gate is live (>= 0.8).
T6  the exact toy order check passes; the half carrier is not an order.
```
