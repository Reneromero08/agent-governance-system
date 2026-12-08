# E111 - the Griffiths-Niu semiclassical QFT

**Prereg:** `goals/PREREG_E111_SEMICLASSICAL_QFT.md`
**Code:** `experiments/E111_semiclassical_qft.py`
**Run:** `experiments/E111_run.txt`
**Data:** `experiments/E111_semiclassical_qft.json`

**Frame:** bridge. The work register is `2^(w+1)`; no `r` and no `c` are supplied.

---

**Correction (E116).** The failures below are two implementation bugs, not a circuit-family
wall: the control qubit was not reset to |0> after each measurement, and the H after the
reset had the wrong sign. The corrected circuit matches qpe_distribution (TV
0.0014-0.0221) and recovers r=970154, 356932 from the coherent |1> source with no r.
See REPORT_E116_SEMICLASSICAL_NO_R.md. The "circuit family is wrong" and "the r-circularity
is not broken" conclusions below are withdrawn.

## 1. The run

```text
validate N=15 w=4 t=6 TV=0.0060
validate N=21 w=5 t=7 TV=0.5916
validate N=33 w=6 t=8 TV=0.7276

source w=21 N=1546459 a=5 r=128640  t=42 map=None factor=[] tape=True state=2^22 fit=False 4.5s
source w=22 N=2415089 a=3 r=1205970 t=44 map=None factor=[] tape=True state=2^23 fit=False 9.5s
```

Checks 2/5. C4, C5 pass: the tape bits read and restore; the state exceeds the 2^20
tape at w=21,22. C1, C2, C3 fail: the sampled distribution matches only N=15; the
w=21,22 source does not recover the order; the factor is empty.

## 2. What it means

The implemented convention (`k=0..t-1`, power `2^(t-1-k)`, lower-bit correction) matched
`qpe_distribution` at N=15 (TV 0.006) but not at N=21 (0.59) or N=33 (0.73). A brute
force of the order/power/correction variants at N=21,33 gives best TV 0.37-0.49, so the
circuit family is wrong, not just the parameters. The N=15 match was a coincidence.

The w=21-22 source uses the same circuit, so `map=None` is expected. The tape restore
and the state-size result stand: at w=21,22 the state is 2^22,2^23 (64,128 MB), 4-8x
the 2^20 tape.

## 3. The wall

```text
1  the semiclassical QFT circuit is not implemented correctly; the exact distribution
   is not reproduced beyond N=15.
2  the r>1e5 source is not recovered by this circuit.
3  the tape restores; the state 2^(w+1) exceeds the tape at w=21,22.
```

The full source without `r` remains unachieved. The r-circularity is not broken. No
jackpot.
