# E116 - the semiclassical Griffiths-Niu QFT from |1>, no r

**Prereg:** `goals/PREREG_E116_SEMICLASSICAL_NO_R.md`
**Code:** `experiments/E116_semiclassical_no_r.py`
**Run:** `experiments/E116_run.txt`
**Data:** `experiments/E116_semiclassical_no_r.json`

**Frame:** bridge. CONSTRUCTION: N, a, w, t=2w, the semiclassical QFT, the E23 tape.
No orbit length r, no eigenphase c.
**Verification:** the distribution vs `qpe_distribution`, the order, pow, the factor,
the tape digest, the state 2^(w+1), the r>1e5 cases.

---

## 1. The two bugs that made E111 fail

```text
1  the control qubit was not reset to |0> after each measurement. The next step uses a
   fresh ancilla; keeping the collapsed |1> state applies H|1> = (|0>-|1>)/sqrt2, which
   flips the sign of the phase kickback. Fix: after the collapse, move the kept work
   state to the control-0 block and zero the control-1 block.
2  the H after the reset had the wrong sign (high = -work/sqrt2 instead of +work/sqrt2).
   Fix: low = high = work/sqrt2.
```

With both fixed, the exact path enumeration matches the per-c exact QFT at TV 0.00000
for t=3,4,6 and c=1,2. The validated convention:

```text
q=0..t-1; power 2^(t-1-q); feedback -pi sum_{q'<q} b_q' 2^-(q-q');
H; U; feedback; H; measure; reset the control to |0>; bit q at position q.
```

## 2. The run

```text
validate N=15 a=2 w=4 t=8  TV=0.0014  0.2s
validate N=21 a=2 w=5 t=10 TV=0.0162  0.5s
validate N=33 a=2 w=6 t=12 TV=0.0221  1.3s

source w=21 N=1943233 a=5 r=970154  t=42 M=4 hit=[0,1,2,3] factor=[1019,1907] tape=True state=2^22 fit=False 26.1s
source w=22 N=3573103 a=2 r=356932  t=44 M=4 hit=[0,1,2,3] factor=[1811,1973] tape=True state=2^23 fit=False 54.0s
```

Checks 5/5:

```text
PASS C1 the |1> source matches qpe_distribution (TV<0.05)
PASS C2 the source recovers r>1e5 at w=21,22 without r
PASS C3 pow(a,r,N)=1 and the factor follows
PASS C4 the tape bits read and restore
PASS C5 the state 2^(w+1) exceeds the 2^20 tape at w=21,22
```

## 3. What it means

The coherent `|1>` source is a superposition of all eigenstates. The semiclassical
circuit measures intermediate bits and resets the control; the work register carries
the post-measurement state. The result is exact: the circuit is a sequential rewriting
of the full QPE, and the measurement/reset is a CPTP map, not an approximation. The
source needs neither the orbit length `r` nor the eigenstate `|u_c>` nor the phase `c`.

This breaks the r-circularity of the phase source. E109 needed the QFT size `r` to
prepare `|u_c>`; E107/E108 needed the orbit; E111-E114 failed on the two bugs above.
E116 recovers `r=970154` and `r=356932` from `|1>` with no `r` supplied.

The wall is now the state size. The work register is `w` bits, so the state is
`2^(w+1) = 2N` complex amplitudes:

```text
w=21,22      2^22,2^23 amplitudes  = 64,128 MB  vs the 2^20-cell (8 MB) tape: 4-8x
N=2048 bits  2^2049 amplitudes     = 2^2029 times the tape
```

The algorithm is `O(N log N)` time and `O(N)` memory, so it does not beat E102's `O(N)`
order search. It is a working r-free phase source, not a poly(log N) factoring
algorithm. The next target is a compressed representation of the work state. The work
state after `q` steps is a superposition over the orbit-index interval `j in [0, 2^q)`
with phases; that interval/product structure is the only remaining handle.

## 4. Corrections to the record

- E111: the three failures are the two implementation bugs above, not a circuit-family
  wall. The report is amended in place.
- E113: the dyadic p0 values were computed on the buggy circuit; the "circuit family is
  wrong" verdict is withdrawn.
- E114: the rank measured is the work-register marginal after one control bit, not the
  sequential circuit's state. The "needs r" obstruction is withdrawn. The wall is the
  state size.
- E115 (gate-order search) is an unrun draft, superseded by E116; it is not counted.

## 5. The wall

```text
1  the phase source is r-free: |1> + the sequential QFT recovers r>1e5.
2  the state is 2N, not poly(log N); the tape holds 2^20 cells.
3  the next question is whether the orbit-index interval structure compresses the
   work state to poly(w); nothing in this run claims it does.
```

No jackpot: no general poly(log N) order-finding, no RSA break. The r-circularity of
the phase source is broken; the memory wall is the open problem.
