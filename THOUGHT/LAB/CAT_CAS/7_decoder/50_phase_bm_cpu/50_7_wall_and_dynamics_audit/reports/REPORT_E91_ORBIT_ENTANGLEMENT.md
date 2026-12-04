# E91 - the Shor orbit state entanglement scaling

**Prereg:** `goals/PREREG_E91_ORBIT_ENTANGLEMENT.md`
**Code:** `experiments/E91_orbit_entanglement.py`
**Verifier:** `experiments/verify_e91.py`
**Run:** `experiments/E91_run.txt`
**Data:** `experiments/E91_orbit_entanglement.json`
**Replay:** `experiments/E91_verify.json`

**Frame:** readout, OFF-FRAME. This measures the Schmidt spectrum of a resolved state;
it is a wall measurement, not a forward bridge.

---

## 1. The object

```text
|psi> = (1/sqrt Q) sum_{j=0}^{Q-1} |j>_T |a^j mod N>_n,   Q = 2^T, T = 2n.
```

The coefficient matrix is `M[j, y] = 1/sqrt Q` when `y = a^j mod N`. Across the
exponent/work cut its rank is the number of distinct orbit elements, `r`, and its
entropy is `log2 r`. Across a cut that leaves the low `m` work bits on the right, the
reduced state is diagonal and its entropy is the Shannon entropy of the orbit projected
onto those bits.

`n = 10..16`; `N` is a semiprime with a large `lcm(p-1,q-1)/N`; `a` has maximal order.

## 2. The run

```text
  n       N       r    r/N  log2 r   S_mid rank_mid   S_exp rank_exp
 10     899     420  0.467   8.714   4.998       32   8.714      420
 11    1739     828  0.476   9.693   4.998       32   9.693      828
 12    3953    1914  0.484  10.902   5.988       64  10.902     1914
 13    7169    3498  0.488  11.772   5.994       64  11.772     3498
 14   14803    7280  0.492  12.830   6.993      128  12.830     7280
 15   32639   16128  0.494  13.977   6.996      128  13.977    16128
 16   64507   32000  0.496  14.966   7.997      256  14.966    32000

slope log2 r vs n          1.0446
slope S_mid vs n           0.5000
```

The `n=16` curve (`m` = low work bits on the right; the cut is after `n-m` work qubits):

```text
  m= 0  S=  0.000  rank=     1  2^S=      1.00
  m= 1  S=  1.000  rank=     2  2^S=      2.00
  m= 2  S=  2.000  rank=     4  2^S=      4.00
  m= 3  S=  3.000  rank=     8  2^S=      8.00
  m= 4  S=  4.000  rank=    16  2^S=     16.00
  m= 5  S=  5.000  rank=    32  2^S=     31.99
  m= 6  S=  5.999  rank=    64  2^S=     63.96
  m= 7  S=  6.999  rank=   128  2^S=    127.87
  m= 8  S=  7.997  rank=   256  2^S=    255.52
  m= 9  S=  8.995  rank=   512  2^S=    510.07
  m=10  S=  9.989  rank=  1024  2^S=   1016.02
  m=11  S= 10.977  rank=  2048  2^S=   2016.29
  m=12  S= 11.953  rank=  4095  2^S=   3963.88
  m=13  S= 12.899  rank=  8160  2^S=   7638.16
  m=14  S= 13.767  rank= 15233  2^S=  13936.56
  m=15  S= 14.474  rank= 24128  2^S=  22753.24
  m=16  S= 14.966  rank= 32000  2^S=  32000.00
```

Checks 8/8; independent replay 10/10.

## 3. What it establishes

```text
1  the exponent/work cut has Schmidt rank r and entropy log2 r; r/N >= 0.45 at every n.
2  the middle cut has entropy n/2 and rank 2^(n/2); the slope is 0.5000.
3  the suffix cuts are volume-law: S(m) = m within 0.1 bits for 2 <= m <= n-4, then
   saturate at log2 r.
4  log2 r grows with slope 1.0446, so the exponent/work bond dimension grows as
   2^(1.04 n) ~ 2^n.
```

The bond dimension is exponential at every cut. Across the exponent/work cut it is
`r ~ 2^(n-1)`; across the middle work cut it is `2^(n/2)`. Any exact MPS representation
with the exponent/work cut needs bond dimension at least `r`; the QFT on the exponent
register is local to one side and does not reduce the rank.

## 4. What it does not establish

This rules out exact MPS / area-law state compression below `r` at these cuts. It does
not rule out every classical algorithm; a classical algorithm that never represents the
state is not touched by this measurement. The phase-source question remains: can the
eigenphase be computed without the state? E90's orbit-MSB control says no for the
obvious orbit-derived stream; E91 says no for state compression. The general classical
question is open.

## 5. The move

The phase source is moved to the n+1-qubit Kitaev path, specified in
`goals/PHASE_SOURCE_NPLUS1.md`:

```text
coherent qubits   n+1 = 2049 at n=2048
measurements      T = 4096 ancilla readouts
gates             O(T n^2) = O(n^3)
state             2^2049 amplitudes; the tape is 2^20, a gap of 2^2029
hardware          absent; the survey finds no quantum device
```

The E90 post-processing is ready at full scale; the missing object is the device. The
next phase-source action is a quantum backend with 2049 coherent logical qubits, not
another tape experiment.
