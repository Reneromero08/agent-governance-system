# E215 - the 45-qubit QPE on the catalytic tape

**Prereg:** `goals/PREREG_E215_QPE_TAPE.md`
**Code:** `experiments/E215_qpe_tape.py`,
`experiments/hw/E216_tape_nested.c`
**Run:** `experiments/E215_run.txt`
**Data:** `experiments/E215_qpe_tape.json`
**Raw captures:** `experiments/E215_42q.txt`, `E215_39q.txt`, `E215_45q.txt`

**Frame:** bridge

**Carrier:** catalytic_tape
**Hardware dependency:** none for the tape run; the RSA-2048 general break needs the
fault-tolerant 4098-logical / 6-20M-physical machine.

---

## 1. Why this run exists

E214 reached 39 qubits with the sparse grouped FFT. E215 pushes the tape ladder: the 42-qubit
double state, the 39-qubit tape validation, and the 45-qubit nested six-step FFT on two tape
files.

## 2. The measurement

```text
case  N       qubits  r   success      gates  dense       RSS       tape
42q   16383   42      14  0.999998509   5894   64 TiB      9.00 GiB  0.00 GiB
39q   8191    39      13  0.999998539   4745   8192 GiB    1.38 GiB  1.00 GiB
45q   32767   45      15  0.999998398   7215   524288 GiB  21.10 GiB 16.00 GiB
```

The 45-qubit run is the nested six-step FFT on two tape files: the full `Q=2^30` complex64
array on the external SSD, one `2^15` row in cache, a blocked transpose, and the power
spectrum in RAM. The tape is 16.0 GiB; the free space is restored `168.56 -> 168.56 GiB`.
The 21.10 GiB peak RSS includes the resident tape pages; the anonymous register is about
6.5 GiB.

## 3. What it costs

The 45-qubit six-step took 77 minutes and 21.1 GiB of peak RSS for 16 GiB of tape. The
39-qubit validation took 27 seconds and 1.38 GiB. The I/O is the bottleneck: the six-step
makes three passes over the tape per group, and the 45-qubit state is 15 groups. The 42-qubit
double run is 413 seconds in 9.00 GiB of RAM.

The 45-qubit result is correct, and the tape restoration is clean. It is not the efficient
ladder. The 48-qubit packed tape was cancelled as redundant; the Griffiths-Niu C readout
(E219) reaches 84 qubits in 12 GiB and minutes.

## 4. What it means

The tape expands the classical memory and restores it. The six-step tape is the right method
for the dense 2^(3n) state and the wrong method above 45 qubits. The sequential Griffiths-Niu
readout removes the 2^(2n) control FFT; the 2-array complex64 form puts 90 qubits in RAM and
96 qubits on the 169 GB tape. The 45-qubit tape is the last six-step data point; the next
ladder is the readout.

Verdict: `QPE_45Q_TAPE_RESTORED`.

## 5. Checks

```text
PASS  7/7
```

The checks cover the 42q/39q/45q orders, the success, the 16.0 GiB tape, the free-space
restore, the 21.1 GiB RSS bound, the gate and qubit counts, and the no-jackpot clause.

## Next step

The Griffiths-Niu C/OpenMP readout at 84 qubits (E219), then the 2-array complex64 90-qubit
form and the 96-qubit tape form.

```text
carrier: software_orbit
geometry: the Griffiths-Niu work register v in C^N; the 2-array complex64 90q; the 96q tape
tape-native loop: (N,a,t,S) -> v in C^N -> permutation/measurement -> k -> CF -> r
repro: python3 experiments/E219_qpe_c.py
hardware dependency: none for 84q; the 90q is 16 GiB; the 4098-logical general break is quantum
```

No jackpot.
