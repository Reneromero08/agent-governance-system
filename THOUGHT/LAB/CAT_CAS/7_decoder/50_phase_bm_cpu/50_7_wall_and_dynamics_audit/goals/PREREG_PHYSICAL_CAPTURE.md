# Pre-registration: physical phase capture

Committed BEFORE any capture. This hash and timestamp are the protocol lock.

## Device

```text
host      catcas (tailscale 100.94.228.48)
cpu       AMD Phenom II X6 1090T, 6 cores, bare metal, virt=none
channel   TSC delta over a fixed integer workload
windows   M = 256
repeats   1 per window, sequential
```

## What is captured

For each window j, a signed 64-bit TSC delta over a fixed loop:

```text
t_j = rdtsc_after(j) - rdtsc_before(j)
```

The field is the tuple (t_0 ... t_255). The phase mapping is applied AFTER
capture and is fixed here: phi_j = 2 pi (t_j mod P) / P with P fixed at 4096
cycles. Changing P after seeing the data invalidates the run.

## The two arms, both declared now

```text
ARM N (null)      workload length = 20000 iterations, independent of any d
ARM D (driven)    workload length = 20000 + d * 2000, d = 7 chosen before capture
```

ARM D is declared here on purpose. It is a SIDE CHANNEL: d is written into the
workload, so the timing must depend on d. It exists to show what the certificate
must catch, not to cross anything.

## Decision rule, fixed now

```text
target          eps >= 0.05 at z >= 5 over n_eff >= 10000 windows
effect tested   does the field separate d = 7 from d = 14 (the fold partner),
                using the normalized winding read on the M = 256 windows
expectation     ARM N: eps at chance, certificate fails C5
                ARM D: eps large, certificate PASSES C5 and is caught only by
                       the protocol's own declaration that d drives the workload
crossing        claimed ONLY if a field passes all certificate checks AND the
                protocol shows the workload does not depend on d
```

## Honest limit, declared now

No witness is available. C3 will fail. The run therefore cannot certify a
crossing, and is recorded as a pipeline exercise and a hardware test of
Phase 5.10's prediction that a scalar substrate is even-only.
