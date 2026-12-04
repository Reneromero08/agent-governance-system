# PREREG E124 - the physical S3 chiral PDN reconciliation

**Status:** declared before the formal E124 run.

**Frame:** readout, OFF-FRAME. Verifies the existing physical run and corrects the S3
audit.

**Claim ceiling:** the native PDN run exists and was executed on this host; the public
modes are at chance, the hidden pre-projection control is 1.000, and the fold magnitude
is exact 1.000. The E121 "unlaunched" label is corrected. No claim of a crossing.

## The object

```text
chiral_pdn_native_result.json      public/hidden timing AUC
chiral_pdn_candidate_search_result.json  fold + one-bit search
chiral_pdn_microstep_result.json   fractional microstep ramp
host: Ryzen 9 5900X, sender CPU 4, receiver CPU 5, 144 s, no privileged writes.
```

## Tests

```text
T1  every public mode is at chance (AUC <= null95).
T2  every hidden pre-projection control is live (AUC = 1.000).
T3  every fold magnitude is exact (1.000).
T4  every cell is pinned (sender and receiver pin flags true).
T5  the audit correction is recorded: the native run is launched, not unlaunched.
```
