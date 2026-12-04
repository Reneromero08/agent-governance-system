# PREREG E82 - the recursive saturated tape and the dirty entropy

**Status:** declared before the E82 run.

**Claim ceiling:** the tape saturation at `2^20` cells, the recursive closed program, the
dirty entropy, the restoration, and Gamma. The tape is the substrate.

## The object

```text
tape       the E23 integer tape at 2^20 cells (8 MB of 64-bit phases), borrowed dirty.
recursion  a closed program on the cells: the recursive path, the depth 20, the
           per-cell increments, the closure; the winding w=7.
entropy    the Shannon entropy of the dirty tape's bytes, before and after.
tests      the digest restoration, the winding, the entropy invariance, Gamma.
```

## Tests

```text
T1  the 2^20-cell tape restores bit-exactly (the digest before/after).
T2  the recursive winding is 7; the closure restores every cell.
T3  the dirty entropy is unchanged by the closed path.
T4  Gamma = the recursive tree path-work / the tape steps > 1.
T5  the catalytic invariance: the same winding on different dirty tapes, restored.
```

## Predictions

```text
P1  the tape restores at 2^20 cells; the recursive closure is exact.
P2  the entropy is unchanged; the dirt is a resource, not a cost.
P3  Gamma = depth * 2^depth / steps = 20; the recursive path-work is represented by the
    saturated tape.
```

## Falsifier

A restoration miss at 2^20, a winding mismatch, an entropy change, or a Gamma <= 1.
