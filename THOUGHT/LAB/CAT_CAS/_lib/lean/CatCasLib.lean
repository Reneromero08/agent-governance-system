-- SPDX-License-Identifier: Apache-2.0
/-!
# CAT_CAS shared zero-Mathlib Lean 4 library

Root module for the shared CAT_CAS algebra library. It re-exports exactly three
zero-Mathlib modules:

  * `CommRing` : commutative ring primitives.
  * `Ring`     : non-commutative rings and associative K-algebras.
  * `Mat`      : matrices, cut subalgebras, truncation, and Jordan shift.

## Two preserved `CRing` classes

This library intentionally keeps two distinct and incompatible classes named
`CRing`. They live in different namespaces and must never be merged:

  * `CatalyticT1.CRing` (defined in `CommRing`) is the commutative ring class
    used by the register-program proofs that are transcribed verbatim from
    A. S. Donahue's `Catalytic.CommRing` (catalytic-register-frontiers v1.1.0).
    Keep those proofs and definitions faithful to the source.

  * `CatalyticNC.CRing` (defined in `Ring`) is the commutative scalar and
    coefficient ring class used by the non-commutative matrix and star-algebra
    development. `CatalyticNC.NRing` and `CatalyticNC.KAlg` build on it, and
    `Mat` uses it for matrix entries.

Downstream stages must `open` exactly one of these namespaces, or neither, and
must qualify `CRing` when both modules are in scope. Do not open `CatalyticT1`
and `CatalyticNC` together: an unqualified `CRing` is then ambiguous.

## Axiom policy

The consolidated module inventory and extraction rationale live in
`control/LEAN_COMMON_AUDIT.json`. Every exported theorem must depend only on
subsets of `{propext, Classical.choice, Quot.sound}`. Per-stage
`AxiomAudit.lean` stubs are rendered with `audit_generator.py` instead of being
hand-maintained.
-/

import CommRing
import Ring
import Mat
