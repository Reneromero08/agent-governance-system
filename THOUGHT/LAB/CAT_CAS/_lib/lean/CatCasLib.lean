-- SPDX-License-Identifier: Apache-2.0
/-!
# CAT_CAS shared zero-Mathlib Lean 4 library

Root module for the shared CAT_CAS algebra library. It re-exports the
canonical zero-Mathlib modules:

  * `CommRing` : commutative ring primitives.
  * `Ring`     : non-commutative rings and associative K-algebras.
  * `Mat`      : matrices, cut subalgebras, truncation, and Jordan shift.

The consolidated module inventory and extraction rationale live in
`control/LEAN_COMMON_AUDIT.json`. Every exported theorem must depend only on
subsets of `{propext, Classical.choice, Quot.sound}`. Per-stage
`AxiomAudit.lean` stubs are rendered with `audit_generator.py` instead of being
hand-maintained.
-/

import CommRing
import Ring
import Mat
