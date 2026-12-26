-- Post-score checks on support, displacement and the two-sided intervention.
set_option autoImplicit false
namespace RebidLimits
universe u
variable {T : Type u}

-- The attempted original q is decoded by C from X. Its paid reply is Y.
-- Recycling Y as a query preserves exactly the old hit/miss distinction.
theorem recycledInverse (c inv : T → T) (undo : ∀ x, c (inv x) = x)
    (x y : T) : inv y = inv x ↔ y = x := by
  constructor
  · intro eq
    exact (undo y).symm.trans ((congrArg c eq).trans (undo x))
  · intro eq
    exact congrArg inv eq

-- Counting only recoveries ignores the lost new cases.
theorem ceiling (r d goodRetry goodNew n k : Nat)
    (distinct : r ≤ goodRetry) (quota : r ≤ k)
    (kept : goodNew ≤ n - k + d) (legal : k ≤ n) :
    (r : Int) - d ≤ min (goodRetry : Int) ((n : Int) - goodNew) := by
  omega

theorem sufficientSwap (r bad : Nat) :
    min r bad ≤ r ∧ min r bad ≤ bad := by omega

theorem counts :
    (1527 : Int) - 867 = 660 ∧
    ((1527 : Int) - 1392) + (1494 - 867) = 762 ∧
    (1527 : Int) - 867 < 1550 - 884 := by decide
end RebidLimits
