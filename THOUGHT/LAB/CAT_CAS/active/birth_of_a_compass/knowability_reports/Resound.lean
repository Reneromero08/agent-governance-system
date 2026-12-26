-- Exact conditional statements. No assumption that native rounded shears
-- are homogeneous or that the finite perturbation equals its derivative.
set_option autoImplicit false
namespace Resound
universe u
variable {T : Type u}

theorem composeScale (scale f g : T → T)
    (left : ∀ x, f (scale x) = scale (f x))
    (right : ∀ x, g (scale x) = scale (g x)) (x : T) :
    g (f (scale x)) = scale (g (f x)) := by rw [left, right]

theorem additiveShear (s a b m : Int) :
    s * b + (s * a) * m = s * (b + a * m) := by
  rw [Int.mul_add, Int.mul_assoc]

theorem propagated (e localErr bound gain : Nat) (h : e ≤ bound) :
    gain * e + localErr ≤ gain * bound + localErr :=
  Nat.add_le_add_right (Nat.mul_le_mul_left gain h) localErr

theorem ambiguousOneTick (q : Nat → Nat) (a b : Nat)
    (same : q a = q b) (different : q (2*a) ≠ q (2*b)) :
    ¬ ∃ f : Nat → Nat, ∀ x, f (q x) = q (2*x) := by
  intro ⟨f,h⟩
  exact different ((h a).symm.trans ((congrArg f same).trans (h b)))

theorem exampleFloor :
    (0 : Nat) / 2 = 1 / 2 ∧ (2 * 0 : Nat) / 2 ≠ (2 * 1 : Nat) / 2 := by decide

theorem forwardCheck (a b undo : T → T) (native : ∀ x, undo (b x) = x)
    (back : ∀ x, b (undo x) = x) (x : T) :
    a x = b x ↔ undo (a x) = x := by
  constructor
  · intro h
    rw [h,native]
  · intro h
    exact (back (a x)).symm.trans (congrArg b h)

end Resound
