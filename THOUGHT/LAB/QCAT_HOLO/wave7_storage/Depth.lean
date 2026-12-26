import Std

/- A bound on replica benefits in a separable, independent half-loss model.
   All values and any shadow price have been scaled to natural numbers.
   This does not assume a continuous relaxation is physically realizable. -/
namespace Storage

def reward (weight : Nat) (copies : Nat) : Nat :=
  weight * (16 - 16 / (2 ^ copies))

theorem marginals (w : Nat) :
    reward w 2 = reward w 1 + 4 * w ∧
    reward w 3 = reward w 2 + 2 * w ∧
    reward w 4 = reward w 3 + w := by
  unfold reward
  simp only [show 16 - 16 / 2 ^ 1 = (8 : Nat) by decide,
             show 16 - 16 / 2 ^ 2 = (12 : Nat) by decide,
             show 16 - 16 / 2 ^ 3 = (14 : Nat) by decide,
             show 16 - 16 / 2 ^ 4 = (15 : Nat) by decide]
  omega

structure Slot where
  benefit : Nat
  size : Nat
  chosen : Bool

def gain : List Slot → Nat
  | [] => 0
  | s :: rest => (if s.chosen then s.benefit else 0) + gain rest

def used : List Slot → Nat
  | [] => 0
  | s :: rest => (if s.chosen then s.size else 0) + used rest

def surplus (p : Nat) : List Slot → Nat
  | [] => 0
  | s :: rest => (s.benefit - p * s.size) + surplus p rest

theorem charge (p : Nat) (xs : List Slot) :
    gain xs ≤ p * used xs + surplus p xs := by
  induction xs with
  | nil => simp [gain, used, surplus]
  | cons x xs ih =>
    simp only [gain, used, surplus, Nat.mul_add]
    cases x.chosen <;> simp <;> omega

theorem depth_bound (p budget : Nat) (xs : List Slot) (fits : used xs ≤ budget) :
    gain xs ≤ p * budget + surplus p xs :=
  Nat.le_trans (charge p xs) (Nat.add_le_add_right (Nat.mul_le_mul_left p fits) _)

#print axioms marginals
#print axioms depth_bound
end Storage
