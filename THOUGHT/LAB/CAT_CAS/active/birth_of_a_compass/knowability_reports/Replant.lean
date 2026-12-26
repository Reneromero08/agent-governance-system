-- Conditional guarantees about programs, independent of measured yields.
set_option autoImplicit false
namespace Replant
universe u v
variable {I : Type u} {T : Type v}

def move (a b c : I → Int) := fun i => a i + b i - c i

theorem difference (a b c w : I → Int) :
    move a b c = w ↔ ∀ i, w i - a i = b i - c i := by
  constructor
  · intro h i
    have eq := congrFun h i
    change a i + b i - c i = w i at eq
    omega
  · intro h
    funext i
    unfold move
    have eq := h i
    omega

-- A known failed probe z allows transporting M's inverse error at A(z).
theorem transport (g : T → I → Int) (x y : T) (z w : I → Int) :
    move (g x) z (g y) = w ↔ ∀ i, w i - g x i = z i - g y i :=
  difference _ _ _ _

inductive Built (initial : (I → Int) → Prop) : (I → Int) → Prop where
  | raw {x} : initial x → Built initial x
  | join {x y z} : Built initial x → Built initial y → Built initial z →
        Built initial (move x y z)

theorem obstruction (initial : (I → Int) → Prop) (f : (I → Int) → Int)
    (linear : ∀ a b c, f (move a b c) = f a + f b - f c)
    (k : Int) (fixed : ∀ x, initial x → f x = k) (w : I → Int)
    (outside : f w ≠ k) : ¬ Built initial w := by
  have stable : ∀ x, Built initial x → f x = k := by
    intro x hx
    induction hx with
    | raw h => exact fixed _ h
    | join _ _ _ ih jh kh => rw [linear, ih, jh, kh]; omega
  exact fun h => outside (stable w h)

theorem acceptance (a inv : T → T) (undo : ∀ x, inv (a x) = x)
    (w x : T) (ok : a x = a w) : x = w := by
  rw [← undo x, ok, undo]

end Replant
