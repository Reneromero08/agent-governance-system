-- Post-score identities. Vectors are functions from coordinates to integer ticks.
set_option autoImplicit false
namespace BackcastMidpoint
universe u v
variable {T : Type u} {I : Type v}
-- C is the canonical prefix. B is the source followed by undoing the
-- canonical suffix. At the first proposal z, C z = B w.
def gap (B C : T → I → Int) (a : T) (i : I) := B a i - C a i

theorem testResidual (B C : T → I → Int) (z r : T)
    (reflect : ∀ i, C r i = 2*C z i - B z i) (i : I) :
    B r i - C z i = gap B C r i - gap B C z i := by
  unfold gap
  have eq := reflect i
  omega

theorem acceptsIffStable (B C : T → I → Int) (z r : T)
    (reflect : ∀ i, C r i = 2*C z i - B z i) :
    B r = C z ↔ gap B C r = gap B C z := by
  constructor
  · intro h
    funext i
    have step := testResidual B C z r reflect i
    rw [h] at step
    omega
  · intro h
    funext i
    have step := testResidual B C z r reflect i
    rw [h] at step
    omega

theorem reachableIffMidpoint (B C : T → I → Int) (w z r : T)
    (inj : ∀ a b, C a = C b → a = b)
    (reflect : ∀ i, C r i = 2*C z i - B z i) :
    r = w ↔ ∀ i, C w i + B z i = 2*C z i := by
  constructor
  · intro h i
    subst w
    rw [reflect i]
    omega
  · intro h
    apply inj
    funext i
    rw [reflect i]
    have eq := h i
    omega

theorem whenUnknown (B C : T → I → Int) (w z : T)
    (start : B w = C z) :
    gap B C w = gap B C z ↔ ∀ i, C w i + B z i = 2*C z i := by
  constructor
  · intro h i
    have eq := congrFun h i
    change B w i - C w i = B z i - C z i at eq
    rw [start] at eq
    omega
  · intro h
    funext i
    unfold gap
    rw [start]
    have eq := h i
    omega

end BackcastMidpoint
