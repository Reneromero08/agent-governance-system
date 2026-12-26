/-
When rows come in opposite pairs and a memory checks one age,
the two monotone completions have complementary gaps. The learner
only needs monotonicity, not knowledge of the one-age filter.
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_steering.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 choose an attainable missing observation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: simulated adaptive observers on anonymous sign panels
-/
import Std
set_option autoImplicit false
namespace Partners
variable {n : Nat}
abbrev Word (n : Nat) := Fin n → Bool

def flip (x : Word n) : Word n := fun i => !(x i)
def below (x y : Word n) := ∀ i, x i = true → y i = true

theorem involution (x : Word n) : flip (flip x) = x := by
  funext i
  simp [flip]

theorem different (i : Fin n) (x : Word n) : flip x ≠ x := by
  intro h
  have e := congrFun h i
  unfold flip at e
  cases x i <;> simp_all

theorem reverse (x y : Word n) (h : below x y) : below (flip y) (flip x) := by
  intro i hi
  have a := h i
  simp [flip] at hi ⊢
  cases hx : x i with
  | false => rfl
  | true => exact False.elim (by simpa [hi] using a hx)

variable (seen : Word n → Prop) (age : Fin n)
def yes (x : Word n) := ∃ y, seen y ∧ y age = false ∧ below x y
def no (x : Word n) := ∃ y, seen y ∧ y age = true ∧ below y x
def unknown (x : Word n) := ¬ yes seen age x ∧ ¬ no seen age x

variable (symm : ∀ x, seen x → seen (flip x))
include symm

theorem exchange (x : Word n) : yes seen age x ↔ no seen age (flip x) := by
  constructor
  · rintro ⟨y,hy,bit,order⟩
    exact ⟨flip y,symm y hy,by simp [flip, bit],reverse _ _ order⟩
  · rintro ⟨y,hy,bit,order⟩
    have e := reverse _ _ order
    rw [involution] at e
    exact ⟨flip y,symm y hy,by simp [flip, bit],e⟩

theorem paired (x : Word n) (h : unknown seen age x) : unknown seen age (flip x) := by
  constructor
  · intro hy
    have hn := (exchange seen age symm _).mp hy
    rw [involution] at hn
    exact h.2 hn
  · exact fun hn => h.1 ((exchange seen age symm _).mpr hn)

theorem never_single (x : Word n) (h : unknown seen age x) :
    ∃ y, y ≠ x ∧ unknown seen age y :=
  ⟨flip x,different age x,paired seen age symm x h⟩

omit symm in
theorem same_purchase (row : Word n) (truth : Word n) :
    (fun i => xor (flip row i) (truth i)) = flip (fun i => xor (row i) (truth i)) := by
  funext i
  simp only [flip]
  cases row i <;> cases truth i <;> rfl

end Partners

#print axioms Partners.involution
#print axioms Partners.different
#print axioms Partners.reverse
#print axioms Partners.exchange
#print axioms Partners.paired
#print axioms Partners.never_single
#print axioms Partners.same_purchase
