/-
FRAME: bridge
CONSTRUCTION INPUTS: anonymous calibration games, inherited weight image, public site addresses, promised sparsity and paid readings
VERIFICATION INPUTS: unseen fields, full compatible families, withheld phase shifts, absolute receipts and cost controls
CARRIER: catalytic_tape
REPRO: python -B run62.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn to synthesize a family of measurements from its own unresolved differences
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite fields, bounded phase changes and explicitly priced collective measurements
-/
import Std
set_option autoImplicit false
namespace Phase62

variable {I : Type}
def total (x : I → Nat) : List I → Nat
  | [] => 0
  | j :: tail => x j + total x tail

def low (x : I → Nat) (i : I) := x i % 2
def half (x : I → Nat) (i : I) := x i / 2

theorem peel (x : I → Nat) (r : List I) :
    total x r = 2 * total (half x) r + total (low x) r := by
-- BEGIN_PROOF:peel
  induction r with
  | nil => simp [total]
  | cons i r ih =>
    simp only [total,half,low] at ih ⊢
    omega
-- END_PROOF:peel

theorem residue (a b n : Nat) (h : a % (2*n) = b % (2*n)) :
    a % 2 = b % 2 := by
-- BEGIN_PROOF:residue
  have u := Nat.mod_add_div a (2*n)
  have v := Nat.mod_add_div b (2*n)
  rw [Nat.mul_assoc] at u v
  omega
-- END_PROOF:residue

theorem descend (a b c n : Nat) (h : (2*a+c) % (2*n) = (2*b+c) % (2*n)) :
    a % n = b % n := by
-- BEGIN_PROOF:descend
  have u := Nat.mod_add_div (2*a+c) (2*n)
  have v := Nat.mod_add_div (2*b+c) (2*n)
  rw [Nat.mul_assoc] at u v
  let i := (2*a+c) / (2*n)
  let j := (2*b+c) / (2*n)
  have s : a + n*j = b + n*i := by unfold i j; omega
  have t := congrArg (fun x => x % n) s
  simpa using t
-- END_PROOF:descend

theorem liftMasks (P : List (List I)) (C : (I → Nat) → Prop)
    (closed : ∀ x, C x → C (half x))
    (identify : ∀ x y, C x → C y →
      (∀ r ∈ P, total x r % 2 = total y r % 2) → low x = low y)
    (d : Nat) (x y : I → Nat) (cx : C x) (cy : C y)
    (bx : ∀ i, x i < 2^d) (by' : ∀ i, y i < 2^d)
    (h : ∀ r ∈ P, total x r % (2^d) = total y r % (2^d)) : x = y := by
-- BEGIN_PROOF:liftMasks
  induction d generalizing x y with
  | zero =>
    funext i
    have a := bx i
    have b := by' i
    simp at a b
    omega
  | succ d ih =>
    have hp : 2^(d+1) = 2 * 2^d := by rw [Nat.pow_succ,Nat.mul_comm]
    simp only [hp] at bx by' h
    have bit := identify x y cx cy (fun r hr => residue _ _ _ (h r hr))
    have hx : ∀ i, half x i < 2^d := by
      intro i
      have t := bx i
      unfold half
      omega
    have hy : ∀ i, half y i < 2^d := by
      intro i
      have t := by' i
      unfold half
      omega
    have next : ∀ r ∈ P, total (half x) r % (2^d) = total (half y) r % (2^d) := by
      intro r hr
      have eq := h r hr
      rw [peel x r,peel y r,bit] at eq
      exact descend _ _ _ _ eq
    have eq := ih (half x) (half y) (closed x cx) (closed y cy) hx hy next
    funext i
    have a := congrFun eq i
    have b := congrFun bit i
    unfold half at a
    unfold low at b
    omega
-- END_PROOF:liftMasks

#print axioms peel
#print axioms residue
#print axioms descend
#print axioms liftMasks
end Phase62
