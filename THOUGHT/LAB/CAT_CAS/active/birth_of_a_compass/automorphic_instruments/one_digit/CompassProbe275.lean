/- Coherent sum and difference, exchange and separation with one failure.
FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify275.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 synthesize a robust measurement code from the unresolved records
BRANCH_STATUS: OPEN
OFF_MOONSHOT: 76 archived numerical levels, no new spectral band
OFF-FRAME: changed mixing of the same spatial inputs under bounded error
LEAN_OVERRIDE: user_requested
-/
import Std
set_option autoImplicit false
namespace CompassProbe275
open Std Lean.Grind

theorem phase (a b : Int) : (a+b)-(-a+b) = 2*a := by omega

variable {R : Type} [CommRing R]
theorem wedge (u v a b : R) :
    ((u-v)*(a+b) = (u*a-v*b)+(u*b-v*a)) ∧
    ((u+v)*(a-b) = (u*a-v*b)-(u*b-v*a)) := by
  constructor <;> grind

-- Subtract squares because the log detector discards the port signs.
theorem alias (u v a b : R) :
    ((u-v)*(a+b))^2 - ((u+v)*(a-b))^2 =
      4*(u*b-v*a)*(u*a-v*b) := by grind

theorem mixture (u v a b : R) :
    u*(v+b)-v*(u+a) = u*b-v*a := by grind

theorem zeroCharacter (k : Fin 13) (h : (10*k.val)%13=0) : k.val=0 := by
  omega

theorem threshold (per cell : Nat) (eq : cell = per + per)
    (x y : Int) (a : -(per : Int) ≤ x) (b : x ≤ per)
    (c : -(per : Int) ≤ y) (d : y ≤ per) :
    -(cell : Int) ≤ x-y ∧ x-y ≤ cell := by
-- BEGIN_PROOF:threshold
  omega
-- END_PROOF:threshold

theorem nearby (cell gap : Nat) (eq : gap = cell + cell)
    (x y z : Int) (p : x-z ≤ (cell : Int)) (q : z-y ≤ (cell : Int)) :
    x-y ≤ (gap : Int) := by
-- BEGIN_PROOF:nearby
  omega
-- END_PROOF:nearby

-- u,v are the two latent contrasts. They may differ within the input box.
theorem exchange (lo hi u v b e f g : Int) (h : lo ≤ u) (i : u ≤ hi)
    (j : lo ≤ v) (k : v ≤ hi) (a : -g ≤ e) (c : e ≤ g)
    (d : -g ≤ f) (l : f ≤ g) :
    2*(lo-g) ≤ (u+b+e)-(-v+b+f) ∧ (u+b+e)-(-v+b+f) ≤ 2*(hi+g) := by omega

-- Disjoint clean intervals at three distinct settings leave a joint
-- witness even if each proposed history excuses a different setting.
theorem distance (P Q : Nat → Prop) (s t i j k : Nat)
    (a : ∀ n, n ≠ s → P n) (b : ∀ n, n ≠ t → Q n)
    (x : i ≠ j) (y : j ≠ k) (z : i ≠ k)
    (p : P i → Q i → False) (q : P j → Q j → False)
    (r : P k → Q k → False) : False := by
  have h (n : Nat) (ex : P n → Q n → False) : n = s ∨ n = t := by
    by_cases ns : n = s
    · exact Or.inl ns
    by_cases nt : n = t
    · exact Or.inr nt
    exact False.elim (ex (a n ns) (b n nt))
  have A := h i p
  have B := h j q
  have C := h k r
  omega

-- If all other settings can agree, copy one world at i and the other
-- world everywhere else. Each world departs in at most one setting.
theorem collision {T : Type} (a b : Nat → T) (i j : Nat)
    (h : ∀ n, n ≠ i → n ≠ j → a n = b n) :
    ∃ f : Nat → T, (∀ n, n ≠ i → f n = a n) ∧ (∀ n, n ≠ j → f n = b n) := by
  refine ⟨fun n => if n = i then b n else a n, ?_, ?_⟩
  · intro n ne
    simp [ne]
  · intro n ne
    by_cases e : n = i
    · simp [e]
    · simp [e, h n e ne]

-- Target forward and reverse contrasts can be synthesized using a
-- stable bias and one corrupted log in the reverse comparison.
theorem oneLie (x p q : Int) :
    ∃ b d : Int, x+b=p ∧ -x+b+d=q := by
  exact ⟨p-x,q+2*x-p,by omega,by omega⟩

theorem uncompute (x y : Int) : x+y-2*y+y=x := by omega
end CompassProbe275
#print axioms CompassProbe275.phase
#print axioms CompassProbe275.wedge
#print axioms CompassProbe275.alias
#print axioms CompassProbe275.mixture
#print axioms CompassProbe275.zeroCharacter
#print axioms CompassProbe275.threshold
#print axioms CompassProbe275.nearby
#print axioms CompassProbe275.exchange
#print axioms CompassProbe275.distance
#print axioms CompassProbe275.collision
#print axioms CompassProbe275.oneLie
#print axioms CompassProbe275.uncompute
