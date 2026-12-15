/- Force distinct hits on a common path and price a relaxed estimate.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify264.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 isolate every recoverable finite wave zero from log magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves locations for finite waves under bounded observation error
LEAN_OVERRIDE: user_requested
-/

import Std
set_option autoImplicit false
namespace CompassCover
open Std Lean.Grind
variable {I W : Type}

def Sound (fits : W → I → Prop) (close : W → W → Prop) (s : List I) : Prop :=
  ∀ a b, (∀ i ∈ s, fits a i) → (∀ i ∈ s, fits b i) → close a b

theorem hit (fits : W → I → Prop) (close : W → W → Prop) (s : List I)
    (a b : W) (r : I → Prop) (good : Sound fits close s)
    (agree : ∀ i, ¬ r i → fits a i ∧ fits b i) (far : ¬ close a b) :
    ∃ i ∈ s, r i := by
-- BEGIN_PROOF:hit
  apply Classical.byContradiction
  intro h
  have same : ∀ i ∈ s, fits a i ∧ fits b i :=
    fun i hi => agree i (fun hr => h ⟨i, hi, hr⟩)
  exact far (good a b (fun i hi => (same i hi).1) (fun i hi => (same i hi).2))
-- END_PROOF:hit

def Cover (good : List I → Prop) : Nat → (I → Prop) → Prop
  | 0, _ => True
  | n+1, p =>
    ∃ (r : I → Prop) (grant : I → I → Prop),
      (∀ i, r i → ¬ p i) ∧
      (∀ i, r i → grant i i) ∧
      (∀ s, good s → ∃ i ∈ s, r i) ∧
      (∀ i, r i → Cover good n (fun j => p j ∨ grant i j))

theorem distinct (good : List I → Prop) (s : List I) (ok : good s) (n : Nat)
    (p : I → Prop) (h : Cover good n p) :
    ∃ xs : List I, xs.length = n ∧ xs.Nodup ∧ xs ⊆ s ∧ ∀ j ∈ xs, ¬ p j := by
-- BEGIN_PROOF:distinct
  induction n generalizing p with
  | zero => exact ⟨[], rfl, by simp, by simp, by simp⟩
  | succ n ih =>
    rw [Cover] at h
    obtain ⟨r, grant, fresh, mem, choose, sub⟩ := h
    obtain ⟨i, hi, hr⟩ := choose s ok
    obtain ⟨xs, len, uniq, part, outside⟩ := ih _ (sub i hr)
    refine ⟨i :: xs, by simp [len], List.nodup_cons.mpr ⟨?_,uniq⟩, ?_, ?_⟩
    · exact fun a => outside i a (.inr (mem i hr))
    · intro j hj
      rcases List.mem_cons.mp hj with hj | hj
      · exact hj.symm ▸ hi
      · exact part hj
    · intro j hj
      rcases List.mem_cons.mp hj with hj | hj
      · exact hj.symm ▸ fresh i hr
      · exact fun a => outside j hj (.inl a)
-- END_PROOF:distinct

theorem cost (good : List I → Prop) (s : List I) (ok : good s)
    (n : Nat) (p : I → Prop) (h : Cover good n p) : n ≤ s.length := by
-- BEGIN_PROOF:cost
  obtain ⟨xs, len, uniq, part, _⟩ := distinct good s ok n p h
  rw [← len]
  exact uniq.length_le_of_subset part
-- END_PROOF:cost

inductive Reader (I A : Type) where
  | stop
  | ask (site : I) (next : A → Reader I A)

def route {A : Type} (x : I → A) : Reader I A → List I
  | .stop => []
  | .ask i next => i :: route x (next (x i))

theorem path {A : Type} (x y : I → A) (m : Reader I A)
    (same : ∀ i ∈ route x m, x i = y i) : route x m = route y m := by
-- BEGIN_PROOF:path
  induction m with
  | stop => rfl
  | ask i next ih =>
    simp only [route] at same ⊢
    have h := ih (x i) (fun j hj => same j (List.mem_cons_of_mem _ hj))
    have eq := same i List.mem_cons_self
    rw [h,eq]
-- END_PROOF:path

variable {R : Type} [CommRing R]

theorem centered (x g y c : R) :
    x + (g - c) - (y - c) = x + g - y := by
-- BEGIN_PROOF:centered
  grind
-- END_PROOF:centered

theorem pair [LE R] [LT R] [LawfulOrderLT R] [IsLinearOrder R] [OrderedRing R]
    (x g z h y e : R) (ha : x + g - y ≤ e) (hb : -(z + h - y) ≤ e) :
    (x - z) + (g - h) ≤ 2 * e := by
-- BEGIN_PROOF:pair
  grind
-- END_PROOF:pair

theorem estimator (d a b e : Nat) (triangle : d ≤ a + b)
    (diameter : a ≤ e) (rounding : b ≤ 2) : d ≤ e + 2 := by
-- BEGIN_PROOF:estimator
  omega
-- END_PROOF:estimator

theorem readings (sites : List I) :
    sites.foldr (fun _ (v : Nat) => 63 + v) 0 = 63 * sites.length := by
-- BEGIN_PROOF:readings
  induction sites with
  | nil => simp
  | cons _ rest ih => simp only [List.foldr, List.length_cons, ih]; omega
-- END_PROOF:readings

theorem reply (sensor : R) :
    sensor + (1 + 40 + 40) = sensor + 81 := by
-- BEGIN_PROOF:reply
  grind
-- END_PROOF:reply

theorem bill (n k : Nat) (h : n ≤ k) : 63 * n + 81 ≤ 63 * k + 81 := by
-- BEGIN_PROOF:bill
  omega
-- END_PROOF:bill

end CompassCover
#print axioms CompassCover.hit
#print axioms CompassCover.distinct
#print axioms CompassCover.cost
#print axioms CompassCover.path
#print axioms CompassCover.centered
#print axioms CompassCover.pair
#print axioms CompassCover.estimator
#print axioms CompassCover.readings
#print axioms CompassCover.reply
#print axioms CompassCover.bill
