/- Parity ambiguities on three packets with one linked projection.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify241.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 forecast a second gas query from independent prime contrasts
BRANCH_STATUS: OPEN
OFF_MOONSHOT: adaptive matching on shuffled Picard split-prime measurements
OFF-FRAME: tests the supplied measurement family on numerical wave candidates
LEAN_OVERRIDE: user_requested
-/
import Std
set_option autoImplicit false
set_option maxHeartbeats 4800000
namespace ParityWindow

abbrev R := Fin 3
abbrev S := Fin 6

def at3 {α : Type} (a b c : α) (i : R) : α :=
  if i = 0 then a else if i = 1 then b else c

def perm (p : S) : R → R :=
  match p.val with
  | 0 => at3 0 1 2
  | 1 => at3 0 2 1
  | 2 => at3 1 0 2
  | 3 => at3 1 2 0
  | 4 => at3 2 0 1
  | _ => at3 2 1 0

def parity (p : S) : Bool := p == 1 || p == 2 || p == 5

theorem cycle :
    (∀ p q : S, p ≠ q → parity p = parity q →
      ∃ m : S, ∀ i j : R,
        (perm p i = j ∨ perm q i = j) ↔ perm m i ≠ j) ∧
    (∀ m : S, ∃ p q : S, p ≠ q ∧ parity p = parity q ∧ ∀ i j : R,
        (perm p i = j ∨ perm q i = j) ↔ perm m i ≠ j) := by
-- BEGIN_PROOF:cycle
  decide
-- END_PROOF:cycle

theorem common :
    ∀ m : S, ∀ i j : R, ∃ k : R, perm m i ≠ k ∧ perm m j ≠ k := by
-- BEGIN_PROOF:common
  decide
-- END_PROOF:common

-- Every feasible edge joins two reported centers separated by at most L.
-- X has radius A around its clean value. M is the center from a y and a pilot.
theorem span (x X M : R → Int) (A L : Int) (m : S)
    (left : ∀ i, -A ≤ X i-x i ∧ X i-x i ≤ A)
    (edges : ∀ i j, perm m i ≠ j → -L ≤ X i-M j ∧ X i-M j ≤ L) :
    ∀ i j, x i-x j ≤ 2*(A+L) := by
-- BEGIN_PROOF:span
  intro i j
  obtain ⟨k,h,g⟩ := common m i j
  have := left i
  have := left j
  have := edges i k h
  have := edges j k g
  omega
-- END_PROOF:span

-- Finite interval selection on an arbitrary directed integer distance.
theorem peak {n : Nat} (f : Fin (n+1) → Int) :
    ∃ i, ∀ j, f j ≤ f i := by
-- BEGIN_PROOF:peak
  induction n with
  | zero =>
    exact ⟨0,fun j => by have : j = 0 := by omega
                         rw [this]; exact Int.le_refl _⟩
  | succ n ih =>
    obtain ⟨i,h⟩ := ih (fun t => f t.succ)
    by_cases e : f 0 ≤ f i.succ
    · refine ⟨i.succ,?_⟩
      exact Fin.cases e h
    · refine ⟨0,?_⟩
      exact Fin.cases (Int.le_refl _) (fun j => Int.le_trans (h j) (by omega))
-- END_PROOF:peak

theorem select {n : Nat} (a b : Fin (n+1) → Int) (d : Fin (n+1) → Fin (n+1) → Int)
    (diag : ∀ i, d i i = 0) (tri : ∀ i j k, d i k ≤ d i j+d j k) :
    (∃ v : Fin (n+1) → Int, (∀ i, a i ≤ v i ∧ v i ≤ b i) ∧
      (∀ i j, v i-v j ≤ d i j)) ↔
    (∀ i j, a i-b j ≤ d i j) := by
-- BEGIN_PROOF:select
  constructor
  · rintro ⟨v,h,f⟩ i j
    have := h i
    have := h j
    have := f i j
    omega
  intro ok
  have ex : ∀ i, ∃ u : Int, (∀ j, a j-d j i ≤ u) ∧ (∃ j, u = a j-d j i) := by
    intro i
    obtain ⟨j,h⟩ := peak (fun t => a t-d t i)
    exact ⟨_,h,j,rfl⟩
  let v := fun i => Classical.choose (ex i)
  have spec : ∀ i, (∀ j, a j-d j i ≤ v i) ∧ (∃ j, v i = a j-d j i) :=
    fun i => Classical.choose_spec (ex i)
  refine ⟨v,?_,?_⟩
  · intro i
    obtain ⟨j,h⟩ := (spec i).2
    have := (spec i).1 i
    have := diag i
    have := ok j i
    omega
  · intro i j
    obtain ⟨k,h⟩ := (spec i).2
    have := (spec j).1 k
    have := tri k i j
    omega
-- END_PROOF:select

-- All short edges cost L. Across a fixed link the interval widths are H and R.
theorem overlap (a b h r : Int) (h0 : 0 ≤ h) (r0 : 0 ≤ r) :
    (∃ u : Int, -h ≤ a-u ∧ a-u ≤ h ∧ -r ≤ b-u ∧ b-u ≤ r) ↔
    -(h+r) ≤ a-b ∧ a-b ≤ h+r := by
-- BEGIN_PROOF:overlap
  constructor
  · rintro ⟨u,hu⟩
    omega
  intro gap
  exact ⟨max (a-h) (b-r), by omega⟩
-- END_PROOF:overlap

-- x reports fit all latent x coordinates. Every future observation in O
-- is independent of the x map. A decoder therefore needs an injective x code.
theorem allSix {M O : Type} (g : S → M) (dec : O → M → S)
    (obs : O) (x lo hi : R → Int) (u : S)
    (fits : ∀ i j, lo i ≤ x j ∧ x j ≤ hi i)
    (ok : ∀ p a : S, (∀ i, lo i ≤ x (perm p i) ∧ x (perm p i) ≤ hi i) →
          (∀ i, perm a i = perm u (perm p i)) → dec obs (g a) = p) :
    ∀ a b, g a = g b → a = b := by
-- BEGIN_PROOF:allSix
  have existsP : ∀ t c : S, ∃ p : S, ∀ i, perm c i = perm t (perm p i) := by decide
  have uniqueA : ∀ c d : S, (∀ i, perm c i = perm d i) → c = d := by decide
  intro a b h
  obtain ⟨p,hp⟩ := existsP u a
  obtain ⟨q,hq⟩ := existsP u b
  have e := ok p a (fun i => fits i _) hp
  have f := ok q b (fun i => fits i _) hq
  rw [h,f] at e
  apply uniqueA
  intro i
  rw [hp,hq,e]
-- END_PROOF:allSix

theorem third :
    (∀ a b : S, parity a = parity b → perm a 0 = perm b 0 → a = b) ∧
    (∀ t : Bool, ∃ a b c : S, a ≠ b ∧ b ≠ c ∧ c ≠ a ∧
     parity a = t ∧ parity b = t ∧ parity c = t) := by
-- BEGIN_PROOF:third
  decide
-- END_PROOF:third

-- A fixed binary follow-up cannot split a three-element parity class.
theorem noBit (t : Bool) (f : S → Bool) :
    ∃ a b, a ≠ b ∧ parity a = t ∧ parity b = t ∧ f a = f b := by
-- BEGIN_PROOF:noBit
  obtain ⟨a,b,c,h,j,k,pa,pb,pc⟩ := third.2 t
  by_cases e : f a = f b
  · exact ⟨a,b,h,pa,pb,e⟩
  by_cases d : f b = f c
  · exact ⟨b,c,j,pb,pc,d⟩
  have r : f c = f a := by cases ha : f a <;> cases hb : f b <;> cases hc : f c <;> simp_all
  exact ⟨c,a,k,pc,pa,r⟩
-- END_PROOF:noBit

-- Ideal pilot follows y. Its packet center and the corresponding x
-- center agree at the clean value. L is the allowed edge distance.
def near (x : R → Int) (L : Int) (i j : R) : Prop :=
  -L ≤ x i-x j ∧ x i-x j ≤ L

theorem ideal (x : R → Int) (L : Int) (pos : 0 ≤ L)
    (h : x 0 ≤ x 1) (k : x 1 ≤ x 2) :
    (∃ p q : S, p ≠ q ∧ parity p = parity q ∧
      (∀ i, near x L i (perm p i)) ∧ (∀ i, near x L i (perm q i))) ↔
    x 1-x 0 ≤ L ∧ x 2-x 1 ≤ L := by
-- BEGIN_PROOF:ideal
  constructor
  · rintro ⟨p,q,d,e,f,g⟩
    have diff : ∀ a b : S, a ≠ b → parity a = parity b → ∀ i, perm a i ≠ perm b i := by decide
    have small : ∀ a b : R, a ≠ b → a = 1 ∨ b = 1 ∨ a = 2 ∨ b = 2 := by decide
    have big : ∀ a b : R, a ≠ b → a = 1 ∨ b = 1 ∨ a = 0 ∨ b = 0 := by decide
    constructor
    · have u := (f 0).1
      have v := (g 0).1
      rcases small _ _ (diff p q d e 0) with w|w|w|w <;> first | rw [w] at u; omega | rw [w] at v; omega
    · have u := (f 2).2
      have v := (g 2).2
      rcases big _ _ (diff p q d e 2) with w|w|w|w <;> first | rw [w] at u; omega | rw [w] at v; omega
  · rintro ⟨u,v⟩
    have three : ∀ i : R, i=0 ∨ i=1 ∨ i=2 := by decide
    refine ⟨1,2,by decide,by decide,?_,?_⟩ <;> intro i <;>
      rcases three i with rfl|rfl|rfl <;> simp [near,perm,at3] <;> omega
-- END_PROOF:ideal

-- A common scalar explanation for Bob and a signed Alice row requires proximity.
-- Apply to both coordinates, with the sign already absorbed.
theorem shared (a b X Y u h r : Int)
    (xa : -h ≤ X-a ∧ X-a ≤ h) (yb : -r ≤ Y-b ∧ Y-b ≤ r)
    (xu : -h ≤ X-u ∧ X-u ≤ h) (yu : -r ≤ Y-u ∧ Y-u ≤ r) :
    -2*(h+r) ≤ a-b ∧ a-b ≤ 2*(h+r) := by
-- BEGIN_PROOF:shared
  omega
-- END_PROOF:shared

-- Exact additional diameter constraint when the same true pilot follows y.
-- Here h and r describe possible motion of report centers *before* acquisition,
-- and l bounds the distance of an edge *after* acquisition.
def Close (u v e : Int) : Prop := -e ≤ u-v ∧ u-v ≤ e

def allowed (x : R → Int) (h r l : Int) : Prop :=
  ∃ m : S, ∃ X M : R → Int,
    (∀ i, Close (X i) (x i) h) ∧ (∀ j, Close (M j) (x j) r) ∧
    (∀ i j, perm m i ≠ j → Close (X i) (M j) l)

theorem twoSides (x : R → Int) (h r l : Int) (ok : allowed x h r l) :
    (∀ i j, x i-x j ≤ 2*(h+l)) ∧ (∀ i j, x i-x j ≤ 2*(r+l)) ∧
    ∃ p q : S, p ≠ q ∧ parity p = parity q ∧
      (∀ i, near x (l+h+r) i (perm p i)) ∧ (∀ i, near x (l+h+r) i (perm q i)) := by
-- BEGIN_PROOF:twoSides
  obtain ⟨m,X,M,u,v,w⟩ := ok
  have rev : ∀ a : S, ∃ b : S, ∀ i j, perm b i ≠ j → perm a j ≠ i := by decide
  obtain ⟨n,hn⟩ := rev m
  have bound : ∀ i j, perm m i ≠ j → near x (l+h+r) i j := by
    intro i j e
    unfold near
    have s := u i
    have t := v j
    have d := w i j e
    unfold Close at *
    omega
  obtain ⟨p,q,g,f,a⟩ := cycle.2 m
  refine ⟨span x X M h l m u w,span x M X r l n v ?_,p,q,g,f,?_,?_⟩
  · intro i j e
    have d := w j i (hn i j e)
    unfold Close at d
    omega
  · exact fun i => bound _ _ ((a _ _).mp (Or.inl rfl))
  · exact fun i => bound _ _ ((a _ _).mp (Or.inr rfl))
-- END_PROOF:twoSides

-- Radius l edges, using the two neighboring swaps. The middle
-- packet must be able to reach both extreme reports, and vice versa.
theorem sharp (x : R → Int) (h r l : Int) (u : 0 ≤ h) (v : 0 ≤ r) (w : h+r ≤ l)
    (a : x 0 ≤ x 1) (b : x 1 ≤ x 2) :
    allowed x h r l ↔ x 1-x 0 ≤ l+h+r ∧ x 2-x 1 ≤ l+h+r ∧
      x 2-x 0 ≤ 2*(h+l) ∧ x 2-x 0 ≤ 2*(r+l) := by
-- BEGIN_PROOF:sharp
  constructor
  · intro e
    obtain ⟨s,t,g⟩ := twoSides x h r l e
    have f := (ideal x (l+h+r) (by omega) a b).mp g
    exact ⟨f.1,f.2,s 2 0,t 2 0⟩
  · rintro ⟨e,f,s,t⟩
    let mid := fun z : Int => max (x 1-z) (x 2-(h+r-z)-l)
    let low := fun z : Int => max (x 0-z) (mid (h+r-z)-l)
    let high := fun z : Int => min (x 2+z) (mid (h+r-z)+l)
    let col := fun z : Int => at3 (low z) (mid z) (high z)
    have three : ∀ i : R, i = 0 ∨ i = 1 ∨ i = 2 := by decide
    refine ⟨5,col h,col r,?_,?_,?_⟩
    · intro i
      rcases three i with rfl|rfl|rfl <;> simp [Close,col,at3,low,high,mid] <;> omega
    · intro i
      rcases three i with rfl|rfl|rfl <;> simp [Close,col,at3,low,high,mid] <;> omega
    · intro i j
      rcases three i with rfl|rfl|rfl <;> rcases three j with rfl|rfl|rfl <;>
        simp [perm,Close,col,at3,low,high,mid] <;> omega
-- END_PROOF:sharp

end ParityWindow
#print axioms ParityWindow.cycle
#print axioms ParityWindow.common
#print axioms ParityWindow.span
#print axioms ParityWindow.peak
#print axioms ParityWindow.select
#print axioms ParityWindow.overlap
#print axioms ParityWindow.allSix
#print axioms ParityWindow.third
#print axioms ParityWindow.noBit
#print axioms ParityWindow.ideal
#print axioms ParityWindow.shared
#print axioms ParityWindow.twoSides
#print axioms ParityWindow.sharp
