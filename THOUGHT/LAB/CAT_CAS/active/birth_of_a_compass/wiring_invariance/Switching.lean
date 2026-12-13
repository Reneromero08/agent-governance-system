/-
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B proof.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 recover the addressed setting without decoding the hidden wiring
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synthetic binary hierarchies with local frequency lists and reliable calibration
OFF-FRAME: resolves the addressed private setting

proof.py checks this after the pinned Action.lean in the same kernel input.
-/
set_option autoImplicit false
namespace Wiring
open Action

variable {I W : Type} [DecidableEq I]

inductive Plan (I : Type)
  | done (i : I) (x : Bool)
  | ask (p : I) (test : Nat → Bool) (next : Bool → Plan I)

def Fits : Plan I → Stock I → Prop
  | .done _ _, _ => True
  | .ask p _ next, c => 0 < c p ∧ ∀ b, Fits (next b) (spend c p)

def errors : List Bool → Nat
  | [] => 0
  | b :: bs => b.toNat + errors bs

-- The row can change on each question. Return all reply bits and the
-- final label. The plan is deterministic, so bits also specify questions.
def play : Plan I → (Nat → I → Nat) → List Bool → List Bool × (I × Bool)
  | .done i x, _, _ => ([], i, x)
  | .ask p test next, row, noise =>
    let b := xor (test (row 0 p)) (noise.headD false)
    let r := play (next b) (fun n => row (n+1)) noise.tail
    (b :: r.1, r.2)

omit [DecidableEq I] in
theorem lockstep (t : Plan I) (obs : W → I → Nat) (noise : List Bool)
    (same : ∀ a b, play t (fun _ => obs a) noise = play t (fun _ => obs b) noise)
    (schedule : Nat → I → W) (base : W) :
    play t (fun n p => obs (schedule n p) p) noise = play t (fun _ => obs base) noise := by
  induction t generalizing noise schedule base with
  | done => rfl
  | ask p test next ih =>
    let z := schedule 0 p
    let out := fun w => xor (test (obs w p)) (noise.headD false)
    have advance (w : W) :
        play (next (out z)) (fun _ => obs z) noise.tail =
        play (next (out z)) (fun _ => obs w) noise.tail := by
      have h := same z w
      change (out z :: (play (next (out z)) (fun _ => obs z) noise.tail).1,
              (play (next (out z)) (fun _ => obs z) noise.tail).2) =
             (out w :: (play (next (out w)) (fun _ => obs w) noise.tail).1,
              (play (next (out w)) (fun _ => obs w) noise.tail).2) at h
      have e : out z = out w := (List.cons.inj (congrArg Prod.fst h)).1
      rw [← e] at h
      obtain ⟨he, hr⟩ := Prod.mk.inj h
      exact Prod.ext (List.cons.inj he).2 hr
    have rest := ih (out z) noise.tail (fun a b => (advance a).symm.trans (advance b))
                    (fun n => schedule (n+1)) z
    apply Eq.trans _ (same z base)
    simp only [play]
    dsimp [out, z] at rest
    rw [rest]

def Fixed (s : Sensor W I) (t : Plan I) (v : Lives W I) :=
  ∀ w i x noise, errors noise < v w i x →
    (play t (fun _ => s w i x) noise).2 = (i, x)

def Robust (s : Sensor W I) (t : Plan I) (f : Nat) :=
  ∀ (a : Nat → I → W) i x noise, errors noise ≤ f →
    (play t (fun n p => s (a n p) i x p) noise).2 = (i, x)

def Equal (s : Sensor W I) (t : Plan I) (f : Nat) :=
  ∀ i x noise, errors noise ≤ f → ∀ w z,
    play t (fun _ => s w i x) noise = play t (fun _ => s z i x) noise

variable {s : Sensor W I} {t : Plan I} {c : Stock I} {f : Nat}

omit [DecidableEq I] in
theorem stable (base : W) (good : Fixed s t (fun _ _ _ => f+1))
    (same : Equal s t f) : Robust s t f := by
  intro a i x noise ok
  rw [lockstep t (fun w => s w i x) noise (same i x noise ok) a base]
  exact good base i x noise (Nat.lt_succ_of_le ok)

theorem realizable (v : Lives W I) (bank : Fits t c) (good : Fixed s t v) :
    Can s v c := by
  induction t generalizing v c with
  | done a b =>
    apply Can.done
    intro w i x z j y ha hb
    have left : (a,b) = (i,x) := good w i x [] ha
    have right : (a,b) = (j,y) := good z j y [] hb
    exact Prod.mk.inj (left.symm.trans right)
  | ask p test next ih =>
    obtain ⟨used, fits⟩ := bank
    apply Can.ask p test used
    intro b
    apply ih b _ (fits b)
    intro w i x noise budget
    let bit := test (s w i x p)
    have charge : errors (xor bit b :: noise) < v w i x := by
      change errors noise < (if bit = b then v w i x else v w i x - 1) at budget
      cases h : bit <;> cases b <;> simp [errors, h] at budget ⊢ <;> omega
    have step := good w i x _ charge
    have bitlaw : xor bit (xor bit b) = b := by cases bit <;> cases b <;> rfl
    simp only [play, List.headD_cons, List.tail_cons] at step
    unfold bit at bitlaw step
    rw [bitlaw] at step
    exact step

def stitched (s : Sensor W I) : Sensor (I → W) I :=
  fun a i x p => s (a p) i x p

theorem embed (bank : Fits t c) (good : Robust s t f) :
    Can (stitched s) (fun _ _ _ => f+1) c := by
  apply realizable _ bank
  intro a i x noise ok
  exact good (fun _ => a) i x noise (Nat.le_of_lt_succ ok)

theorem outside (base : W) (hide : Private s) (bank : Fits t c) (good : Robust s t f)
    (i j : I) (diff : i ≠ j)
    (overlap : ∀ p, i ≠ p → j ≠ p → ∃ a b, s a i false p = s b j false p) :
    2*f+1 < c i ∨ 2*f+1 < c j := by
  classical
  have privateRows : Private (stitched s) := fun a x p ne => hide (a p) x p ne
  have choices : ∀ p : I, ∃ pair : W × W,
      i ≠ p → j ≠ p → s pair.1 i false p = s pair.2 j false p := by
    intro p
    by_cases hi : i = p
    · exact ⟨(base,base), fun h => False.elim (h hi)⟩
    by_cases hj : j = p
    · exact ⟨(base,base), fun _ h => False.elim (h hj)⟩
    obtain ⟨a,b,h⟩ := overlap p hi hj
    exact ⟨(a,b), fun _ _ => h⟩
  let a := fun p => (Classical.choose (choices p)).1
  let b := fun p => (Classical.choose (choices p)).2
  have same : Overlap (stitched s) a i b j :=
    fun p hi hj => Classical.choose_spec (choices p) hi hj
  have limit := conflict privateRows (embed bank good) a i b j diff same
  apply Classical.byContradiction
  intro low
  exact limit (by omega) (by omega)

-- T is the total number of positive replies. hits counts them inside
-- the block assigned to each label. Each block has f coordinates.
def discrepancy (f T n : Nat) := (f-n) + (T-n)

theorem distance (T x y : Nat) (apart : x+y ≤ T) :
    2*f ≤ discrepancy f T x + discrepancy f T y := by
  unfold discrepancy
  omega

noncomputable def finish (k T : Nat) (hits : I × Bool → Nat) (fallback : I × Bool) :=
  open Classical in
  if h : ∃ a, discrepancy k T (hits a) < k then Classical.choose h else fallback

omit [DecidableEq I] in
theorem recover (zero : Robust s t 0) (T : Nat) (hits : I × Bool → Nat)
    (apart : ∀ a b, a ≠ b → hits a + hits b ≤ T)
    (schedule : Nat → I → W) (i : I) (x : Bool) (noise : List Bool)
    (paid : discrepancy f T (hits (i,x)) + errors noise ≤ f) :
    finish f T hits (play t (fun n p => s (schedule n p) i x p) noise).2 = (i,x) := by
  classical
  unfold finish
  split
  · rename_i h
    apply Classical.byContradiction
    intro ne
    have cost := distance (f := f) _ _ _ (apart _ _ ne)
    have small := Classical.choose_spec h
    omega
  · rename_i h
    have used : f ≤ discrepancy f T (hits (i,x)) :=
      Nat.le_of_not_gt (fun lt => h ⟨(i,x), lt⟩)
    exact zero schedule i x noise (by omega)

#print axioms lockstep
#print axioms stable
#print axioms realizable
#print axioms embed
#print axioms outside
#print axioms distance
#print axioms recover
end Wiring
