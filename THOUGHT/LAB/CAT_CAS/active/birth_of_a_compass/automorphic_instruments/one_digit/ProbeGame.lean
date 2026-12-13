/- How far is an array of separation scores from a saddle point?
FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh prove210.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
LEAN_OVERRIDE: user_requested
-/
import Std
set_option autoImplicit false
namespace ProbeGame
variable {J K : Type}

-- The four clauses witness max-min a and min-max b without choosing labels.
def Bounds (M : J → K → Rat) (a b : Rat) : Prop :=
  (∃ s, ∀ k, a ≤ M s k) ∧ (∀ j, ∃ k, M j k ≤ a) ∧
  (∃ t, ∀ j, M j t ≤ b) ∧ (∀ k, ∃ j, b ≤ M j k)

def Saddle (M : J → K → Rat) : Prop :=
  ∃ s t v, (∀ k, v ≤ M s k) ∧ (∀ j, M j t ≤ v)

def Near (M N : J → K → Rat) (e : Rat) : Prop :=
  ∀ j k, M j k - e ≤ N j k ∧ N j k ≤ M j k + e

def flatten (a b x : Rat) : Rat :=
  if x < a then x else if b < x then x else (a+b)/2

theorem order (M : J → K → Rat) (a b : Rat) (h : Bounds M a b) : a ≤ b := by
-- BEGIN_PROOF:order
  obtain ⟨⟨s,hs⟩,_,⟨t,ht⟩,_⟩ := h
  exact Rat.le_trans (hs t) (ht s)
-- END_PROOF:order

theorem saddle (M : J → K → Rat) (a b : Rat) (h : Bounds M a b) :
    Saddle M ↔ a = b := by
-- BEGIN_PROOF:saddle
  have ab := order M a b h
  obtain ⟨⟨s,hs⟩,small,⟨t,ht⟩,large⟩ := h
  constructor
  · rintro ⟨u,w,v,hu,hw⟩
    obtain ⟨k,hk⟩ := small u
    obtain ⟨j,hj⟩ := large w
    have l := hu k
    have r := hw j
    grind
  · intro eq
    subst b
    exact ⟨s,t,a,hs,ht⟩
-- END_PROOF:saddle

-- A hidden length can defeat every single probe while a menu still wins.
theorem threshold (M : J → K → Rat) (a b q : Rat) (h : Bounds M a b) :
    (a < q ∧ q ≤ b) ↔ ((∀ j, ∃ k, M j k < q) ∧ (∀ k, ∃ j, q ≤ M j k)) := by
-- BEGIN_PROOF:threshold
  obtain ⟨⟨s,hs⟩,small,⟨t,ht⟩,large⟩ := h
  constructor
  · rintro ⟨l,r⟩
    constructor
    · intro j
      obtain ⟨k,hk⟩ := small j
      exact ⟨k, by grind⟩
    · intro k
      obtain ⟨j,hj⟩ := large k
      exact ⟨j, by grind⟩
  · rintro ⟨l,r⟩
    obtain ⟨k,hk⟩ := l s
    obtain ⟨j,hj⟩ := r t
    have x := hs k
    have y := ht j
    grind
-- END_PROOF:threshold

theorem lower (M N : J → K → Rat) (a b e : Rat) (h : Bounds M a b)
    (near : Near M N e) (sat : Saddle N) : b-a ≤ 2*e := by
-- BEGIN_PROOF:lower
  obtain ⟨_,small,_,large⟩ := h
  obtain ⟨s,t,v,hs,ht⟩ := sat
  obtain ⟨k,hk⟩ := small s
  obtain ⟨j,hj⟩ := large t
  have x := (near s k).2
  have y := (near j t).1
  have l := hs k
  have r := ht j
  grind
-- END_PROOF:lower

-- Every true score bounded between a certified lower table and
-- feasible point witnesses inherits this obstruction. The witnesses
-- need not attain the lower bounds or coincide across sites.
theorem sandwich (L F U N : J → K → Rat) (a b c d e : Rat)
    (hL : Bounds L a b) (hU : Bounds U c d)
    (box : ∀ j k, L j k ≤ F j k ∧ F j k ≤ U j k)
    (near : Near F N e) (sat : Saddle N) : b-c ≤ 2*e := by
-- BEGIN_PROOF:sandwich
  obtain ⟨_,_,_,large⟩ := hL
  obtain ⟨_,small,_,_⟩ := hU
  obtain ⟨s,t,v,hs,ht⟩ := sat
  obtain ⟨k,hk⟩ := small s
  obtain ⟨j,hj⟩ := large t
  have l := (box j t).1
  have r := (box s k).2
  have x := (near s k).2
  have y := (near j t).1
  have u := hs k
  have w := ht j
  grind
-- END_PROOF:sandwich

theorem span (a b : Rat) (ab : a ≤ b) :
    0 ≤ b-a ∧ (a+b)-(b-a) = 2*a ∧ (a+b)+(b-a) = 2*b := by
-- BEGIN_PROOF:span
  grind
-- END_PROOF:span

theorem pivot (total gap : Rat) :
    2*(total/2) = total ∧ 2*(gap/2) = gap := by
-- BEGIN_PROOF:pivot
  have a := Rat.div_mul_cancel (a := total) (b := 2) (by decide)
  have b := Rat.div_mul_cancel (a := gap) (b := 2) (by decide)
  grind
-- END_PROOF:pivot

theorem compress (a b x : Rat) (ab : a ≤ b) :
    let v := (a+b)/2
    let e := (b-a)/2
    let y := flatten a b x
    (x-e ≤ y ∧ y ≤ x+e) ∧ (a ≤ x → v ≤ y) ∧ (x ≤ b → y ≤ v) := by
-- BEGIN_PROOF:compress
  have eq := pivot (a+b) (b-a)
  dsimp only [flatten]
  split <;> first | grind | split <;> grind
-- END_PROOF:compress

theorem achieve (M : J → K → Rat) (a b : Rat) (h : Bounds M a b) :
    ∃ N, Near M N ((b-a)/2) ∧ Saddle N := by
-- BEGIN_PROOF:achieve
  have ab := order M a b h
  obtain ⟨⟨s,hs⟩,_,⟨t,ht⟩,_⟩ := h
  refine ⟨fun j k => flatten a b (M j k), ?_, s, t, (a+b)/2, ?_, ?_⟩
  · exact fun j k => (compress a b (M j k) ab).1
  · exact fun k => (compress a b (M s k) ab).2.1 (hs k)
  · exact fun j => (compress a b (M j t) ab).2.2 (ht j)
-- END_PROOF:achieve

theorem radius (M : J → K → Rat) (a b e : Rat) (h : Bounds M a b) :
    (∃ N, Near M N e ∧ Saddle N) ↔ (b-a)/2 ≤ e := by
-- BEGIN_PROOF:radius
  have eq := (pivot (a+b) (b-a)).2
  constructor
  · rintro ⟨N,hn,hs⟩
    have l := lower M N a b e h hn hs
    grind
  · intro le
    obtain ⟨N,hn,hs⟩ := achieve M a b h
    refine ⟨N,?_,hs⟩
    intro j k
    have z := hn j k
    grind
-- END_PROOF:radius

-- p and q are candidate scores (one minimum per site). Only variation
-- in the signed forecast error matters for the loss of the chosen site.
theorem stability (p q : J → Rat) (s j : J) (lo hi : Rat)
    (h : ∀ u, lo ≤ q u-p u ∧ q u-p u ≤ hi) :
    q j-q s ≤ hi-lo-(p s-p j) := by
-- BEGIN_PROOF:stability
  have a := (h j).2
  have b := (h s).1
  grind
-- END_PROOF:stability

theorem regret (p q : J → Rat) (s : J) (e : Rat) (best : ∀ j, p j ≤ p s)
    (h : ∀ u, -e ≤ q u-p u ∧ q u-p u ≤ e) :
    ∀ j, q j-q s ≤ 2*e := by
-- BEGIN_PROOF:regret
  intro j
  have a := stability p q s j (-e) e h
  have b := best j
  grind
-- END_PROOF:regret

theorem sharp (e : Rat) (pos : 0 ≤ e) :
    ∃ p q : Bool → Rat, (∀ j, p j ≤ p false) ∧
    (∀ j, -e ≤ q j-p j ∧ q j-p j ≤ e) ∧ q true-q false = 2*e := by
-- BEGIN_PROOF:sharp
  refine ⟨fun _ => e, fun j => if j then 2*e else 0, ?_, ?_, ?_⟩
  · intro j
    exact Rat.le_refl
  · intro j
    cases j <;> simp <;> grind
  · simp
    grind
-- END_PROOF:sharp

end ProbeGame
#print axioms ProbeGame.order
#print axioms ProbeGame.saddle
#print axioms ProbeGame.threshold
#print axioms ProbeGame.lower
#print axioms ProbeGame.sandwich
#print axioms ProbeGame.span
#print axioms ProbeGame.pivot
#print axioms ProbeGame.compress
#print axioms ProbeGame.achieve
#print axioms ProbeGame.radius
#print axioms ProbeGame.stability
#print axioms ProbeGame.regret
#print axioms ProbeGame.sharp
