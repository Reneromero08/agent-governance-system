/-
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B proof.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 find the smallest group that blocks a common decision
BRANCH_STATUS: OPEN
OFF_MOONSHOT: two ordered overlap graphs with calibrated supports and faulty replies
OFF-FRAME: resolves the addressed private setting

Prepend the ten frozen modules listed in proof.py.
-/
set_option autoImplicit false
namespace TwoPaths
open Action Wiring Ambiguous

-- A connected set in a path contains every position between two of its members.
def Interval (P : Nat → Prop) : Prop :=
  ∀ x y z, P x → P z → x ≤ y → y ≤ z → P y

def alt (k i : Nat) := if i ≤ k then 2*i else 2*(i-k)-1

theorem span (k : Nat) (P : Nat → Prop) (straight : Interval P)
    (other : Interval (fun i => P (alt k i))) (x y : Nat)
    (left : 1 ≤ x) (right : y ≤ 2*k) (diff : x < y) (hx : P x) (hy : P y) :
    ∀ j, 1 ≤ j → j ≤ 2*k → P j := by
  -- Consecutive labels force a member in each half of the other order.
  let a := (x+1)/2
  let b := k + x/2 + 1
  have ak : a ≤ k := by unfold a; omega
  have kb : ¬ b ≤ k := by unfold b; omega
  have ha : P (alt k a) := by
    simp [alt,ak]
    apply straight x _ y hx hy <;> unfold a <;> omega
  have hb : P (alt k b) := by
    simp only [alt, kb, ite_false]
    apply straight x _ y hx hy <;> unfold b <;> omega
  have last := other a k b ha hb ak (by omega)
  have first := other a (k+1) b ha hb (by omega) (by omega)
  simp [alt] at last
  simp [alt,show ¬ k+1 ≤ k by omega] at first
  intro j lo hi
  exact straight 1 j (2*k) first last lo hi

-- For any excluded label and any two retained labels, at least one
-- of the two rows fails to be connected on the retained set.
theorem missing (k : Nat) (P : Nat → Prop) (x y j : Nat)
    (left : 1 ≤ x) (right : y ≤ 2*k) (diff : x < y) (hx : P x) (hy : P y)
    (lo : 1 ≤ j) (hi : j ≤ 2*k) (out : ¬ P j) :
    ¬ (Interval P ∧ Interval (fun i => P (alt k i))) := by
  intro h
  exact out (span k P h.1 h.2 x y left right diff hx hy j lo hi)

variable {I W : Type} [DecidableEq I]
variable {axis keep : I → Prop} {s : Sensor W I} {base : W}
variable {u : Lives W I} {d : Stock I}

-- A predicate constant across every edge of a connected group is
-- constant on the whole group. Connectivity is expressed by this cut property.
def Joined (s : Sensor W I) (axis D : I → Prop) :=
  ∀ p, axis p → ∀ color : I → Bool,
    (∀ i, D i → ∀ j, D j → ∀ w z, s w i false p = s z j false p →
      color i = color j) →
    ∀ i, D i → ∀ j, D j → color i = color j

theorem blocked (D : I → Prop) (both : Joined s axis D)
    (i j : I) (hi : D i) (hj : D j) (ne : i ≠ j)
    (tree : View s base axis u d keep) (live : ∀ x, D x → keep x) : False := by
  induction tree with
  | stop name bit label others =>
    exact ne ((others i (live i hi)).symm.trans (others j (live j hj)))
  | ask p test ap paid stable steady next ih =>
    let color := fun x => test (s base x false p)
    have same := both p ap color (by
      intro a ha b hb w z eq
      unfold color
      rw [steady a (live a ha) w,steady b (live b hb) z,eq])
    apply ih (color i)
    intro x hx
    exact ⟨live x hx,same x hx i hi⟩

theorem pay (D : I → Prop) (both : Joined s axis D)
    (i j : I) (hi : D i) (hj : D j) (ne : i ≠ j)
    (outside : ∀ x, D x → ¬ axis x) (base : W) (hide : Private s)
    (cliques : Cliques s axis) {t : Plan I} {f : Nat} (bank : Fits t d)
    (ok : Fixed s t (fun _ _ _ => f+1)) (same : Equal s t f) :
    ∃ x, D x ∧ 2*f+2 ≤ d x := by
  apply Classical.byContradiction
  intro none
  apply blocked D both i j hi hj ne (necessary base hide axis cliques bank ok same)
  intro x hx
  have floor := demand hide (realizable _ bank ok) base x (Nat.succ_pos f) (Nat.succ_pos f)
  have room : ¬ 2*f+2 ≤ d x := fun h => none ⟨x,hx,h⟩
  exact ⟨outside x hx, by omega⟩

-- Listing the group as a path through intersecting supports at each
-- observer suffices. The listings may differ across observers.
omit [DecidableEq I] in
theorem alongPaths (D : I → Prop)
    (paths : ∀ p, axis p → ∃ n : Nat, ∃ line : Nat → I,
      (∀ k, k ≤ n → D (line k)) ∧
      (∀ i, D i → ∃ k, k ≤ n ∧ line k = i) ∧
      ∀ k, k < n → ∃ w z, s w (line k) false p = s z (line (k+1)) false p) :
    Joined s axis D := by
  intro p hp color same i hi j hj
  obtain ⟨n,line,inside,all,edge⟩ := paths p hp
  have flat (k : Nat) (h : k ≤ n) : color (line 0) = color (line k) := by
    induction k with
    | zero => rfl
    | succ k ih =>
      obtain ⟨w,z,e⟩ := edge k h
      exact (ih (by omega)).trans
        (same _ (inside k (by omega)) _ (inside _ h) w z e)
  obtain ⟨a,ha,ea⟩ := all i hi
  obtain ⟨b,hb,eb⟩ := all j hj
  rw [← ea,← eb]
  exact (flat a ha).symm.trans (flat b hb)

-- Each disjoint obstruction forces a different paid family.
theorem distinctPayments {f : Nat} {t : Plan I} (base : W) (hide : Private s)
    (cliques : Cliques s axis) (bank : Fits t d)
    (ok : Fixed s t (fun _ _ _ => f+1)) (same : Equal s t f)
    {n : Nat} (blocks : Fin n → I → Prop)
    (joined : ∀ b, Joined s axis (blocks b))
    (peers : ∀ b x, blocks b x → ¬ axis x)
    (two : ∀ b, ∃ i j, blocks b i ∧ blocks b j ∧ i ≠ j)
    (disjoint : ∀ a b i, blocks a i → blocks b i → a = b) :
    ∃ charged : Fin n → I, (∀ b, blocks b (charged b) ∧ 2*f+2 ≤ d (charged b)) ∧
      ∀ a b, charged a = charged b → a = b := by
  have chooseOne (b : Fin n) : ∃ i, blocks b i ∧ 2*f+2 ≤ d i := by
    obtain ⟨i,j,hi,hj,ne⟩ := two b
    exact pay _ (joined b) i j hi hj ne (peers b) base hide cliques bank ok same
  let charged := fun b => Classical.choose (chooseOne b)
  have spec := fun b => Classical.choose_spec (chooseOne b)
  refine ⟨charged,spec,?_⟩
  intro a b e
  apply disjoint a b (charged a) (spec a).1
  rw [e]
  exact (spec b).1

-- Post-run check. Number copies at each receiver by remaining stock
-- (a fixed reversal of serial order within that receiver).
abbrev Faults (I : Type) := I → Nat → Bool

def serialPlay (row : I → Nat) (bad : Faults I) :
    Plan I → Stock I → List Bool × (I × Bool)
  | .done i x, _ => ([], i, x)
  | .ask p test next, c =>
    let b := xor (test (row p)) (bad p (c p))
    let r := serialPlay row bad (next b) (spend c p)
    (b :: r.1, r.2)

def queried (row : I → Nat) (bad : Faults I) :
    Plan I → Stock I → I → Nat → Prop
  | .done _ _, _, _, _ => False
  | .ask p test next, c, i, k =>
    (p = i ∧ c p = k) ∨
    queried row bad (next (xor (test (row p)) (bad p (c p)))) (spend c p) i k

theorem inStock (row : I → Nat) (bad : Faults I) (t : Plan I)
    (bank : Fits t d) (i : I) (k : Nat) (hit : queried row bad t d i k) :
    0 < k ∧ k ≤ d i := by
  induction t generalizing d with
  | done => exact False.elim hit
  | ask p test next ih =>
    rw [queried] at hit
    rcases hit with ⟨e,rfl⟩ | h
    · subst i
      exact ⟨bank.1,Nat.le_refl _⟩
    · obtain ⟨pos,le⟩ := ih _ (bank.2 _) h
      unfold spend at le
      split at le <;> omega

theorem fresh (row : I → Nat) (bad : Faults I) (t : Plan I) (p : I)
    (bank : Fits t (spend d p)) : ¬ queried row bad t (spend d p) p (d p) := by
  intro h
  have k := inStock row bad t bank p (d p) h
  simp [spend] at k
  omega

theorem sameTrace (row : I → Nat) (a b : Faults I) (t : Plan I) (c : Stock I) :
    serialPlay row a t c = serialPlay row b t c ↔
    ∀ i k, queried row a t c i k → a i k = b i k := by
  induction t generalizing c with
  | done => simp [queried,serialPlay]
  | ask p test next ih =>
    let x := xor (test (row p)) (a p (c p))
    constructor
    · intro same
      have head := (List.cons.inj (congrArg Prod.fst same)).1
      have e : a p (c p) = b p (c p) := by
        change xor (test (row p)) (a p (c p)) = xor (test (row p)) (b p (c p)) at head
        cases v : test (row p) <;> simp [v] at head <;> exact head
      simp only [serialPlay, ← e] at same
      obtain ⟨bits,last⟩ := Prod.mk.inj same
      have rest := (ih x (spend c p)).mp (Prod.ext (List.cons.inj bits).2 last)
      intro i k hit
      rw [queried] at hit
      rcases hit with ⟨rfl,rfl⟩ | h
      · exact e
      · exact rest i k h
    · intro agreement
      have e := agreement p (c p) (by rw [queried]; exact Or.inl ⟨rfl,rfl⟩)
      have rest := (ih x (spend c p)).mpr (fun i k h =>
        agreement i k (by rw [queried]; exact Or.inr h))
      unfold x at rest
      simp only [serialPlay, ← e, rest]

#print axioms span
#print axioms missing
#print axioms blocked
#print axioms pay
#print axioms alongPaths
#print axioms distinctPayments
#print axioms inStock
#print axioms fresh
#print axioms sameTrace
end TwoPaths
