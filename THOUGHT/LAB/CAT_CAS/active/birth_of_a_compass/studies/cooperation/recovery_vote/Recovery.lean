/-
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B proof.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 synthesize fault recovery from anonymous observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synthetic panels with calibrated supports and private binary markers
OFF-FRAME: resolves the addressed private setting

Prepend the peer projection stack. The informative lives are kept at
one reference wiring. A live question is required to agree at every
wiring. Peer signals here are fixed at their calibrated value.
-/
set_option autoImplicit false
namespace Recovery
open Action Wiring Inventory Projection

variable {W I : Type} [DecidableEq I]

structure Score (I : Type) where
  missed : I → Nat
  spent : I → Nat
  left : Nat

variable {s : Sensor W I} {base : W} {axis keep : I → Prop} {peers : List I}
variable {a v : Lives W I} {c : Stock I} {f : Nat} {r : Score I}
variable {p j : I} {test : Nat → Bool} {predict : I → Bool} {b : Bool}

def initial (f : Nat) : Score I := ⟨fun _ => 0, fun _ => 0, f⟩

def observe (r : Score I) (predict : I → Bool) (b : Bool) : Score I :=
  { r with missed := fun i => if predict i = b then r.missed i else r.missed i + 1 }

def poll (r : Score I) (j : I) (yes : Bool) : Score I where
  spent i := if i = j then r.spent i + 1 else r.spent i
  missed i := if i = j then r.missed i + (if yes then 0 else 1)
              else r.missed i + (if yes then 1 else 0)
  left := if yes then r.left - 1 else r.left

def turn (b yes : Bool) := if yes then !b else b

def honest (keep : I → Prop) (predict : I → Bool) (b : Bool) (i : I) :=
  keep i ∧ predict i = b

def Guard (peers : List I) (keep : I → Prop) (r : Score I) :=
  ∀ i ∈ peers, r.spent i ≤ r.missed i ∧
    (¬ keep i → r.spent i + r.left < 2*r.missed i)

def During (peers : List I) (keep : I → Prop) (predict : I → Bool)
    (b : Bool) (r : Score I) :=
  Guard peers keep r ∧
  ∀ i ∈ peers, keep i → predict i ≠ b → r.spent i < r.missed i

def Needs (peers : List I) (keep : I → Prop) (predict : I → Bool)
    (b : Bool) (r : Score I) (j : I) :=
  j ∈ peers ∧ keep j ∧ predict j ≠ b ∧ 2*r.missed j ≤ r.spent j + r.left

omit [DecidableEq I] in
theorem beginVote (valid : Guard peers keep r) (predict : I → Bool) (b : Bool) :
    During peers keep predict b (observe r predict b) := by
  constructor
  · intro i hi
    have h := valid i hi
    refine ⟨?_,?_⟩
    · simp only [observe]; split <;> omega
    intro out
    have k := h.2 out
    simp only [observe]; split <;> omega
  · intro i hi _ opposed
    have h := (valid i hi).1
    simp [observe,opposed]; omega

omit [DecidableEq I] in
theorem available (valid : During peers keep predict b r)
    (need : Needs peers keep predict b r j) :
    r.spent j + 2 ≤ r.left ∧ r.missed j < r.left := by
  have h := valid.2 j need.1 need.2.1 need.2.2.1
  have k := need.2.2.2
  omega

theorem nextVote (valid : During peers keep predict b r)
    (need : Needs peers keep predict b r j) (yes : Bool) :
    During peers keep predict (turn b yes) (poll r j yes) := by
  have tight := valid.2 j need.1 need.2.1 need.2.2.1
  constructor
  · intro i hi
    by_cases eq : i = j
    · subst i
      have here := need.2.1
      cases yes <;> simp [poll,here] <;> omega
    · have h := valid.1 i hi
      refine ⟨?_,?_⟩
      · cases yes <;> simp [poll,eq] <;> omega
      intro out
      have k := h.2 out
      cases yes <;> simp [poll,eq] <;> omega
  · intro i hi ki opp
    cases yes
    · have h := valid.2 i hi ki opp
      by_cases eq : i = j <;> simp [poll,eq] <;> omega
    · have ne : i ≠ j := by
        rintro rfl
        have old := need.2.2.1
        cases b <;> cases h : predict i <;> simp_all [turn]
      have h := (valid.1 i hi).1
      simp [poll,ne]; omega

omit [DecidableEq I] in
theorem commitVote (valid : During peers keep predict b r)
    (done : ¬ ∃ i, Needs peers keep predict b r i) :
    Guard peers (honest keep predict b) r := by
  intro i hi
  have h := valid.1 i hi
  refine ⟨h.1,?_⟩
  intro gone
  by_cases k : keep i
  · have diff : predict i ≠ b := fun e => gone ⟨k,e⟩
    exact Nat.lt_of_not_ge (fun e => done ⟨i,hi,k,diff,e⟩)
  exact h.2 k

def fuel (peers : List I) (f : Nat) (r : Score I) :=
  (peers.map fun i => f - r.spent i).sum

theorem decreased (xs : List I) (yes : Bool) (small : r.spent j < f) :
    fuel xs f (poll r j yes) + (if j ∈ xs then 1 else 0) ≤ fuel xs f r := by
  induction xs with
  | nil => simp [fuel]
  | cons i xs ih =>
    unfold fuel at *
    by_cases equal : i = j
    · subst i
      simp [poll] at *
      split at ih <;> omega
    · simp only [List.map_cons,List.sum_cons,List.mem_cons,Ne.symm equal,false_or]
      simp only [poll,ite_eq_right equal] at ih ⊢
      omega

-- Physical informative lives can never exceed either the projected
-- lives or the remaining global allowance plus one.
def Capped (axis : I → Prop) (base : W) (f : Nat) (r : Score I) (a v : Lives W I) :=
  r.left ≤ f ∧ ∀ i, axis i → ∀ x,
    a base i x ≤ v base i x ∧ a base i x ≤ r.left+1

def pay (a : Lives W I) (yes : Bool) : Lives W I :=
  fun w i x => if yes then a w i x - 1 else a w i x

omit [DecidableEq I] in
theorem forward (h : Capped axis base f r a v) (s : Sensor W I) (p : I)
    (test : Nat → Bool) (predict : I → Bool) (b : Bool) :
    Capped axis base f (observe r predict b) (update s a p test b) (update s v p test b) := by
  refine ⟨h.1,?_⟩
  intro i hi x
  have k := h.2 i hi x
  simp only [observe, update]
  split <;> omega

-- A yes costs every informative label a life, enough to justify a
-- reversal even when the raw reading had agreed with that label.
theorem reverse (h : Capped axis base f r a (update s v p test b)) (j : I) (yes : Bool) :
    Capped axis base f (poll r j yes) (pay a yes) (update s v p test (turn b yes)) := by
  have cap := h.1
  cases yes
  · simpa [turn,poll,pay,Capped] using h
  · constructor
    · simp [poll]; omega
    intro i hi x
    have k := h.2 i hi x
    simp only [pay, poll, turn, update, ite_true] at k ⊢
    split at k <;> split <;> omega

-- A certified strategy can stop only at a paid private endgame.
-- All stock figures on peers count actual previous membership checks.
inductive Ready (s : Sensor W I) (base : W) (axis : I → Prop) (peers : List I)
    (f : Nat) : Lives W I → Stock I → Score I → Prop
  | fixed {a : Lives W I} {c : Stock I} {r : Score I} (i : I) (x : Bool)
      (single : ∀ j, axis j → ∀ y, 0 < a base j y →
        (i,x) = (j,y) ∧ a base j y ≤ r.left+1)
      (room : ∀ j ∈ peers, r.missed j ≤ f →
        r.spent j + 2*(f-r.missed j) + r.left + 2 ≤ 2*f+1) :
      Ready s base axis peers f a c r
  | ordinary {a : Lives W I} {c : Stock I} {r : Score I} (last : I)
      (none : ∀ j, axis j → ∀ y, a base j y = 0)
      (room : ∀ j ∈ peers, r.missed j ≤ f →
        r.spent j + 2*(f-r.missed j) + (if j = last then 1 else 2) ≤ 2*f+1) :
      Ready s base axis peers f a c r
  | ask {a : Lives W I} {c : Stock I} {r : Score I}
      (p : I) (test : Nat → Bool) (use : axis p) (stock : 0 < c p)
      (constant : ∀ j, axis j → ∀ x, 0 < a base j x → ∀ w,
        test (s base j x p) = test (s w j x p))
      (both : ∀ y, Ready s base axis peers f (update s a p test y) (spend c p)
        (observe r (fun i => test (s base i false p)) y)) :
      Ready s base axis peers f a c r
  | checkPeer {a : Lives W I} {c : Stock I} {r : Score I}
      (j : I) (peer : j ∈ peers) (stock : r.spent j + 2 ≤ f)
      (both : ∀ yes, Ready s base axis peers f (pay a yes) c (poll r j yes)) :
      Ready s base axis peers f a c r

-- Any eligible opposing peer works. The sum of unused allowances
-- decreases regardless of how often the tentative bit changes.
theorem process (valid : During peers keep predict b r)
    (cap : Capped axis base f r a (update s v p test b))
    (next : ∀ y u z,
      Guard peers (honest keep predict y) z →
      Capped axis base f z u (update s v p test y) → Ready s base axis peers f u c z) :
    Ready s base axis peers f a c r := by
  suffices ∀ k, fuel peers f r ≤ k → Ready s base axis peers f a c r from
    this _ (Nat.le_refl _)
  intro k
  induction k generalizing r a b with
  | zero =>
    intro none
    refine next b _ _ (commitVote valid ?_) cap
    rintro ⟨i,need⟩
    have h := (available valid need).1
    have hi := need.1
    have left := cap.1
    have drop := decreased (r := r) peers true (show r.spent i < f by omega)
    simp only [hi,ite_true] at drop
    omega
  | succ k ih =>
    intro room
    by_cases some : ∃ j, Needs peers keep predict b r j
    · obtain ⟨j,need⟩ := some
      have h := (available valid need).1
      have hj := need.1
      have left := cap.1
      apply Ready.checkPeer j hj (by omega)
      intro yes
      have drop := decreased (r := r) peers yes (show r.spent j < f by omega)
      simp only [hj,ite_true] at drop
      exact ih (nextVote valid need yes) (reverse cap j yes) (by omega)
    exact next b _ _ (commitVote valid some) cap

theorem lift (view : View s base axis v c keep)
    (side : ∀ i ∈ peers, ¬ axis i)
    (subset : ∀ j, keep j → j ∈ peers)
    (valid : Guard peers keep r) (cap : Capped axis base f r a v) :
    Ready s base axis peers f a c r := by
  induction view generalizing r a with
  | @stop u d k i x label others =>
    by_cases owner : axis i
    · apply Ready.fixed i x
      · intro j aj y alive
        have h := cap.2 j aj y
        exact ⟨label j aj y (by omega),h.2⟩
      intro j hj feasible
      have gone : ¬ k j := fun kept => side j hj ((others j kept) ▸ owner)
      have h := (valid j hj).2 gone
      omega
    · apply Ready.ordinary i
      · intro j aj y
        apply Nat.eq_zero_of_not_pos
        intro live
        have h := cap.2 j aj y
        have eq : i = j := congrArg Prod.fst (label j aj y (by omega))
        exact owner (eq.symm ▸ aj)
      intro j hj feasible
      have h := valid j hj
      split
      · omega
      · rename_i ne
        have k := h.2 (fun keep => ne (others _ keep).symm)
        omega
  | @ask u d k p test use stock constant both ih =>
    refine Ready.ask p test use stock ?_ ?_
    · intro j aj x live w
      have h := cap.2 j aj x
      exact constant j aj x (by omega) w
    · intro raw
      let expected := fun i => test (s base i false p)
      apply process (beginVote valid expected raw) (forward cap _ _ _ _ _)
      intro y u' z guard cap'
      exact ih y (fun j kept => subset j kept.1) guard cap'

-- The projected tree need not be optimal or have any fixed schedule.
theorem compile (axis : I → Prop) (peers : List I) (f : Nat)
    (side : ∀ i ∈ peers, ¬ axis i)
    (view : View s base axis (fun _ _ _ => f+1) c (fun j => j ∈ peers)) :
    Ready s base axis peers f (fun _ _ _ => f+1) c (initial f) := by
  apply lift view side (fun _ h => h)
  · intro i hi; simp [initial,hi]
  · simp [Capped,initial]

theorem normalize (base : W) (hide : Private s) (axis : I → Prop)
    (flat : Flat s base axis) (peers : List I)
    (exactList : ∀ i, i ∈ peers ↔ ¬ axis i ∧ c i = 2*f+1)
    {t : Plan I} (bank : Fits t c)
    (ok : Fixed s t (fun _ _ _ => f+1)) (same : Equal s t f) :
    Ready s base axis peers f (fun _ _ _ => f+1) c (initial f) := by
  have h := necessary base hide axis flat bank ok same
  apply lift h (fun i hi => ((exactList i).mp hi).1)
    (fun i hi => (exactList i).mpr hi)
  · intro i hi
    have k := (exactList i).mp hi
    simp [initial,k]
  · simp [Capped,initial]

#print axioms beginVote
#print axioms available
#print axioms nextVote
#print axioms commitVote
#print axioms decreased
#print axioms forward
#print axioms reverse
#print axioms process
#print axioms lift
#print axioms compile
#print axioms normalize
end Recovery
