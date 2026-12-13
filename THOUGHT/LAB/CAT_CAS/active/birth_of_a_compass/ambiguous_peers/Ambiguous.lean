/-
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B proof.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 recover a common decision through ambiguous observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: calibrated anonymous finite panels, private markers and faulty replies
OFF-FRAME: resolves the addressed private setting

Prepend the nine frozen modules listed in proof.py.
-/
set_option autoImplicit false
namespace Ambiguous
open Action Wiring Inventory

variable {W I : Type} [DecidableEq I]
variable {s : Sensor W I} {v : Lives W I} {base : W}
variable {p : I} {c : Stock I} {t : Plan I} {f : Nat}
variable {test : Nat → Bool} {next : Bool → Plan I}

def Cliques (s : Sensor W I) (axis : I → Prop) :=
  ∀ p, ¬ axis p → ∀ i, i ≠ p → ∀ j, j ≠ p → ∃ w u, s w i false p = s u j false p

-- An ordinary test must have the same bit for all live external settings,
-- even when no letter is common to them all.
omit [DecidableEq I] in
theorem agree (hide : Private s) {axis : I → Prop} (common : Cliques s axis) (ne : ¬ axis p)
    (same : Uniform s base (.ask p test next) v) :
    ∃ b, ∀ i, i ≠ p → ∀ x, 0 < v base i x → test (s base i x p) = b := by
  have keep (i : I) (ip : i ≠ p) (x : Bool) (h : 0 < v base i x) (w : W) :
      test (s base i x p) = test (s w i false p) := by
    rw [firstBit same i x h w]
    cases x
    · rfl
    · rw [hide w i p ip]
  by_cases live : ∃ j, j ≠ p ∧ ∃ y, 0 < v base j y
  · obtain ⟨j,jp,y,hj⟩ := live
    refine ⟨test (s base j y p),?_⟩
    intro i ip x hi
    obtain ⟨w,u,eq⟩ := common p ne i ip j jp
    exact (keep i ip x hi w).trans ((congrArg test eq).trans (keep j jp y hj u).symm)
  · exact ⟨false,fun i ip x hi => False.elim (live ⟨i,ip,x,hi⟩)⟩


-- Informative settings keep their fault lives. An ordinary peer only
-- needs a place on its one honest path. Off that path the question
-- tree can stop tracking it. No geometric assumptions enter this game.
inductive View (s : Sensor W I) (base : W) (axis : I → Prop) :
    Lives W I → Stock I → (I → Prop) → Prop
  | stop {u : Lives W I} {d : Stock I} {keep : I → Prop} (i : I) (x : Bool)
      (label : ∀ j, axis j → ∀ y, 0 < u base j y → (i,x) = (j,y))
      (others : ∀ j, keep j → i = j) : View s base axis u d keep
  | ask {u : Lives W I} {d : Stock I} {keep : I → Prop} (p : I) (test : Nat → Bool) (use : axis p) (haveStock : 0 < d p)
      (constant : ∀ j, axis j → ∀ x, 0 < u base j x → ∀ w,
        test (s base j x p) = test (s w j x p))
      (steady : ∀ j, keep j → ∀ w, test (s base j false p) = test (s w j false p))
      (next : ∀ b, View s base axis (update s u p test b) (spend d p)
        (fun j => keep j ∧ test (s base j false p) = b)) : View s base axis u d keep

-- Project an arbitrary interleaved tree by taking the exterior
-- answer on all ordinary questions, even those at a charged peer.
theorem reduce (hide : Private s) (axis : I → Prop) (flat : Cliques s axis)
    (bank : Fits t c) (ok : Fixed s t v) (same : Uniform s base t v)
    (u : Lives W I) (d : Stock I) (keep : I → Prop)
    (lives : ∀ i, axis i → ∀ x, u base i x = v base i x)
    (stock : ∀ i, axis i → d i = c i)
    (peer : ∀ j, keep j → ¬ axis j ∧ c j < v base j false + v base j true) :
    View s base axis u d keep := by
  induction t generalizing c v u d keep with
  | done i x =>
    refine View.stop i x ?_ ?_
    · intro j aj y live
      rw [lives j aj y] at live
      exact ok base j y [] live
    · intro j kj
      rcases alive _ _ _ (peer j kj).2 with h | h
      · exact congrArg Prod.fst (ok base j false [] h)
      · exact congrArg Prod.fst (ok base j true [] h)
  | ask p test next ih =>
    have child := fun b => ih b (bank.2 b) (fixedStep ok b) (uniformStep same b)
    have valid := fun b => realizable _ (bank.2 b) (fixedStep ok b)
    by_cases use : axis p
    · refine View.ask p test use (by rw [stock p use]; exact bank.1) ?_ ?_ ?_
      · intro j aj x live w
        rw [lives j aj x] at live
        exact firstBit same j x live w
      · intro j kj
        have k := peer j kj
        have ne : j ≠ p := fun e => k.1 (e.symm ▸ use)
        exact exterior hide same j ne k.2
      · intro b
        apply child b
        · intro i ai x
          simp only [update,lives i ai x]
        · intro i ai
          simp only [spend,stock i ai]
        · intro j h
          have k := peer j h.1
          exact ⟨k.1, preserve hide bank.1 valid base j k.2 b (fun _ => h.2)⟩
    obtain ⟨b,common⟩ := agree hide flat use same
    apply child b
    · intro i ai x
      have ne : i ≠ p := fun e => use (e ▸ ai)
      by_cases h : 0 < v base i x
      · simp [update,common i ne x h,lives i ai x]
      · simp [update,lives i ai x,Nat.eq_zero_of_not_pos h]
    · intro i ai
      have ne : i ≠ p := fun e => use (e ▸ ai)
      simp [spend,ne,stock i ai]
    · intro j h
      have k := peer j h
      exact ⟨k.1, preserve hide bank.1 valid base j k.2 b (by
        intro ne
        rcases alive _ _ _ k.2 with a | a
        · exact common j ne false a
        · rw [hide base j p ne]
          exact common j ne true a)⟩

theorem necessary (base : W) (hide : Private s) (axis : I → Prop)
    (flat : Cliques s axis) (bank : Fits t c)
    (ok : Fixed s t (fun _ _ _ => f+1)) (same : Equal s t f) :
    View s base axis (fun _ _ _ => f+1) c (fun i => ¬ axis i ∧ c i = 2*f+1) := by
  have u : Uniform s base t (fun _ _ _ => f+1) :=
    fun i x noise h w => same i x noise (Nat.le_of_lt_succ h) base w
  apply reduce hide axis flat bank ok u
  · intros; rfl
  · intros; rfl
  · intro j h
    exact ⟨h.1, by omega⟩

-- A physical plan follows one reference world. Every asked predicate
-- must give the same bit on the entire support of every live label.
inductive Win (s : Sensor W I) (base : W) : Lives W I → Stock I → Prop
  | done {a c} (i : I) (x : Bool)
      (one : ∀ j y, 0 < a base j y → (i,x) = (j,y)) : Win s base a c
  | ask {a c} (p : I) (test : Nat → Bool) (paid : 0 < c p)
      (same : ∀ j x, 0 < a base j x → ∀ w, test (s base j x p) = test (s w j x p))
      (both : ∀ y, Win s base (update s a p test y) (spend c p)) : Win s base a c

theorem realize (ok : Win s base v c) :
    ∃ t, Fits t c ∧ Uniform s base t v ∧
      ∀ i x noise, errors noise < v base i x →
        (play t (fun _ => s base i x) noise).2 = (i,x) := by
  induction ok with
  | done i x one =>
    exact ⟨.done i x, trivial, fun _ _ _ _ _ => rfl,
      fun j y _ h => one j y (Nat.zero_lt_of_lt h)⟩
  | @ask a c p test paid same _ ih =>
    let branch := fun b => Classical.choose (ih b)
    have spec := fun b => Classical.choose_spec (ih b)
    have budget (i : I) (x : Bool) (noise : List Bool)
        (h : errors noise < a base i x) :
        errors noise.tail < update s a p test
          (xor (test (s base i x p)) (noise.headD false)) base i x := by
      cases noise with
      | nil => simp [update,errors] at h ⊢; exact h
      | cons b bs =>
        cases b <;> cases e : test (s base i x p) <;>
          simp [update,errors,e] at h ⊢ <;> omega
    refine ⟨.ask p test branch, ⟨paid,fun b => (spec b).1⟩,?_,?_⟩
    · intro i x noise h w
      have tail := (spec _).2.1 i x _ (budget i x noise h) w
      simp only [play, ← same i x (Nat.zero_lt_of_lt h) w, branch, tail]
    · intro i x noise h
      exact (spec _).2.2 i x _ (budget i x noise h)

def Markers (s : Sensor W I) :=
  (∀ p, ∃ test : Nat → Bool, ∀ w i x, test (s w i x p) = decide (i = p)) ∧
  (∀ p, ∃ test : Nat → Bool, ∀ w x, test (s w p x p) = x)

variable {xs : List I}

theorem decrease (xs : List I) (paid : 0 < c p) :
    (xs.map (spend c p)).sum + (if p ∈ xs then 1 else 0) ≤ (xs.map c).sum := by
  induction xs with
  | nil => simp
  | cons j ys ih =>
    by_cases h : j = p
    · subst j
      simp only [List.map_cons,List.sum_cons,List.mem_cons, true_or,
        eq_self, ite_true]
      simp [spend] at ih ⊢
      omega
    · simp only [List.map_cons,List.sum_cons,List.mem_cons, Ne.symm h, false_or]
      rw [show spend c p j = c j by simp [spend,h]]
      omega

theorem stockInduct (finite : ∀ i, i ∈ xs) (P : Stock I → Prop)
    (step : ∀ c, (∀ p, 0 < c p → P (spend c p)) → P c) (c : Stock I) : P c := by
  suffices aux : ∀ n, ∀ d, (xs.map d).sum ≤ n → P d from aux _ c (Nat.le_refl _)
  intro n
  induction n using Nat.strongRecOn with
  | ind n ih =>
    intro d h
    apply step
    intro p paid
    have k := decrease xs paid
    simp only [finite p,ite_true] at k
    exact ih _ (show (xs.map (spend d p)).sum < n by omega) _ (Nat.le_refl _)

-- Finish a single family with the two remaining private error budgets.
theorem solo (finite : ∀ i, i ∈ xs) (markers : Markers s)
    (only : ∀ i x, 0 < v base i x → i = p)
    (room : v base p false + v base p true ≤ c p + 1) : Win s base v c := by
  induction c using stockInduct finite generalizing v with
  | step c ih =>
    by_cases a : 0 < v base p false
    · by_cases b : 0 < v base p true
      · have paid : 0 < c p := by omega
        obtain ⟨t,read⟩ := markers.2 p
        refine Win.ask p t paid ?_ ?_
        · intro i x h w
          rw [only i x h,read,read]
        · intro y
          apply ih p paid
          · intro i x h
            apply only i x
            unfold update at h
            split at h <;> omega
          · cases y <;> simp [update,spend,read] <;> omega
      · apply Win.done p false
        intro i x h
        have e := only i x h
        subst i
        cases x
        · rfl
        · contradiction
    · apply Win.done p true
      intro i x h
      have e := only i x h
      subst i
      cases x
      · contradiction
      · rfl

def Paired (base : W) (a : Lives W I) := ∀ i, a base i false = a base i true

theorem sweep (finite : ∀ i, i ∈ xs) (markers : Markers s) (p : I)
    (pair : Paired base v)
    (weak : ∀ i, 2*v base i false ≤ c i + 1)
    (strong : ∀ i, i ≠ p → 2*v base i false ≤ c i) : Win s base v c := by
  induction c using stockInduct finite generalizing p v with
  | step c ih =>
    by_cases opp : ∃ j, j ≠ p ∧ 0 < v base j false
    · obtain ⟨j,ne,hj⟩ := opp
      have hj' := strong j ne
      have paid : 0 < c j := by omega
      obtain ⟨t,mem⟩ := markers.1 j
      refine Win.ask j t paid (fun i x _ w => by rw [mem,mem]) ?_
      intro b
      apply ih j paid (if b then j else p)
      · intro i
        simp [update,mem,pair i]
      · intro i
        have h := weak i
        by_cases e : i = j
        · subst i
          cases b <;> simp [update,mem,spend] <;> omega
        · cases b <;> simp [update,mem,spend,e] <;> omega
      · intro i hi
        cases b
        · have h := strong i hi
          by_cases e : i = j <;> simp [update,mem,spend,e] <;> omega
        · have h := weak i
          have e : i ≠ j := hi
          simp [update,mem,spend,e]
          omega
    · apply solo finite markers (p := p)
      · intro i x h
        apply Classical.byContradiction
        intro ne
        apply opp
        refine ⟨i,ne,?_⟩
        cases x
        · exact h
        · rw [pair i]
          exact h
      · have h := weak p
        rw [← pair p]
        omega

variable {axis keep : I → Prop} {u a : Lives W I} {d : Stock I}

-- Physical lives at observers are bounded above by the projected game.
-- A live ordinary rival still has its honest path and enough private stock.
structure Safe (base : W) (axis keep : I → Prop)
    (u : Lives W I) (d : Stock I) (a : Lives W I) (c : Stock I) : Prop where
  bank : ∀ i, axis i → d i ≤ c i
  bound : ∀ i, axis i → ∀ x, a base i x ≤ u base i x
  pair : ∀ i, ¬ axis i → a base i false = a base i true
  weak : ∀ i, ¬ axis i → 2*a base i false ≤ c i + 1
  path : ∀ i, ¬ axis i → 0 < a base i false → keep i

-- After a provisional answer every opponent has an extra copy.
-- A positive membership reply pays for switching the projected edge.
theorem arbitrate (finite : ∀ i, i ∈ xs) (markers : Markers s)
    (p : I) (test : Nat → Bool) (y : Bool)
    (commit : ∀ b a c, Safe base axis (fun j => keep j ∧ test (s base j false p) = b)
      (update s u p test b) d a c → Win s base a c)
    (safe : Safe base axis keep (update s u p test y) d a c)
    (strong : ∀ i, ¬ axis i → test (s base i false p) ≠ y → 2*a base i false ≤ c i) :
    Win s base a c := by
  induction c using stockInduct finite generalizing a y with
  | step c ih =>
    by_cases opp : ∃ i, ¬ axis i ∧ test (s base i false p) ≠ y ∧ 0 < a base i false
    · obtain ⟨j,off,diff,live⟩ := opp
      have extra := strong j off diff
      have paid : 0 < c j := by omega
      obtain ⟨t,mem⟩ := markers.1 j
      refine Win.ask j t paid (fun i x _ w => by rw [mem,mem]) ?_
      intro b
      apply ih j paid (if b then !y else y)
      · constructor
        · intro i hi
          have ne : i ≠ j := fun e => off (e ▸ hi)
          simpa [spend,ne] using safe.bank i hi
        · intro i hi x
          have ne : i ≠ j := fun e => off (e ▸ hi)
          have h := safe.bound i hi x
          cases b
          · simpa [update,mem,ne] using h
          · simp only [update] at h
            simp [update,mem,ne]
            split at h <;> split <;> omega
        · intro i hi
          simp [update,mem,safe.pair i hi]
        · intro i hi
          have h := safe.weak i hi
          by_cases e : i = j
          · subst i
            cases b <;> simp [update,mem,spend] <;> omega
          · cases b <;> simp [update,mem,spend,e] <;> omega
        · intro i hi h
          apply safe.path i hi
          unfold update at h
          split at h <;> omega
      · intro i hi e
        cases b
        · have h := strong i hi e
          by_cases eq : i = j <;> simp [update,mem,spend,eq] <;> omega
        · have ne : i ≠ j := by
            intro eq
            subst i
            cases y <;> cases w : test (s base j false p) <;> simp [w] at diff e
          have h := safe.weak i hi
          simp [update,mem,spend,ne]
          omega
    · apply commit y
      refine ⟨safe.bank,safe.bound,safe.pair,safe.weak,?_⟩
      intro i hi live
      exact ⟨safe.path i hi live, Classical.byContradiction (fun e => opp ⟨i,hi,e,live⟩)⟩

theorem lift (finite : ∀ i, i ∈ xs) (markers : Markers s) (hide : Private s)
    (tree : View s base axis u d keep) (ordinary : ∀ i, keep i → ¬ axis i)
    (safe : Safe base axis keep u d a c) : Win s base a c := by
  induction tree generalizing a c with
  | stop i x label others =>
    have only (j : I) (y : Bool) (h : 0 < a base j y) : j = i := by
      by_cases aj : axis j
      · exact (congrArg Prod.fst (label j aj y (Nat.lt_of_lt_of_le h (safe.bound j aj y)))).symm
      · apply Eq.symm
        apply others
        apply safe.path j aj
        cases y
        · exact h
        · rwa [safe.pair j aj]
    by_cases ai : axis i
    · apply Win.done i x
      intro j y h
      have e := only j y h
      subst j
      exact label i ai y (Nat.lt_of_lt_of_le h (safe.bound i ai y))
    · apply solo finite markers only
      have h := safe.weak i ai
      rw [← safe.pair i ai]
      omega
  | @ask u d keep p test ap paid constant steady _ ih =>
    have ne (j : I) (aj : ¬ axis j) : j ≠ p := fun e => aj (e.symm ▸ ap)
    refine Win.ask p test (Nat.lt_of_lt_of_le paid (safe.bank p ap)) ?_ ?_
    · intro i x live w
      by_cases ai : axis i
      · exact constant i ai x (Nat.lt_of_lt_of_le live (safe.bound i ai x)) w
      · have h : 0 < a base i false := by
          cases x
          · exact live
          · rwa [safe.pair i ai]
        have eq := steady i (safe.path i ai h) w
        cases x
        · exact eq
        · rwa [← hide base i p (ne i ai),← hide w i p (ne i ai)]
    · intro b
      apply arbitrate finite markers p test b (u := u) (d := spend d p)
        (axis := axis) (keep := keep)
      · intro z a' c' state
        exact ih z (fun i h => ordinary i h.1) state
      · constructor
        · intro i ai
          have h := safe.bank i ai
          simp only [spend]
          split <;> omega
        · intro i ai x
          have h := safe.bound i ai x
          simp only [update]
          split <;> omega
        · intro i ai
          rw [update,update,hide base i p (ne i ai),safe.pair i ai]
        · intro i ai
          have h := safe.weak i ai
          simp [update,spend,ne i ai]
          split <;> omega
        · intro i ai h
          apply safe.path i ai
          unfold update at h
          split at h <;> omega
      · intro i ai diff
        have h := safe.weak i ai
        simp [update,spend,ne i ai,diff]
        omega

-- Screen any high ordinary rival. A positive answer turns everyone
-- else into a strong rival, allowing the private sweep immediately.
theorem screen (finite : ∀ i, i ∈ xs) (markers : Markers s) (hide : Private s)
    (tree : View s base axis u d keep) (ordinary : ∀ i, keep i → ¬ axis i)
    (pair : Paired base a)
    (weak : ∀ i, 2*a base i false ≤ c i + 1)
    (strong : ∀ i, ¬ axis i → ¬ keep i → 2*a base i false ≤ c i)
    (bank : ∀ i, axis i → d i ≤ c i)
    (bound : ∀ i, axis i → ∀ x, a base i x ≤ u base i x) : Win s base a c := by
  induction c using stockInduct finite generalizing a with
  | step c ih =>
    by_cases opp : ∃ j, ¬ axis j ∧ ¬ keep j ∧ 0 < a base j false
    · obtain ⟨j,off,high,live⟩ := opp
      have extra := strong j off high
      have paid : 0 < c j := by omega
      obtain ⟨t,mem⟩ := markers.1 j
      have equal (b : Bool) : Paired base (update s a j t b) := by
        intro i
        simp [update,mem,pair i]
      have room (b : Bool) (i : I) :
          2*update s a j t b base i false ≤ spend c j i + 1 := by
        have h := weak i
        by_cases e : i = j
        · subst i
          cases b <;> simp [update,mem,spend] <;> omega
        · cases b <;> simp [update,mem,spend,e] <;> omega
      refine Win.ask j t paid (fun i x _ w => by rw [mem,mem]) ?_
      intro b
      cases b
      · apply ih j paid (equal false) (room false)
        · intro i hi ki
          have h := strong i hi ki
          by_cases e : i = j <;> simp [update,mem,spend,e] <;> omega
        · intro i hi
          have e : i ≠ j := fun e => off (e ▸ hi)
          simpa [spend,e] using bank i hi
        · intro i hi x
          have e : i ≠ j := fun e => off (e ▸ hi)
          simpa [update,mem,e] using bound i hi x
      · apply sweep finite markers j (equal true) (room true)
        intro i hi
        have h := weak i
        simp [update,mem,spend,hi]
        omega
    · apply lift finite markers hide tree ordinary
      refine ⟨bank,bound,fun i _ => pair i,fun i _ => weak i,?_⟩
      intro i hi live
      exact Classical.byContradiction (fun e => opp ⟨i,hi,e,live⟩)

-- Pointwise in the entire stock vector. No optimization or algorithm
-- for finding a View is assumed.
theorem equivalence (base : W) (finite : ∀ i, i ∈ xs)
    (markers : Markers s) (hide : Private s) (cliques : Cliques s axis) :
    (∃ t, Fits t c ∧ Fixed s t (fun _ _ _ => f+1) ∧ Equal s t f) ↔
    (∀ i, 2*f+1 ≤ c i) ∧
    View s base axis (fun _ _ _ => f+1) c (fun i => ¬ axis i ∧ c i = 2*f+1) := by
  constructor
  · rintro ⟨plan,bank,ok,same⟩
    refine ⟨?_,necessary base hide axis cliques bank ok same⟩
    intro i
    have h := demand hide (realizable _ bank ok) base i (Nat.succ_pos f) (Nat.succ_pos f)
    omega
  · rintro ⟨floor,tree⟩
    have win : Win s base (fun _ _ _ => f+1) c := by
      apply screen finite markers hide tree (fun _ h => h.1)
      · intro i
        rfl
      · intro i
        have h := floor i
        omega
      · intro i hi large
        have h := floor i
        have ne : c i ≠ 2*f+1 := fun e => large ⟨hi,e⟩
        omega
      · intro i _
        exact Nat.le_refl _
      · intro i _ x
        exact Nat.le_refl _
    obtain ⟨plan,bank,same,ok⟩ := realize win
    refine ⟨plan,bank,?_,?_⟩
    · intro w i x noise h
      rw [← same i x noise h w]
      exact ok i x noise h
    · intro i x noise h w z
      have hb := Nat.lt_succ_of_le h
      exact (same i x noise hb w).symm.trans (same i x noise hb z)

#print axioms agree
#print axioms reduce
#print axioms necessary
#print axioms realize
#print axioms decrease
#print axioms stockInduct
#print axioms solo
#print axioms sweep
#print axioms arbitrate
#print axioms lift
#print axioms screen
#print axioms equivalence
end Ambiguous
