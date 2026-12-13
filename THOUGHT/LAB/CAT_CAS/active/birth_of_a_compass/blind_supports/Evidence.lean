/-
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B proof.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 discover a minimum common decision from incomplete faulty calibration
BRANCH_STATUS: OPEN
OFF_MOONSHOT: anonymous categorical samples with a global corruption allowance
OFF-FRAME: resolves the addressed private setting

Prepend the eleven frozen modules in proof.py.
-/
set_option autoImplicit false
namespace Evidence
open Action Wiring

-- A pair (i,i) denotes a singleton. The three named letters are
-- distinct leaders, with any tied counts broken arbitrarily.
structure Ranked (n : Nat → Nat) (a b c : Nat) : Prop where
  ab : a ≠ b
  ac : a ≠ c
  bc : b ≠ c
  top : ∀ i, n i ≤ n a
  second : ∀ i, i ≠ a → n i ≤ n b
  third : ∀ i, i ≠ a → i ≠ b → n i ≤ n c

def hits (n : Nat → Nat) (i j : Nat) := n i + if i = j then 0 else n j

variable {n : Nat → Nat} {a b c : Nat}

theorem maximum (r : Ranked n a b c) (i j : Nat) : hits n i j ≤ n a+n b := by
  have x := r.top i
  have y := r.top j
  unfold hits
  split
  · omega
  · by_cases h : i = a
    · have bound := r.second j (by omega)
      omega
    · have bound := r.second i h
      omega

-- The other cells spend at least their local minima and can all
-- achieve those minima together. Remaining slack can be spent here.
theorem pooled (r : Ranked n a b c) (i j total others budget slack : Nat)
    (size : n a+n b ≤ total)
    (room : others+(total-(n a+n b))+slack = budget) :
    others+(total-hits n i j) ≤ budget ↔ n a+n b ≤ hits n i j+slack := by
  have h := maximum r i j
  omega

theorem possible (r : Ranked n a b c) (s slack : Nat) :
    (∃ i j, (s = i ∨ s = j) ∧ n a+n b ≤ hits n i j+slack) ↔ n b ≤ n s+slack := by
  constructor
  · rintro ⟨i,j,h,win⟩
    have x := r.top i
    have y := r.top j
    unfold hits at win
    rcases h with h|h <;> subst s <;> split at win <;> omega
  · intro h
    by_cases e : s = a
    · exact ⟨a,b,Or.inl e,by simp [hits,r.ab]⟩
    · exact ⟨a,s,Or.inr rfl,by simp [hits,Ne.symm e]; omega⟩

theorem forced (r : Ranked n a b c) (s slack : Nat) :
    (∀ i j, n a+n b ≤ hits n i j+slack → s = i ∨ s = j) ↔ n c+slack < n s := by
  constructor
  · intro h
    have one := h a b (by simp [hits,r.ab])
    rcases one with hs|hs
    · subst s
      apply Classical.byContradiction
      intro le
      have e := h b c (by simp [hits,r.bc]; omega)
      exact e.elim r.ab r.ac
    · subst s
      apply Classical.byContradiction
      intro le
      have e := h a c (by simp [hits,r.ac]; omega)
      exact e.elim (Ne.symm r.ab) r.bc
  · intro lt i j paid
    by_cases left : s = i
    · exact Or.inl left
    by_cases right : s = j
    · exact Or.inr right
    have top (k : Nat) (ne : s ≠ k) :
        n s + n k ≤ n a+n b := by simpa [hits,ne] using maximum r s k
    have xi := top i left
    have xj := top j right
    unfold hits at paid
    split at paid
    · omega
    · have two : s = a ∨ s = b := by
        by_cases e : s = a
        · exact Or.inl e
        by_cases u : s = b
        · exact Or.inr u
        have bound := r.third s e u
        omega
      by_cases e : i = a ∨ i = b
      · have bound := r.third j (by omega) (by omega)
        omega
      · have bound := r.third i (by omega) (by omega)
        omega

variable {I U W : Type} {s : Sensor W I} {r : Sensor U I}
variable {t : Plan I} {f : Nat}

def Inside (r : Sensor U I) (s : Sensor W I) :=
  ∀ u i x p, ∃ w, r u i x p = s w i x p

def Works (s : Sensor W I) (t : Plan I) (f : Nat) :=
  Fixed s t (fun _ _ _ => f+1) ∧ Equal s t f

-- Hidden calibration correlations cannot couple replies of a uniform
-- plan. Even if no world contains an entire row, pick each letter
-- from a different witness and use lockstep.
theorem localTrace (base : W) (incl : Inside r s) (ok : Works s t f)
    (u : U) (i : I) (x : Bool) (noise : List Bool) (small : errors noise ≤ f) :
    play t (fun _ => r u i x) noise = play t (fun _ => s base i x) noise := by
  let select := fun p => Classical.choose (incl u i x p)
  have e : r u i x = fun p => s (select p) i x p :=
    funext (fun p => Classical.choose_spec (incl u i x p))
  rw [e]
  exact lockstep t (fun w => s w i x) noise (ok.2 i x noise small)
    (fun _ p => select p) base

theorem transfer (base : W) (incl : Inside r s) (ok : Works s t f) :
    Works r t f := by
  constructor
  · intro u i x noise h
    rw [localTrace base incl ok u i x noise (Nat.le_of_lt_succ h)]
    exact ok.1 base i x noise h
  · intro i x noise h u z
    exact (localTrace base incl ok u i x noise h).trans
      (localTrace base incl ok z i x noise h).symm

theorem envelope (base : W) (exampleWorld : U)
    (lr : Inside r s) (rl : Inside s r) : Works s t f ↔ Works r t f :=
  ⟨transfer base lr,transfer exampleWorld rl⟩

variable [DecidableEq I] {d : Stock I} {names : List I}

-- Applies whenever a compatible world can give every exterior
-- target a common letter at each receiver. No known support cap
-- and positive observations alone allow such a world.
theorem oneLow (base : W) (hide : Private s)
    (overlap : ∀ i j, i ≠ j → Inventory.Conflict s i j)
    (bank : Fits t d) (ok : Works s t f)
    (i j : I) (low : d i = 2*f+1) (other : d j = 2*f+1) : i = j := by
  apply Classical.byContradiction
  intro ne
  exact Inventory.cover base hide bank (stable base ok.1 ok.2) i j (overlap i j ne)
    (by simp [Inventory.Thin,low]) (by simp [Inventory.Thin,other])

theorem universal (base : W) (hide : Private s)
    (overlap : ∀ i j, i ≠ j → Inventory.Conflict s i j)
    (bank : Fits t d) (ok : Works s t f) (unique : names.Nodup) :
    names.length*(2*f+2) ≤ Inventory.billOf d names + 1 := by
  have h := Inventory.accounting base hide bank (stable base ok.1 ok.2) names
  have few : Inventory.count d f names ≤ 1 := by
    let small := names.filter (Inventory.Thin d f)
    have nd : small.Nodup := unique.filter _
    have thin (i : I) (hi : i ∈ small) : d i = 2*f+1 :=
      of_decide_eq_true (List.mem_filter.mp hi).2
    change small.length ≤ 1
    cases e : small with
    | nil => simp
    | cons i rest =>
      cases rest with
      | nil => simp
      | cons j tail =>
        have eq := oneLow base hide overlap bank ok i j (thin i (by simp [e])) (thin j (by simp [e]))
        subst j
        simp [e] at nd
  omega

-- Conversely, give all receivers except one the strong reserve.
-- Sweep by private membership tests without any exterior calibration.
theorem sufficient (base : W) (markers : Ambiguous.Markers s)
    (finite : ∀ i, i ∈ names) (defaultName : I)
    (floor : ∀ i, 2*f+1 ≤ d i) (extra : ∀ i, i ≠ defaultName → 2*f+2 ≤ d i) :
    ∃ t, Fits t d ∧ Works s t f := by
  have win : Ambiguous.Win s base (fun _ _ _ => f+1) d := by
    apply Ambiguous.sweep finite markers defaultName
    · intro i
      rfl
    · intro i
      have h := floor i
      omega
    · intro i ne
      have h := extra i ne
      omega
  obtain ⟨plan,bank,same,correct⟩ := Ambiguous.realize win
  refine ⟨plan,bank,?_,?_⟩
  · intro w i x noise h
    rw [← same i x noise h w]
    exact correct i x noise h
  · intro i x noise h w z
    have hb := Nat.lt_succ_of_le h
    exact (same i x noise hb w).symm.trans (same i x noise hb z)

#print axioms maximum
#print axioms pooled
#print axioms possible
#print axioms forced
#print axioms localTrace
#print axioms transfer
#print axioms envelope
#print axioms oneLow
#print axioms universal
#print axioms sufficient
end Evidence
