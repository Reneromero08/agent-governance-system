/-
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B proof.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 separate quoting, placing and using a minimum observer bank
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synthetic binary hierarchies with local frequency lists and reliable calibration
An adaptive deployment decision must name a family and one private
setting. The consistent wiring may stay unknown even at a leaf.
-/
set_option autoImplicit false
namespace Action

abbrev Lives (W I : Type) := W → I → Bool → Nat
abbrev Stock (I : Type) := I → Nat
abbrev Sensor (W I : Type) := W → I → Bool → I → Nat

variable {W I : Type} [DecidableEq I]

def spend (c : Stock I) (p : I) : Stock I := fun j => if j = p then c j - 1 else c j

def update (s : Sensor W I) (v : Lives W I) (p : I) (test : Nat → Bool) (bit : Bool) :
    Lives W I := fun w i x => if test (s w i x p) = bit then v w i x else v w i x - 1

inductive Can (s : Sensor W I) : Lives W I → Stock I → Prop
  | done {v c} (unique : ∀ w i x u j y, 0 < v w i x → 0 < v u j y → i = j ∧ x = y) : Can s v c
  | ask {v c} (p : I) (test : Nat → Bool) (used : 0 < c p)
      (both : ∀ b, Can s (update s v p test b) (spend c p)) : Can s v c

def Private (s : Sensor W I) :=
  ∀ w i p, i ≠ p → s w i false p = s w i true p

def Overlap (s : Sensor W I) (w : W) (i : I) (u : W) (j : I) :=
  ∀ p, i ≠ p → j ≠ p → s w i false p = s u j false p

variable {s : Sensor W I} {v : Lives W I} {c : Stock I}

theorem demand (hide : Private s) (ok : Can s v c) (w : W) (i : I)
    (ha : 0 < v w i false) (hb : 0 < v w i true) :
    v w i false + v w i true ≤ c i + 1 := by
  induction ok with
  | done unique => have h := (unique _ _ _ _ _ _ ha hb).2; cases h
  | @ask v c p test used _ ih =>
    by_cases eq : test (s w i false p) = test (s w i true p)
    · specialize ih (test (s w i true p))
      simp [update, eq, spend] at ih
      split at ih <;> specialize ih ha hb <;> omega
    · have hit : i = p := by
        apply Classical.byContradiction
        exact fun ne => eq (congrArg test (hide w i p ne))
      subst p
      by_cases big : 1 < v w i false
      · specialize ih (test (s w i true i))
        simp [update, eq, spend] at ih
        omega
      · by_cases other : 1 < v w i true
        · specialize ih (test (s w i false i))
          simp [update, Ne.symm eq, spend] at ih
          omega
        · omega

theorem preserve (hide : Private s) {p : I} {test : Nat → Bool} (used : 0 < c p)
    (both : ∀ b, Can s (update s v p test b) (spend c p))
    (w : W) (i : I) (small : c i < v w i false + v w i true)
    (bit : Bool) (honest : i ≠ p → test (s w i false p) = bit) :
    spend c p i < update s v p test bit w i false + update s v p test bit w i true := by
  by_cases hit : i = p
  · subst p
    by_cases eq : test (s w i false i) = test (s w i true i)
    · have absent : v w i false = 0 ∨ v w i true = 0 := by
        have need := demand hide (both (test (s w i true i))) w i
        simp [update, eq, spend] at need
        omega
      simp [update, eq, spend]
      split <;> omega
    · simp [update, spend]
      cases bit <;> cases ha : test (s w i false i) <;> cases hb : test (s w i true i) <;>
        simp [ha, hb] at eq ⊢ <;> omega
  · simpa [update, spend, hit, ← hide w i p hit, honest hit] using small

theorem conflict (hide : Private s) (ok : Can s v c)
    (w : W) (i : I) (u : W) (j : I) (diff : i ≠ j) (same : Overlap s w i u j)
    (a : c i < v w i false + v w i true) (b : c j < v u j false + v u j true) : False := by
  induction ok with
  | @done v c unique =>
    have ha : ∃ x, 0 < v w i x := by
      by_cases h : 0 < v w i true
      · exact ⟨true, h⟩
      · exact ⟨false, by omega⟩
    have hb : ∃ y, 0 < v u j y := by
      by_cases h : 0 < v u j true
      · exact ⟨true, h⟩
      · exact ⟨false, by omega⟩
    obtain ⟨x, hx⟩ := ha
    obtain ⟨y, hy⟩ := hb
    exact diff (unique _ _ _ _ _ _ hx hy).1
  | @ask v c p test used both ih =>
    let bit := if i = p then test (s u j false p) else test (s w i false p)
    apply ih bit
    · exact preserve hide used both w i a bit (fun ne => by simp [bit, ne])
    · apply preserve hide used both u j b bit
      intro ne
      unfold bit
      split
      · rfl
      · rename_i hi
        exact congrArg test (same p hi ne).symm

abbrev Match := Fin 3
abbrev Name := Fin 4

def sees (x : Match) (i p : Name) := (i.val ^^^ p.val) == x.val+1

def link (x y : Match) (i j : Name) :=
  ∀ p : Name, i ≠ p → j ≠ p → sees x i p = sees y j p

set_option maxHeartbeats 2000000 in
theorem quartet : ∀ a b : Match, a ≠ b → ∀ i j : Name, i ≠ j →
    (link a a i j ∨ link a b i j ∨ link b a i j ∨ link b b i j) := by
  unfold link
  decide +kernel

set_option maxHeartbeats 1000000 in
theorem partners : ∀ a : Match, ∀ i j : Name, sees a i j = true → link a a i j := by
  unfold link
  decide +kernel

variable {G : Type} [DecidableEq G]

abbrev Choices (G : Type) := G → Match → Prop
abbrev World (a : Choices G) := {x : G → Match // ∀ g, a g (x g)}
abbrev Bank (G : Type) := Stock (G × Name)

-- A receiver in another block hears only the corresponding top-tree letter.
def panel (tag : G → G → Nat) (a : Choices G) : Sensor (World a) (G × Name) :=
  fun w i x p =>
    if i = p then x.toNat else
    if i.1 = p.1 then (if sees (w.val i.1) i.2 p.2 then 2 else 4)
    else tag i.1 p.1

theorem hidden (tag : G → G → Nat) (a : Choices G) : Private (panel tag a) := by
  intro w i p ne
  simp [panel, ne]

def Works (tag : G → G → Nat) (a : Choices G) (f : Nat) (c : Bank G) :=
  Can (panel tag a) (fun _ _ _ => f+1) c

def bill (c : Bank G) (g : G) := c (g, 0) + c (g, 1) + c (g, 2) + c (g, 3)

variable {a : Choices G} {tag : G → G → Nat} {f : Nat} {bank : Bank G}

theorem joint (ok : Works tag a f bank) (g : G) (w z : World a) (i j : Name)
    (ne : i ≠ j) (same : link (w.val g) (z.val g) i j) :
    2*f+1 < bank (g, i) ∨ 2*f+1 < bank (g, j) := by
  have common : Overlap (panel tag a) w (g,i) z (g,j) := by
    intro p hi hj
    obtain ⟨h,k⟩ := p
    by_cases e : g = h
    · subst h
      have ii : i ≠ k := by simpa using hi
      have jj : j ≠ k := by simpa using hj
      simp [panel, ii, jj, same k ii jj]
    · simp [panel, hi, hj, e]
  have fact := conflict (hidden tag a) ok w (g,i) z (g,j) (by simp [ne]) common
  apply Classical.byContradiction
  intro absent
  exact fact (by omega) (by omega)

theorem individual (ok : Works tag a f bank) (g : G) (w : World a) (i : Name) :
    2*f+1 ≤ bank (g,i) := by
  have fact := demand (hidden tag a) ok w (g,i) (by omega) (by omega)
  omega

theorem ordinary (ok : Works tag a f bank) (g : G) (w : World a) :
    8*f+6 ≤ bill bank g := by
  have all := individual ok g w
  have e0 := all 0
  have e1 := all 1
  have e2 := all 2
  have e3 := all 3
  have force : ∀ i j : Name, i ≠ j → sees (w.val g) i j = true →
      2*f+1 < bank (g,i) ∨ 2*f+1 < bank (g,j) :=
    fun i j ij mate => joint ok g w w i j ij (partners _ _ _ mate)
  unfold bill
  match h : w.val g with
  | 0 =>
    have l := force 0 1 (by decide) (by rw [h]; rfl)
    have r := force 2 3 (by decide) (by rw [h]; rfl)
    omega
  | 1 =>
    have l := force 0 2 (by decide) (by rw [h]; rfl)
    have r := force 1 3 (by decide) (by rw [h]; rfl)
    omega
  | 2 =>
    have l := force 0 3 (by decide) (by rw [h]; rfl)
    have r := force 1 2 (by decide) (by rw [h]; rfl)
    omega

theorem unresolved (ok : Works tag a f bank) (g : G) (w z : World a)
    (varies : w.val g ≠ z.val g) : 8*f+7 ≤ bill bank g := by
  have all := individual ok g w
  have e0 := all 0
  have e1 := all 1
  have e2 := all 2
  have e3 := all 3
  have force : ∀ i j : Name, i ≠ j → 2*f+1 < bank (g,i) ∨ 2*f+1 < bank (g,j) := by
    intro i j ne
    rcases quartet _ _ varies i j ne with h | h | h | h
    · exact joint ok g w w i j ne h
    · exact joint ok g w z i j ne h
    · exact joint ok g z w i j ne h
    · exact joint ok g z z i j ne h
  have p := force 0 1 (by decide)
  have q := force 0 2 (by decide)
  have r := force 0 3 (by decide)
  have u := force 1 2 (by decide)
  have v := force 1 3 (by decide)
  have w' := force 2 3 (by decide)
  unfold bill
  omega

-- A question can be any bit of one group's pairing. Each child
-- represents the entire product of the surviving local choices.
def keep (a : Choices G) (g : G) (test : Match → Bool) (b : Bool) : Choices G :=
  fun i x => a i x ∧ (i = g → test x = b)

def bump (h : G → Nat) (g : G) : G → Nat :=
  fun i => if i = g then h i + 1 else h i

def admissible (a : Choices G) (h : G → Nat) :=
  ∀ i, (∃ x, a i x) ∧ (h i = 0 → ∀ x, a i x) ∧
    (h i ≤ 1 → ∃ x y, x ≠ y ∧ a i x ∧ a i y)

theorem twoSame (test : Match → Bool) : ∃ x y, x ≠ y ∧ test x = test y := by
  by_cases h : test 0 = test 1
  · exact ⟨0, 1, by decide, h⟩
  by_cases k : test 0 = test 2
  · exact ⟨0, 2, by decide, k⟩
  exact ⟨1, 2, by decide, by cases a : test 0 <;> cases b : test 1 <;> cases c : test 2 <;>
    simp [a,b,c] at *⟩

theorem adversary {h : G → Nat} (inv : admissible a h) (g : G) (test : Match → Bool) :
    ∃ b, admissible (keep a g test b) (bump h g) := by
  by_cases new : h g = 0
  · obtain ⟨x,y,ne,pair⟩ := twoSame test
    have all := (inv g).2.1 new
    refine ⟨test x, ?_⟩
    intro i
    by_cases e : i = g
    · subst i
      refine ⟨⟨x, all x, fun _ => rfl⟩, ?_, ?_⟩
      · simp [bump]
      · exact fun _ => ⟨x,y,ne,⟨all x, fun _ => rfl⟩, all y, fun _ => pair.symm⟩
    · simpa [keep, bump, e] using inv i
  · obtain ⟨x,hx⟩ := (inv g).1
    refine ⟨test x, ?_⟩
    intro i
    by_cases e : i = g
    · subst i
      refine ⟨⟨x, hx, fun _ => rfl⟩, ?_, ?_⟩
      · simp [bump]
      · intro small
        simp [bump] at small
        omega
    · simpa [keep, bump, e] using inv i

theorem perGroup {h : G → Nat} (inv : admissible a h)
    (ok : Works tag a f bank) (g : G) :
    8*f+6 ≤ bill bank g ∧ 2*(8*f+7) ≤ 2*bill bank g + h g := by
  classical
  let w : World a := ⟨fun i => Classical.choose (inv i).1,
                       fun i => Classical.choose_spec (inv i).1⟩
  have base := ordinary ok g w
  refine ⟨base, ?_⟩
  by_cases low : h g ≤ 1
  · obtain ⟨x,y,diff,hx,hy⟩ := (inv g).2.2 low
    let change (z : Match) (hz : a g z) : World a :=
      ⟨fun i => if i = g then z else w.val i, by
        intro i
        by_cases e : i = g
        · subst i; simpa
        · simpa [e] using w.property i⟩
    have high := unresolved ok g (change x hx) (change y hy) (by simpa [change] using diff)
    omega
  · omega

def total (xs : List G) (h : G → Nat) := (xs.map h).sum

theorem unchanged (xs : List G) (h : G → Nat) (g : G) (ne : g ∉ xs) :
    total xs (bump h g) = total xs h := by
  unfold total
  have same : xs.map (bump h g) = xs.map h := by
    apply List.map_congr_left
    intro i hi
    have e : i ≠ g := by intro eq; subst i; exact ne hi
    simp [bump, e]
  rw [same]

theorem oneMore (xs : List G) (h : G → Nat) (g : G) (uniq : xs.Nodup) :
    total xs (bump h g) ≤ total xs h + 1 := by
  induction xs with
  | nil => simp [total]
  | cons a xs ih =>
    obtain ⟨fresh, sub⟩ := List.nodup_cons.mp uniq
    change bump h g a + total xs (bump h g) ≤ (h a + total xs h) + 1
    by_cases e : a = g
    · subst a
      rw [unchanged xs h g fresh]
      simp [bump, Nat.add_right_comm]
    · have smaller := ih sub
      simp only [bump, ite_eq_right e]
      change h a + total xs (bump h g) ≤ h a + total xs h + 1
      omega

theorem addGroups (xs : List G) {h : G → Nat} (inv : admissible a h)
    (ok : Works tag a f bank) :
    xs.length * (8*f+6) ≤ total xs (bill bank) ∧
    2*(xs.length*(8*f+7)) ≤ 2*total xs (bill bank) + total xs h := by
  induction xs with
  | nil => simp [total]
  | cons g xs ih =>
    have localBound := perGroup inv ok g
    change (xs.length+1)*(8*f+6) ≤ bill bank g + total xs (bill bank) ∧
      2*((xs.length+1)*(8*f+7)) ≤ 2*(bill bank g + total xs (bill bank)) + (h g + total xs h)
    rw [Nat.succ_mul, Nat.succ_mul xs.length (8*f+7)]
    omega

inductive Train (tag : G → G → Nat) (gs : List G) (f cap : Nat) :
    Choices G → Nat → Prop
  | install {a bank k} (pay : total gs (bill bank) ≤ cap) (plan : Works tag a f bank) :
      Train tag gs f cap a k
  | ask {a k} (g : G) (test : Match → Bool)
      (next : ∀ bit, Train tag gs f cap (keep a g test bit) k) :
      Train tag gs f cap a (k+1)

theorem cumulative {gs : List G} {cap k : Nat} (uniq : gs.Nodup)
    (win : Train tag gs f cap a k) (h : G → Nat) (inv : admissible a h) :
    gs.length*(8*f+6) ≤ cap ∧ 2*(gs.length*(8*f+7)) ≤ 2*cap + total gs h + k := by
  induction win generalizing h with
  | install pay plan =>
    have cost := addGroups gs inv plan
    omega
  | ask g test _ ih =>
    obtain ⟨b, after⟩ := adversary inv g test
    have step := ih b (bump h g) after
    have charge := oneMore gs h g uniq
    omega

theorem tradeoff {gs : List G} {cap k : Nat} (uniq : gs.Nodup)
    (win : Train tag gs f cap (fun _ _ => True) k) :
    gs.length*(8*f+6) + (gs.length - k/2) ≤ cap := by
  have start : admissible (G := G) (fun _ _ => True) (fun _ => 0) := by
    intro i
    exact ⟨⟨0, trivial⟩, fun _ _ => trivial, fun _ => ⟨0,1,by decide,trivial,trivial⟩⟩
  have cost := cumulative uniq win _ start
  have free : total gs (fun _ => 0) = 0 := by
    clear cost win uniq
    induction gs with
    | nil => rfl
    | cons a xs ih =>
      change 0 + total xs (fun _ => 0) = 0
      omega
  have identity : gs.length * (8*f+7) = gs.length*(8*f+6) + gs.length := Nat.mul_succ _ _
  rw [free, identity] at cost
  omega

#print axioms demand
#print axioms preserve
#print axioms conflict
#print axioms quartet
#print axioms partners
#print axioms hidden
#print axioms joint
#print axioms individual
#print axioms ordinary
#print axioms unresolved
#print axioms twoSame
#print axioms adversary
#print axioms perGroup
#print axioms unchanged
#print axioms oneMore
#print axioms addGroups
#print axioms cumulative
#print axioms tradeoff

end Action
