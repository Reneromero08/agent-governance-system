/- One publicly known cut. A can itself be the function on all legal suffixes.
   Every history may occur with every dirty tape. No retained side information. -/
set_option autoImplicit false
namespace FormalGen.Forget

structure Move (D : Type) where
  run : D → D
  undo : D → D
  left : ∀ d, undo (run d) = d
  right : ∀ z, run (undo z) = z

variable {X A D L R : Type}

def due (F : X → A) (P : X → Move D) (x : X) (z : D) : A × D :=
  (F x, (P x).undo z)

def Safe (F : X → A) (P : X → Move D) (label : X → D → L) : Prop :=
  ∃ decode : D → L → Option (A × D), ∀ x d,
    decode ((P x).run d) (label x ((P x).run d)) = some (F x, d)

theorem safe_iff (F : X → A) (P : X → Move D) (label : X → D → L) :
    Safe F P label ↔ ∀ x y z, label x z = label y z → due F P x z = due F P y z := by
  constructor
  · rintro ⟨decode, proof⟩ x y z eq
    have get (i : X) : decode z (label i z) = some (due F P i z) := by
      simpa only [Move.right, due] using proof i ((P i).undo z)
    exact Option.some.inj (by rw [← get x, ← get y, eq])
  · intro agree
    classical
    let decode (z : D) (l : L) :=
      if h : ∃ y, label y z = l then some (due F P h.choose z) else none
    refine ⟨decode, fun x d => ?_⟩
    have h : ∃ y, label y ((P x).run d) = label x ((P x).run d) := ⟨x, rfl⟩
    unfold decode
    rw [dite_eq_left h, agree _ x _ h.choose_spec]
    simp only [due, Move.left]

theorem predictive_iff (F : X → A) (P : X → Move D) :
    Safe F P (fun x _ => F x) ↔ ∀ x y, F x = F y → (P x).run = (P y).run := by
  rw [safe_iff]
  constructor
  · intro safe x y e
    funext d
    have h := congrArg Prod.snd (safe x y ((P x).run d) e)
    simp only [due, Move.left] at h
    exact (P y).right ((P x).run d) |>.symm.trans (congrArg (P y).run h.symm)
  · intro agree x y z e
    have eq := agree x y e
    have h := (P x).left ((P y).undo z)
    rw [eq, Move.right] at h
    exact Prod.ext e h

theorem change_debt (old new : Move D) (d : D) :
    new.undo (new.run (old.undo (old.run d))) = d := by
  rw [Move.left, Move.left]

/- Sharp finite bound. Labels can be reused independently at each visible z. -/
def unique [DecidableEq R] : List R → List R
  | [] => []
  | x :: xs => if x ∈ xs then unique xs else x :: unique xs

theorem mem_unique [DecidableEq R] (r : R) (xs : List R) :
    r ∈ unique xs ↔ r ∈ xs := by
  induction xs with
  | nil => simp [unique]
  | cons x xs ih =>
    rw [unique]
    split <;> simp only [List.mem_cons, ih] <;> grind

theorem unique_nodup [DecidableEq R] (xs : List R) : (unique xs).Nodup := by
  induction xs with
  | nil => simp [unique]
  | cons x xs ih =>
    rw [unique]
    split <;> simp_all [List.nodup_cons, mem_unique]

def table [DecidableEq R] (req : X → D → R) (xs : List X) (z : D) :=
  unique (xs.map (fun x => req x z))

def width [DecidableEq R] (req : X → D → R) (xs : List X) : List D → Nat
  | [] => 0
  | z :: zs => max (table req xs z).length (width req xs zs)

theorem width_le [DecidableEq R] (req : X → D → R) (xs : List X) (zs : List D) (k : Nat) :
    width req xs zs ≤ k ↔ ∀ z ∈ zs, (table req xs z).length ≤ k := by
  induction zs with
  | nil => simp [width]
  | cons z zs ih => simp [width, Nat.max_le, ih]

def Fits (req : X → D → R) (xs : List X) (zs : List D) (k : Nat) : Prop :=
  ∃ (encode : X → D → Nat) (decode : D → Nat → Option R),
    ∀ x ∈ xs, ∀ z ∈ zs, encode x z < k ∧ decode z (encode x z) = some (req x z)

theorem minimum_labels [DecidableEq R] (req : X → D → R) (xs : List X) (zs : List D) (k : Nat) :
    Fits req xs zs k ↔ width req xs zs ≤ k := by
  rw [width_le]
  constructor
  · rintro ⟨encode, decode, good⟩ z hz
    let answers := (List.range k).filterMap (decode z)
    have sub : table req xs z ⊆ answers := by
      intro r hr
      obtain ⟨x, hx, rfl⟩ := List.mem_map.mp ((mem_unique _ _).mp hr)
      have ok := good x hx z hz
      exact List.mem_filterMap.mpr ⟨_, List.mem_range.mpr ok.1, ok.2⟩
    exact Nat.le_trans ((unique_nodup _).length_le_of_subset sub)
      (by simpa using List.length_filterMap_le (f := decode z) (l := List.range k))
  · intro bound
    refine ⟨fun x z => (table req xs z).idxOf (req x z), fun z i => (table req xs z)[i]?,
      fun x hx z hz => ?_⟩
    have h : (table req xs z).idxOf (req x z) < (table req xs z).length :=
      List.idxOf_lt_length_iff.mpr ((mem_unique _ _).mpr (List.mem_map.mpr ⟨x, hx, rfl⟩))
    exact ⟨Nat.lt_of_lt_of_le h (bound z hz),
      (List.getElem?_eq_getElem h).trans (congrArg some (List.getElem_idxOf h))⟩

/- Finite input for the FormalGen certificate generator. -/
structure Row where
  future : List Nat
  forward : List Nat
  inverse : List Nat
  deriving DecidableEq

def request (x : Row) (z : Nat) := (x.future, x.inverse[z]?)

def valid (domain : List Nat) (x : Row) : Bool :=
  x.forward.length == domain.length && x.inverse.length == domain.length &&
  domain.all fun d =>
    (x.forward[d]?.bind fun z => x.inverse[z]?) == some d &&
    (x.inverse[d]?.bind fun z => x.forward[z]?) == some d


-- The emitted encoding is checked in addition to the abstract minimum.
abbrev Dictionary := List (List (List Nat × Nat))

def checkRow (k : Nat) (domain : List Nat) (book : Dictionary)
    (x : Row) (codes : List Nat) : Bool :=
  valid domain x && codes.length == domain.length && domain.all fun z =>
    match codes[z]?, book[z]?, x.inverse[z]? with
    | some i, some entries, some d => i < k && entries[i]? == some (x.future, d)
    | _, _, _ => false

def predictive (xs : List Row) : Bool :=
  xs.all fun x => xs.all fun y => x.future != y.future || x.forward == y.forward

def evidence (xs : List Row) (collision : Option (Nat × Nat × Nat)) : Bool :=
  match collision with
  | none => predictive xs
  | some (i,j,z) =>
    match xs[i]?, xs[j]? with
    | some x, some y => x.future == y.future && x.inverse[z]? != y.inverse[z]?
    | _, _ => false

def checkPlan (xs : List Row) (n k bits : Nat) (codes : List (List Nat)) (book : Dictionary)
    (collision : Option (Nat × Nat × Nat)) : Bool :=
  let domain := List.range n
  width request xs domain == k &&
  decide (k ≤ 2^bits ∧ (bits = 0 ∨ 2^(bits-1) < k)) &&
  book.length == n && book.all (fun entries => entries.length ≤ k) &&
  codes.length == xs.length &&
  (xs.zip codes).all (fun pair => checkRow k domain book pair.1 pair.2) &&
  evidence xs collision && predictive xs == collision.isNone

theorem checked_minimum (xs : List Row) (n k bits : Nat) (codes : List (List Nat))
    (book : Dictionary) (collision : Option (Nat × Nat × Nat))
    (checked : checkPlan xs n k bits codes book collision = true) :
    (∀ m, Fits request xs (List.range n) m ↔ k ≤ m) ∧
    Fits request xs (List.range n) (2^bits) ∧
    ∀ b, b < bits → ¬Fits request xs (List.range n) (2^b) := by
  simp only [checkPlan, Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at checked
  obtain ⟨⟨⟨⟨⟨⟨⟨e, hb⟩, _⟩, _⟩, _⟩, _⟩, _⟩, _⟩ := checked
  simp only [minimum_labels, e]
  refine ⟨fun _ => True.intro, hb.1, ?_⟩
  intro b lt
  have mono := Nat.pow_le_pow_right (n := 2) (by decide) (show b ≤ bits-1 by omega)
  omega

end FormalGen.Forget
