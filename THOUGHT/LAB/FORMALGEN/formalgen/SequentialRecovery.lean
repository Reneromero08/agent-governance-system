/- Lossless sequential support compression. No matrix library is assumed.
K can be complex. The inner product is linear in its second argument.
The interface lists exactly the inner-product-space laws used. -/
set_option autoImplicit false
namespace FormalGen.Stream
open Lean.Grind

structure Space (K V : Type) [Field K] where
  zero : V
  add : V → V → V
  sub : V → V → V
  scale : K → V → V
  ip : V → V → K
  zeroAdd : ∀ x, add zero x = x
  exchange : ∀ x y z w, add (add x y) (add z w) = add (add x z) (add y w)
  subAdd : ∀ x y, add (sub x y) y = x
  scaleZero : ∀ a, scale a zero = zero
  zeroScale : ∀ x, scale 0 x = zero
  scaleScale : ∀ a b x, scale a (scale b x) = scale (a*b) x
  scaleAdd : ∀ a x y, scale a (add x y) = add (scale a x) (scale a y)
  addScale : ∀ a b x, scale (a+b) x = add (scale a x) (scale b x)
  ipZero : ∀ x, ip x zero = 0
  ipAdd : ∀ x y z, ip x (add y z) = ip x y + ip x z
  ipSub : ∀ x y z, ip x (sub y z) = ip x y - ip x z
  ipScale : ∀ a x y, ip x (scale a y) = a * ip x y
  orthoSymm : ∀ x y, ip x y = 0 → ip y x = 0
  -- Every nonzero vector can be normalized. No rank or factorization assumption.
  normalize : ∀ x, x ≠ zero → ∃ (u : V) (a b : K),
    ip u u = 1 ∧ u = scale b x ∧ x = scale a u

variable {K V : Type} [Field K] (H : Space K V)

def basis : List V → Prop
  | [] => True
  | q :: qs => H.ip q q = 1 ∧ (∀ y ∈ qs, H.ip q y = 0) ∧ basis qs

def coords (qs : List V) (x : V) := qs.map fun q => H.ip q x

def expand : List V → List K → V
  | q :: qs, a :: tail => H.add (H.scale a q) (expand qs tail)
  | _, _ => H.zero

def proj (qs : List V) (x : V) := expand H qs (coords H qs x)

theorem proj_cons (q : V) (qs : List V) (x : V) :
    proj H (q :: qs) x = H.add (H.scale (H.ip q x) q) (proj H qs x) := rfl

theorem perpendicular (qs : List V) (y x : V) (h : ∀ z ∈ qs, H.ip y z = 0) :
    H.ip y (proj H qs x) = 0 := by
  induction qs with
  | nil => exact H.ipZero y
  | cons q qs ih =>
    have ht := ih (fun z hz => h z (List.mem_cons_of_mem _ hz))
    rw [proj_cons, H.ipAdd, H.ipScale, ht, h q (by simp)]
    grind

theorem component (qs : List V) (hb : basis H qs) (y x : V) (hy : y ∈ qs) :
    H.ip y (proj H qs x) = H.ip y x := by
  induction qs with
  | nil => cases hy
  | cons q qs ih =>
    obtain ⟨unit, orth, tail⟩ := hb
    rw [proj_cons, H.ipAdd, H.ipScale]
    rcases List.mem_cons.mp hy with eq | mem
    · subst y
      rw [perpendicular H qs q x orth, unit]
      grind
    · rw [H.orthoSymm _ _ (orth y mem), ih tail mem]
      grind

-- Construct the basis by removing older components before adding a vector.
-- A dependent column takes no new slot.
theorem orthogonalize (vs : List V) :
    ∃ qs : List V, qs.length ≤ vs.length ∧ basis H qs ∧
      ∀ x ∈ vs, proj H qs x = x := by
  induction vs with
  | nil => exact ⟨[], Nat.le_refl _, trivial, by simp⟩
  | cons x xs ih =>
    obtain ⟨qs, len, hb, keep⟩ := ih
    let r := H.sub x (proj H qs x)
    have split : H.add r (proj H qs x) = x := H.subAdd _ _
    by_cases null : r = H.zero
    · rw [null, H.zeroAdd] at split
      refine ⟨qs, Nat.le.step len, hb, ?_⟩
      intro v mem
      rcases List.mem_cons.mp mem with h | h
      · exact h.symm ▸ split
      · exact keep v h
    obtain ⟨u, a, b, unit, toUnit, fromUnit⟩ := H.normalize r null
    have ortho (y : V) (hy : y ∈ qs) : H.ip u y = 0 := by
      apply H.orthoSymm
      rw [toUnit, H.ipScale]
      dsimp [r]
      rw [H.ipSub, component H qs hb y x hy]
      grind
    refine ⟨u :: qs, Nat.succ_le_succ len, ⟨unit, ortho, hb⟩, ?_⟩
    intro v mem
    rw [proj_cons]
    rcases List.mem_cons.mp mem with h | h
    · subst v
      have hu := H.ipAdd u r (proj H qs x)
      rw [split, perpendicular H qs u x ortho, fromUnit, H.ipScale, unit] at hu
      have value : H.ip u x = a := by grind
      rw [value, ← fromUnit, split]
    · have hu := perpendicular H qs u v ortho
      rw [keep v h] at hu
      rw [hu, H.zeroScale, H.zeroAdd, keep v h]

inductive Span (vs : List V) : V → Prop where
  | column {x : V} : x ∈ vs → Span vs x
  | zero : Span vs H.zero
  | add {x y : V} : Span vs x → Span vs y → Span vs (H.add x y)
  | scale (a : K) {x : V} : Span vs x → Span vs (H.scale a x)

theorem linearity (qs : List V) (x y : V) (a : K) :
    proj H qs H.zero = H.zero ∧
    proj H qs (H.add x y) = H.add (proj H qs x) (proj H qs y) ∧
    proj H qs (H.scale a x) = H.scale a (proj H qs x) := by
  induction qs with
  | nil => exact ⟨rfl, (H.zeroAdd _).symm, (H.scaleZero _).symm⟩
  | cons q qs ih =>
    obtain ⟨hz, ha, hs⟩ := ih
    simp only [proj_cons, H.ipZero, H.zeroScale, H.zeroAdd, hz, H.ipAdd,
               H.addScale, ha, H.ipScale, hs]
    exact ⟨trivial, H.exchange _ _ _ _, (by rw [H.scaleAdd, H.scaleScale])⟩

theorem on_span (qs vs : List V) (h : ∀ x ∈ vs, proj H qs x = x)
    {v : V} (hv : Span H vs v) : proj H qs v = v := by
  induction hv with
  | column mem => exact h _ mem
  | zero => exact (linearity H qs v v 0).1
  | add _ _ hx hy => rw [(linearity H qs _ _ 0).2.1, hx, hy]
  | scale a _ hx => rw [(linearity H qs _ H.zero a).2.2, hx]

-- A branch embeds the earlier carrier with one value of the arriving bit.
-- The online rule needs only overlaps of public basis vectors, not the carrier.
structure Branch where
  send : V → V
  zero : send H.zero = H.zero
  add : ∀ x y, send (H.add x y) = H.add (send x) (send y)
  scale : ∀ a x, send (H.scale a x) = H.scale a (send x)

def dot : List K → List K → K
  | w :: ws, x :: xs => x*w + dot ws xs
  | _, _ => 0

-- With conjugate symmetry, the coordinate map on the occupied span really
-- is an isometry. In particular it preserves off-diagonal coherences.
theorem coord_inner (star : K → K) (sym : ∀ x y, H.ip x y = star (H.ip y x))
    (qs : List V) (x y : V) :
    dot ((coords H qs x).map star) (coords H qs y) = H.ip x (proj H qs y) := by
  induction qs with
  | nil => exact (H.ipZero x).symm
  | cons q qs ih =>
    rw [proj_cons, H.ipAdd, H.ipScale, sym x q, ← ih]
    rfl

theorem isometry_on_span (star : K → K) (sym : ∀ x y, H.ip x y = star (H.ip y x))
    (qs vs : List V) (h : ∀ x ∈ vs, proj H qs x = x)
    (x y : V) (hy : Span H vs y) :
    dot ((coords H qs x).map star) (coords H qs y) = H.ip x y := by
  rw [coord_inner H star sym, on_span H qs vs h hy]

def row (E : Branch H) (qs : List V) (w : V) : List K :=
  qs.map fun q => H.ip w (E.send q)

theorem apply_row (E : Branch H) (qs : List V) (w x : V) :
    dot (row H E qs w) (coords H qs x) = H.ip w (E.send (proj H qs x)) := by
  induction qs with
  | nil =>
    change 0 = H.ip w (E.send H.zero)
    rw [E.zero, H.ipZero]
  | cons q qs ih =>
    rw [proj_cons, E.add, E.scale, H.ipAdd, H.ipScale, ← ih]
    rfl

def update (E F : Branch H) (qs next : List V) (xs ys : List K) : List K :=
  next.map fun w => dot (row H E qs w) xs + dot (row H F qs w) ys

def table {d h : Nat} (c : Fin d → Fin h → V) :=
  (List.finRange d).flatMap fun i => List.ofFn (c i)

theorem table_size {d h : Nat} (c : Fin d → Fin h → V) :
    (table c).length = d * h := by
  simp [table, List.length_flatMap, List.map_const', List.sum_replicate_nat]

theorem table_covers {d h : Nat} (c : Fin d → Fin h → V) (i : Fin d) (j : Fin h) :
    Span H (table c) (c i j) :=
  Span.column (List.mem_flatMap.mpr ⟨i, List.mem_finRange i, List.mem_ofFn.mpr ⟨j,rfl⟩⟩)

-- The code at cut t has one column per (logical, hidden) pair. Arbitrary
-- superpositions and reference slices are in its span. Frames depend only
-- on the public code. The update never decodes back to the large carrier.
theorem sequential_support (d h : Nat) (code : Nat → Fin d → Fin h → V) :
    ∃ frames : Nat → List V, ∀ t : Nat,
      (frames t).length ≤ d*h ∧ basis H (frames t) ∧
      (∀ x, Span H (table (code t)) x →
        (coords H (frames t) x).length ≤ d*h ∧
        expand H (frames t) (coords H (frames t) x) = x) ∧
      (∀ (E F : Branch H) (x y : V),
        Span H (table (code t)) x → Span H (table (code t)) y →
        let z := H.add (E.send x) (F.send y)
        let out := update H E F (frames t) (frames (t+1))
          (coords H (frames t) x) (coords H (frames t) y)
        out = coords H (frames (t+1)) z ∧
        (Span H (table (code (t+1))) z → expand H (frames (t+1)) out = z)) := by
  have all := fun t => orthogonalize H (table (code t))
  let frames := fun t => Classical.choose (all t)
  have spec (t : Nat) := Classical.choose_spec (all t)
  have lossless (t : Nat) (x : V) (hx : Span H (table (code t)) x) :
      proj H (frames t) x = x :=
    on_span H _ _ (spec t).2.2 hx
  refine ⟨frames, ?_⟩
  intro t
  have size : (frames t).length ≤ d*h := Nat.le_trans (spec t).1 (Nat.le_of_eq (table_size _))
  refine ⟨size, (spec t).2.1, ?_, ?_⟩
  · intro x hx
    exact ⟨by simpa [coords] using size, lossless t x hx⟩
  · intro E F x y hx hy z out
    have eq : out = coords H (frames (t+1)) z := by
      unfold out update coords
      apply List.map_congr_left
      intro w _
      exact (by
        change dot _ (coords H (frames t) x) + dot _ (coords H (frames t) y) = _
        rw [apply_row, apply_row, lossless t x hx, lossless t y hy]
        exact (H.ipAdd _ _ _).symm)
    exact ⟨eq, fun hz => by rw [eq]; exact lossless (t+1) z hz⟩

end FormalGen.Stream
