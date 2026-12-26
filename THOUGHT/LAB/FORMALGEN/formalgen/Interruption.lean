/- Atomic byte semantics of QCH P0.4. The two low bits are arbitrary,
   the remaining bits start clean. The target is private until publication. -/
set_option autoImplicit false
namespace FormalGen.Interrupt

inductive Op where
  | corner (tag : Nat)
  | edge (mask : Fin 4)

abbrev State := Nat × Nat

def step (s : State) : Op → State
  | .edge e => (s.1 ^^^ (5 * e.val), s.2)
  | .corner tag => (s.1, if s.1 &&& 3 == 3 then s.2 ^^^ tag else s.2)

def repair (w : Nat) := w ^^^ (5 * (w >>> 2))

theorem edge_invariant : ∀ (w : Fin 16) (e : Fin 4),
    (w.val ^^^ (5 * e.val)) < 16 ∧ repair (w.val ^^^ (5 * e.val)) = repair w.val := by
  decide +kernel

theorem prefix_invariant (ops : List Op) (s : State) (h : s.1 < 16) :
    (ops.foldl step s).1 < 16 ∧ repair (ops.foldl step s).1 = repair s.1 := by
  induction ops generalizing s with
  | nil => exact ⟨h, rfl⟩
  | cons op ops ih =>
    have one : (step s op).1 < 16 ∧ repair (step s op).1 = repair s.1 := by
      cases op with
      | corner _ => exact ⟨h, rfl⟩
      | edge e => exact edge_invariant ⟨_, h⟩ e
    exact ⟨(ih _ one.1).1, (ih _ one.1).2.trans one.2⟩

def abortAt (ops : List Op) (n : Nat) (s : State) : Nat × Option Nat :=
  (repair ((ops.take n).foldl step s).1, none)

theorem every_cut (ops : List Op) (n target : Nat) (d : Fin 4) :
    abortAt ops n (d.val, target) = (d.val, none) := by
  have start : ∀ x : Fin 4, repair x.val = x.val := by decide +kernel
  have inv := prefix_invariant (ops.take n) (d.val, target) (by simp; omega)
  exact Prod.ext (inv.2.trans (start d)) rfl

def square (a b : Bool) (tag : Nat) : List Op :=
  let x : Fin 4 := if a then 1 else 0
  let y : Fin 4 := if b then 2 else 0
  [.corner tag, .edge x, .corner tag, .edge y,
   .corner tag, .edge x, .corner tag, .edge y]

theorem square_closed (target tag : Nat) : ∀ (d : Fin 4) (a b : Bool),
    (square a b tag).foldl step (d.val, target) =
    (d.val, if a && b then target ^^^ tag else target) := by
  simp [Fin.forall_fin_succ, Bool.forall_bool, square, step, Nat.xor_assoc]

structure Term where
  a : Bool
  b : Bool
  tag : Nat

def program (rows : List Term) := rows.flatMap fun r => square r.a r.b r.tag
def direct (rows : List Term) (target : Nat) :=
  rows.foldl (fun acc r => if r.a && r.b then acc ^^^ r.tag else acc) target

theorem complete_table (rows : List Term) (d : Fin 4) (target : Nat) :
    (program rows).foldl step (d.val, target) = (d.val, direct rows target) := by
  induction rows generalizing target with
  | nil => rfl
  | cons r rs ih =>
    simp only [program, List.flatMap_cons, List.foldl_append, square_closed]
    exact ih _

theorem torn_update_fails : repair (0 ^^^ 1) ≠ 0 := by decide +kernel

end FormalGen.Interrupt
