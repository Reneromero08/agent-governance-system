/- Finite qubit recovery. A column v is vec(conj K) for one Kraus
   operator on survivor support. Each complex number is a pair over R. -/
set_option autoImplicit false
set_option maxHeartbeats 4000000
namespace FormalGen.Optimal
open Lean.Grind
variable {R : Type} [Field R] [LE R] [LT R] [Std.IsLinearOrder R]
  [Std.LawfulOrderLT R] [OrderedRing R]
variable {T : Type} {n : Nat}

abbrev Column (R : Type) (n : Nat) := Bool → Fin n → R × R
abbrev Matrix (R : Type) (n : Nat) := Fin n → Fin n → R × R

def total (xs : List T) (f : T → R) := (xs.map f).sum

theorem total_add (xs : List T) (f g : T → R) :
    total xs (fun x => f x + g x) = total xs f + total xs g := by
  induction xs with
  | nil => simp [total]; grind
  | cons x xs ih =>
    simp only [total, List.map_cons, List.sum_cons] at *
    grind

theorem total_zero (xs : List T) : total xs (fun _ => (0:R)) = 0 := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    simp only [total, List.map_cons, List.sum_cons] at *
    grind

theorem one_entry (i : Fin n) (f : Fin n → R) (xs : List (Fin n)) (h : xs.Nodup) :
    total xs (fun j => if i = j then f j else 0) = if i ∈ xs then f i else 0 := by
  induction xs with
  | nil => simp [total]
  | cons j xs ih =>
    rw [List.nodup_cons] at h
    specialize ih h.2
    simp only [total, List.map_cons, List.sum_cons, List.mem_cons] at *
    grind

def dot (x y : R × R) := x.1*y.1 + x.2*y.2
def wedge (x y : R × R) := x.1*y.2 - x.2*y.1
def part (f : R × R → R × R → R) (v : Column R n) (i j : Fin n) :=
  f (v false i) (v false j) + f (v true i) (v true j)
def gram (vs : List (Column R n)) (i j : Fin n) : R × R :=
  (total vs (fun v => part dot v i j), total vs (fun v => part wedge v i j))

def TP (vs : List (Column R n)) : Prop :=
  ∀ i j, gram vs i j = if i = j then (1, 0) else (0, 0)

-- Real part of v†(I₂ ⊗ Y)v, including both imaginary cross terms.
def reMul (x y : R × R) := x.1*y.1 - x.2*y.2
def contract (Y G : Matrix R n) := total (List.finRange n) fun i =>
  total (List.finRange n) fun j => reMul (Y i j) (G i j)
def energy (Y : Matrix R n) (v : Column R n) :=
  contract Y (fun i j => (part dot v i j, part wedge v i j))
def trace (Y : Matrix R n) := total (List.finRange n) fun i => (Y i i).1

-- The PSD test is on each unrestricted vector, before imposing TP.
-- For Bell recovery price v is Re(v†Cv) with C from the encoder.
def Feasible (Y : Matrix R n) (price : Column R n → R) : Prop :=
  ∀ v, 0 ≤ energy Y v - price v

theorem energy_sum (Y : Matrix R n) (vs : List (Column R n)) :
    total vs (energy Y) = contract Y (gram vs) := by
  induction vs with
  | nil =>
    have zero (i j : Fin n) : reMul (Y i j) (gram ([] : List (Column R n)) i j) = 0 := by
      simp only [reMul, gram, total, List.map_nil, List.sum_nil]
      grind
    unfold contract
    simp only [zero, total_zero]
    rfl
  | cons v vs ih =>
    have add (i j : Fin n) : reMul (Y i j) (gram (v::vs) i j) =
        reMul (Y i j) (part dot v i j, part wedge v i j) + reMul (Y i j) (gram vs i j) := by
      simp only [reMul, gram, total, List.map_cons, List.sum_cons]
      grind
    change energy Y v + total vs (energy Y) = _
    rw [ih]
    simp only [energy, contract, add, total_add]

theorem tp_trace (Y : Matrix R n) (vs : List (Column R n)) (tp : TP vs) :
    total vs (energy Y) = trace Y := by
  have diag (i j : Fin n) :
      reMul (Y i j) (gram vs i j) = if i = j then (Y i j).1 else 0 := by
    rw [tp i j]
    unfold reMul
    split <;> grind
  rw [energy_sum]
  simp only [contract, trace, diag, one_entry _ _ _ (List.nodup_finRange n),
    List.mem_finRange, ite_true]

theorem weak_duality (price : Column R n → R) (Y : Matrix R n) (dual : Feasible Y price)
    (vs : List (Column R n)) (tp : TP vs) : total vs price ≤ trace Y := by
  rw [← tp_trace Y vs tp]
  clear tp
  induction vs with
  | nil => exact Std.le_refl _
  | cons v vs ih =>
    change price v + total vs price ≤ energy Y v + total vs (energy Y)
    have slack := dual v
    grind

theorem attained_optimum (price : Column R n → R) (Y : Matrix R n) (dual : Feasible Y price)
    (program : List (Column R n)) (ok : TP program) (tight : total program price = trace Y) :
    TP program ∧ ∀ vs, TP vs → total vs price ≤ total program price := by
  exact ⟨ok, fun vs tp => tight.symm ▸ weak_duality price Y dual vs tp⟩


/- Half erasure. In the two data levels and one orthogonal flag,
   8C = |00+11><00+11| + I₂ ⊗ |2><2|. -/
def norm (x : R × R) := x.1^2 + x.2^2
def flagPrice (v : Column R 3) :=
  (norm ((v false 0).1 + (v true 1).1, (v false 0).2 + (v true 1).2) +
    norm (v false 2) + norm (v true 2)) / 8

def upper : Matrix R 3 := fun i j =>
  (if i = j then (if i = 2 then 1/8 else 1/4) else 0, 0)

omit [LE R] [LT R] [Std.IsLinearOrder R] [Std.LawfulOrderLT R] [OrderedRing R] in
theorem total_three (f : Fin 3 → R) :
    total (List.finRange 3) f = f 0 + f 1 + f 2 := by
  change f 0 + (f 1 + (f 2 + 0)) = _
  grind

theorem norm_nonneg (x : R × R) : 0 ≤ norm x := by
  have a := OrderedRing.sq_nonneg (a := x.1)
  have b := OrderedRing.sq_nonneg (a := x.2)
  unfold norm
  grind

theorem flag_slack (v : Column R 3) :
    energy upper v - flagPrice v =
      (norm ((v false 0).1 - (v true 1).1, (v false 0).2 - (v true 1).2)
        + 2 * norm (v true 0) + 2 * norm (v false 1)) / 8 := by
  simp only [energy, contract, total_three, reMul, upper, part, dot, wedge, flagPrice, norm]
  grind

theorem flag_dual : Feasible (upper : Matrix R 3) flagPrice := by
  intro v
  rw [flag_slack]
  have a := norm_nonneg ((v false 0).1 - (v true 1).1, (v false 0).2 - (v true 1).2)
  have b := norm_nonneg (v true 0)
  have c := norm_nonneg (v false 1)
  grind

-- Pass the data subspace through. Emit |0> on the flag.
def keep : Column R 3 := fun a s => (if s = (if a then 1 else 0) then 1 else 0, 0)
def reset : Column R 3 := fun a s => (if a = false ∧ s = 2 then 1 else 0, 0)
def decoder : List (Column R 3) := [keep, reset]

theorem decoder_tp : TP (decoder : List (Column R 3)) := by
  simp [TP, Fin.forall_fin_succ, gram, decoder, total, part, dot, wedge, keep, reset]
  <;> grind

theorem flagged_optimal :
    TP (decoder : List (Column R 3)) ∧
    total decoder flagPrice = (5/8 : R) ∧
    ∀ vs : List (Column R 3), TP vs → total vs flagPrice ≤ 5/8 := by
  have value : trace (upper : Matrix R 3) = 5/8 := by
    simp only [trace, total_three, upper]
    grind
  have score : total decoder flagPrice = (5/8 : R) := by
    simp [total, decoder, flagPrice, norm, keep, reset]
    <;> grind
  have opt := attained_optimum flagPrice upper flag_dual decoder decoder_tp (score.trans value.symm)
  exact ⟨opt.1, score, fun vs tp => score ▸ opt.2 vs tp⟩


-- Contract the full Hermitian coefficient with one conjugated Kraus
-- column. This works for complex as well as real encoder coefficients.
abbrev Ix (n : Nat) := Bool × Fin n
def quadratic (C : Ix n → Ix n → R × R) (v : Column R n) :=
  let cell (a b : Bool) (i j : Fin n) := reMul (C (a,i) (b,j))
    (dot (v a i) (v b j), wedge (v a i) (v b j))
  total (List.finRange n) fun i => total (List.finRange n) fun j =>
    cell false false i j + cell false true i j + cell true false i j + cell true true i j

def data (i : Ix 3) : Prop := i.2 = (if i.1 then 1 else 0)
instance (i : Ix 3) : Decidable (data i) := by unfold data; infer_instance
def flag8 (i j : Ix 3) : Int :=
  if (data i ∧ data j) ∨ (i = j ∧ i.2 = 2) then 1 else 0

def coefficient (i j : Ix 3) : R × R := (if flag8 i j = 1 then 1/8 else 0, 0)

omit [LE R] [LT R] [Std.IsLinearOrder R] [Std.LawfulOrderLT R] [OrderedRing R] in
theorem flag_price_matrix (v : Column R 3) :
    quadratic coefficient v = flagPrice v := by
  have atEntry : ∀ i j : Ix 3, flag8 i j = 1 ↔
      (data i ∧ data j) ∨ (i = j ∧ i.2 = 2) := by
    intro i j
    unfold flag8
    split <;> grind
  simp [quadratic, total_three, coefficient, atEntry, data, reMul, dot, wedge, flagPrice, norm]
  <;> grind

theorem flag_matrix_optimal :
    TP (decoder : List (Column R 3)) ∧
    total decoder (quadratic coefficient) = (5/8 : R) ∧
    ∀ vs : List (Column R 3), TP vs → total vs (quadratic coefficient) ≤ 5/8 := by
  rw [show (quadratic coefficient : Column R 3 → R) = flagPrice from funext flag_price_matrix]
  exact flagged_optimal

end FormalGen.Optimal
