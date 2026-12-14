-- Multi-dimensional and multi-layer Lean 4.35.0 proof of zero-replay locked-column widening.
-- Proves that if legacy inputs have x[j] = 0 for all new columns j >= d_old, then ANY
-- arbitrary update to columns j >= d_old (while keeping columns j < d_old locked and
-- lower-left cross-blocks zero on new rows i >= d_old) preserves every legacy output
-- identically across arbitrary finite sums, complex projections, and L-layer compositions,
-- requiring ZERO legacy replay examples during optimization.

namespace LockedColumnWidening

/-- Finite integer sum over indices 0 .. n-1. -/
def sumInt : Nat -> (Nat -> Int) -> Int
  | 0, _ => 0
  | n + 1, f => sumInt n f + f n

/-- Congruence of finite sums on [0, n). -/
theorem sumInt_congr (n : Nat) (f g : Nat -> Int)
    (h : forall j, j < n -> f j = g j) :
    sumInt n f = sumInt n g := by
  induction n with
  | zero => rfl
  | succ k ih =>
    simp only [sumInt]
    have h1 := ih (fun j hj => h j (Nat.lt_succ_of_lt hj))
    have h2 := h k (Nat.lt_succ_self k)
    rw [h1, h2]

/-- Finite sum of an identically zero function on [0, n) is zero. -/
theorem sumInt_zero (n : Nat) (f : Nat -> Int)
    (h : forall j, j < n -> f j = 0) :
    sumInt n f = 0 := by
  induction n with
  | zero => rfl
  | succ k ih =>
    simp only [sumInt]
    have h1 := ih (fun j hj => h j (Nat.lt_succ_of_lt hj))
    have h2 := h k (Nat.lt_succ_self k)
    rw [h1, h2]
    omega

/-- Splitting a finite sum at d_old <= d_new preserves zero-padded tail invariance:
    if x j = 0 for all j >= d_old and W1 i j = W2 i j for all j < d_old,
    then sum_{j < d_new} W1 i j * x j = sum_{j < d_new} W2 i j * x j
    for EVERY row i and ANY arbitrary updates to columns j >= d_old. -/
theorem locked_columns_preserve_matvec
    (d_old d_new : Nat) (W1 W2 : Nat -> Nat -> Int) (x : Nat -> Int)
    (h_pad : forall j, d_old <= j -> x j = 0)
    (h_lock : forall i j, j < d_old -> W1 i j = W2 i j)
    (i : Nat) :
    sumInt d_new (fun j => W1 i j * x j) = sumInt d_new (fun j => W2 i j * x j) := by
  apply sumInt_congr
  intro j _
  by_cases hlt : j < d_old
  · rw [h_lock i j hlt]
  · have hge : d_old <= j := Nat.le_of_not_lt hlt
    rw [h_pad j hge]
    omega

/-- New rows stay strictly zero on zero-padded inputs when lower-left cross-blocks are zero,
    even after arbitrary updates to new columns j >= d_old. -/
theorem new_rows_stay_zero
    (d_old d_new : Nat) (W : Nat -> Nat -> Int) (x : Nat -> Int)
    (h_pad : forall j, d_old <= j -> x j = 0)
    (h_lower_zero : forall i j, d_old <= i -> j < d_old -> W i j = 0)
    (i : Nat) (hi : d_old <= i) :
    sumInt d_new (fun j => W i j * x j) = 0 := by
  apply sumInt_zero
  intro j _
  by_cases hlt : j < d_old
  · rw [h_lower_zero i j hi hlt]
    omega
  · have hge : d_old <= j := Nat.le_of_not_lt hlt
    rw [h_pad j hge]
    omega

/-- Complex linear projection (Wr + i Wi)(xr + i xi) preserves both real and imaginary legacy
    coordinates AND keeps new channels j >= d_old identically zero after arbitrary updates
    to columns j >= d_old. -/
theorem complex_locked_columns_preserve
    (d_old d_new : Nat)
    (Wr1 Wi1 Wr2 Wi2 : Nat -> Nat -> Int)
    (xr xi : Nat -> Int)
    (h_padr : forall j, d_old <= j -> xr j = 0)
    (h_padi : forall j, d_old <= j -> xi j = 0)
    (h_lockr : forall i j, j < d_old -> Wr1 i j = Wr2 i j)
    (h_locki : forall i j, j < d_old -> Wi1 i j = Wi2 i j)
    (h_lowr : forall i j, d_old <= i -> j < d_old -> Wr2 i j = 0)
    (h_lowi : forall i j, d_old <= i -> j < d_old -> Wi2 i j = 0)
    (i : Nat) :
    (sumInt d_new (fun j => Wr1 i j * xr j) - sumInt d_new (fun j => Wi1 i j * xi j) =
     sumInt d_new (fun j => Wr2 i j * xr j) - sumInt d_new (fun j => Wi2 i j * xi j))
    /\
    (sumInt d_new (fun j => Wr1 i j * xi j) + sumInt d_new (fun j => Wi1 i j * xr j) =
     sumInt d_new (fun j => Wr2 i j * xi j) + sumInt d_new (fun j => Wi2 i j * xr j))
    /\
    (d_old <= i ->
     sumInt d_new (fun j => Wr2 i j * xr j) - sumInt d_new (fun j => Wi2 i j * xi j) = 0
     /\
     sumInt d_new (fun j => Wr2 i j * xi j) + sumInt d_new (fun j => Wi2 i j * xr j) = 0) := by
  refine ⟨?_, ?_, ?_⟩
  · rw [locked_columns_preserve_matvec d_old d_new Wr1 Wr2 xr h_padr h_lockr i,
        locked_columns_preserve_matvec d_old d_new Wi1 Wi2 xi h_padi h_locki i]
  · rw [locked_columns_preserve_matvec d_old d_new Wr1 Wr2 xi h_padi h_lockr i,
        locked_columns_preserve_matvec d_old d_new Wi1 Wi2 xr h_padr h_locki i]
  · intro hi
    rw [new_rows_stay_zero d_old d_new Wr2 xr h_padr h_lowr i hi,
        new_rows_stay_zero d_old d_new Wi2 xi h_padi h_lowi i hi,
        new_rows_stay_zero d_old d_new Wr2 xi h_padi h_lowr i hi,
        new_rows_stay_zero d_old d_new Wi2 xr h_padr h_lowi i hi]
    constructor <;> omega

/-- Multi-layer inductive composition: because each layer preserves zero-padding on j >= d_old
    and preserves legacy rows i < d_old identically, ANY L-layer stack preserves every legacy
    input identically with zero replay examples. -/
def applyStack (d_new : Nat) : List (Nat -> Nat -> Int) -> (Nat -> Int) -> (Nat -> Int)
  | [], x => x
  | W :: rest, x => applyStack d_new rest (fun i => sumInt d_new (fun j => W i j * x j))

/-- Structural predicate: two L-layer matrix stacks match on columns j < d_old
    and keep lower-left cross-blocks (i >= d_old, j < d_old) zero in every layer. -/
def StackLocked (d_old : Nat) : List (Nat -> Nat -> Int) -> List (Nat -> Nat -> Int) -> Prop
  | [], [] => True
  | W1 :: rest1, W2 :: rest2 =>
      (forall i j, j < d_old -> W1 i j = W2 i j) /\
      (forall i j, d_old <= i -> j < d_old -> W2 i j = 0) /\
      StackLocked d_old rest1 rest2
  | _, _ => False

theorem multi_layer_zero_replay_invariance
    (d_old d_new : Nat)
    (S1 S2 : List (Nat -> Nat -> Int))
    (h_stack : StackLocked d_old S1 S2)
    (x : Nat -> Int)
    (h_pad : forall j, d_old <= j -> x j = 0) :
    forall i, applyStack d_new S1 x i = applyStack d_new S2 x i := by
  induction S1 generalizing S2 x with
  | nil =>
    cases S2 with
    | nil => intro i; rfl
    | cons _ _ => cases h_stack
  | cons W1 rest1 ih =>
    cases S2 with
    | nil => cases h_stack
    | cons W2 rest2 =>
      rcases h_stack with ⟨h_lock, h_low, h_rest⟩
      simp only [applyStack]
      have h_step_eq : (fun i => sumInt d_new (fun j => W1 i j * x j)) =
                       (fun i => sumInt d_new (fun j => W2 i j * x j)) := by
        funext i
        exact locked_columns_preserve_matvec d_old d_new W1 W2 x h_pad h_lock i
      rw [h_step_eq]
      have h_pad_next : forall i, d_old <= i -> sumInt d_new (fun j => W2 i j * x j) = 0 := by
        intro i hi
        exact new_rows_stay_zero d_old d_new W2 x h_pad h_low i hi
      exact ih rest2 h_rest (fun i => sumInt d_new (fun j => W2 i j * x j)) h_pad_next

end LockedColumnWidening
