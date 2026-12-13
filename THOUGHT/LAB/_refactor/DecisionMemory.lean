import Std
set_option autoImplicit false

namespace DecisionMemory

-- Each observed edge is one column. Include the clock in the selected coordinates.
variable {Edge Axis Task Packet : Type}

def total (f : Edge -> Int) (xs : List Edge) : Int := (xs.map f).sum

def coordinates (f : Edge -> Axis -> Int) (xs : List Edge) : Axis -> Int :=
  fun i => total (fun e => f e i) xs

-- A scaled integer decoder verified column by column works on every compatible history.
theorem reconstruct (allowed : Edge -> Prop) (f : Edge -> Axis -> Int)
    (target : Edge -> Int) (scale : Int) (decode : (Axis -> Int) -> Int)
    (zero : decode (fun _ => 0) = 0)
    (add : forall u v, decode (fun i => u i + v i) = decode u + decode v)
    (columns : forall e, allowed e -> decode (f e) = scale * target e)
    (xs : List Edge) (ok : forall e, e ∈ xs -> allowed e) :
    decode (coordinates f xs) = scale * total target xs := by
  induction xs with
  | nil =>
    change decode (fun _ => 0) = scale * 0
    rw [zero, Int.mul_zero]
  | cons e es ih =>
    have head := columns e (ok e (by simp))
    have tail := ih (fun y hy => ok y (by simp [hy]))
    have step : coordinates f (e :: es) = fun i => f e i + coordinates f es i := by
      funext i
      simp [coordinates, total]
    rw [step, add, head, tail]
    simp [total, Int.mul_add]

theorem equalTotals (x y scale : Int) (nonzero : scale ≠ 0)
    (same : scale * x = scale * y) : x = y :=
  Int.eq_of_mul_eq_mul_left nonzero same

-- A stop child spends on its incoming edge. Later readings never undo the purchase.
inductive Plan (E : Type) where
  | stop
  | offer (next : E -> Plan E)

def unspent : Plan Edge -> List Edge -> Bool
  | .stop, _ => false
  | .offer _, [] => true
  | .offer next, e :: es => unspent (next e) es

-- Histories in the same support have the same possible future edge sequences.
theorem samePlan (a b : Plan Edge) :
    a = b ↔ forall xs, unspent a xs = unspent b xs := by
  constructor
  · rintro rfl xs
    rfl
  · induction a generalizing b with
    | stop =>
      intro h
      cases b with
      | stop => rfl
      | offer g => have := h []; simp [unspent] at this
    | offer f ih =>
      intro h
      cases b with
      | stop => have := h []; simp [unspent] at this
      | offer g =>
        congr 1
        funext e
        exact ih e (g e) (fun xs => h (e :: xs))

-- A message sent before a task is known must separate inequivalent task vectors.
theorem lateTask (a b : Task -> Plan Edge) :
    a = b ↔ forall task xs, unspent (a task) xs = unspent (b task) xs := by
  constructor
  · rintro rfl task xs
    rfl
  · intro h
    exact funext (fun task => (samePlan _ _).mpr (h task))

theorem cannotMerge (reader : Packet -> Task -> List Edge -> Bool)
    (a b : Task -> Plan Edge) (pa pb : Packet)
    (ha : forall task xs, reader pa task xs = unspent (a task) xs)
    (hb : forall task xs, reader pb task xs = unspent (b task) xs)
    (different : a ≠ b) : pa ≠ pb := by
  intro eq
  subst pb
  exact different ((lateTask a b).mpr (fun task xs => (ha task xs).symm.trans (hb task xs)))

end DecisionMemory
