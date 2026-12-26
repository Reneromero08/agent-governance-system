/-
A packet meeting every allowed translated pair at exactly one
endpoint is a binary coloring. This proof permits arbitrary natural
numbers as finite bit strings, with no fixed dimension.
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_sampling.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 identify a useful extra action from paid noisy outcomes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: bounded simulations on restored sign columns
-/
import Std
set_option autoImplicit false
namespace Cover

abbrev Directions := Nat → Prop
def allowed (D : Directions) (xs : List Nat) := ∀ d ∈ xs, D d
def total : List Nat → Nat
  | [] => 0
  | a :: rest => a ^^^ total rest

def works (D : Directions) (f : Nat → Nat) :=
  ∀ d, D d → ∀ x, f (x ^^^ d) + f x = 1

def consistent (D : Directions) :=
  ∀ xs : List Nat, allowed D xs → total xs = 0 → xs.length % 2 = 0

variable {D : Directions}

theorem join (xs ys : List Nat) : total (xs ++ ys) = total xs ^^^ total ys := by
  induction xs with
  | nil => simp [total]
  | cons a xs ih => simp [total, ih, Nat.xor_assoc]

theorem prepend {d : Nat} {xs : List Nat} (hd : D d) (h : allowed D xs) :
    allowed D (d :: xs) := by
  intro u hu
  rcases List.mem_cons.mp hu with eq | inside
  · exact eq ▸ hd
  · exact h u inside

theorem walk {f : Nat → Nat} (ok : works D f) (xs : List Nat)
    (h : allowed D xs) :
    (xs.length % 2 = 0 → f (total xs) = f 0) ∧
    (xs.length % 2 = 1 → f (total xs) + f 0 = 1) := by
  induction xs with
  | nil => simp [total]
  | cons d xs ih =>
    have step := ok d (h d (by simp)) (total xs)
    have prev := ih (fun e he => h e (by simp [he]))
    rw [total, Nat.xor_comm d, List.length_cons]
    omega

theorem necessary {f : Nat → Nat} (ok : works D f) : consistent D := by
  intro xs h hz
  have loop := (walk ok xs h).2
  rw [hz] at loop
  omega

theorem determined (ok : consistent D) (xs ys : List Nat)
    (a : allowed D xs) (b : allowed D ys) (eq : total xs = total ys) :
    xs.length % 2 = ys.length % 2 := by
  have valid : allowed D (xs ++ ys) := by
    intro d hd
    rcases List.mem_append.mp hd with h | h
    · exact a d h
    · exact b d h
  have joined := ok (xs ++ ys) valid (by rw [join, eq, Nat.xor_self])
  rw [List.length_append] at joined
  omega

def near (D : Directions) (x y : Nat) :=
  ∃ xs : List Nat, allowed D xs ∧ total xs = x ^^^ y

theorem shift {d : Nat} (hd : D d) (x y : Nat) (h : near D x y) :
    near D (x ^^^ d) y := by
  obtain ⟨xs, hx, eq⟩ := h
  exact ⟨d :: xs, prepend hd hx, by rw [total, eq, Nat.xor_comm x d, Nat.xor_assoc]⟩

theorem same_class {d : Nat} (hd : D d) (x : Nat) :
    near D (x ^^^ d) = near D x := by
  funext y
  apply propext
  constructor
  · intro h
    simpa [Nat.xor_assoc] using shift hd _ _ h
  · exact shift hd x y

theorem nonempty (D : Directions) (x : Nat) : ∃ y, near D x y :=
  ⟨x, [], by simp [allowed], by simp [total]⟩

noncomputable def point (p : Nat → Prop) (h : ∃ x, p x) := Classical.choose h
noncomputable def origin (D : Directions) (x : Nat) := point (near D x) (nonempty D x)

theorem point_eq {p q : Nat → Prop} (a : ∃ y, p y) (b : ∃ y, q y)
    (eq : p = q) : point p a = point q b := by
  subst q
  rfl

theorem connected (D : Directions) (x : Nat) : near D x (origin D x) :=
  Classical.choose_spec (nonempty D x)

noncomputable def route (D : Directions) (x : Nat) :=
  Classical.choose (connected D x)

theorem valid (D : Directions) (x : Nat) :
    allowed D (route D x) ∧ total (route D x) = x ^^^ origin D x :=
  Classical.choose_spec (connected D x)

noncomputable def paint (D : Directions) (x : Nat) := (route D x).length % 2

theorem sufficient (ok : consistent D) : works D (paint D) := by
  intro d hd x
  have common : origin D (x ^^^ d) = origin D x := point_eq _ _ (same_class hd x)
  have eq : total (d :: route D x) = total (route D (x ^^^ d)) := by
    rw [total, (valid D x).2, (valid D (x ^^^ d)).2, common,
        Nat.xor_comm x d, Nat.xor_assoc]
  have parity := determined ok _ _ (prepend hd (valid D x).1) (valid D (x ^^^ d)).1 eq
  unfold paint
  rw [List.length_cons] at parity
  omega

theorem criterion :
    (∃ f : Nat → Nat, (∀ x, f x ≤ 1) ∧ works D f) ↔ consistent D := by
  constructor
  · rintro ⟨_, _, ok⟩
    exact necessary ok
  · intro ok
    exact ⟨paint D, fun x => by unfold paint; omega, sufficient ok⟩

theorem triangle {a b : Nat} (ha : D a) (hb : D b) (hc : D (a ^^^ b)) :
    ¬ consistent D := by
  intro h
  have bad := h [a ^^^ b, a, b] (prepend hc (prepend ha (prepend hb (by simp [allowed]))))
    (by simp only [total, Nat.xor_zero, Nat.xor_self])
  simp at bad

end Cover
#print axioms Cover.join
#print axioms Cover.prepend
#print axioms Cover.walk
#print axioms Cover.necessary
#print axioms Cover.determined
#print axioms Cover.shift
#print axioms Cover.same_class
#print axioms Cover.nonempty
#print axioms Cover.point_eq
#print axioms Cover.connected
#print axioms Cover.valid
#print axioms Cover.sufficient
#print axioms Cover.criterion
#print axioms Cover.triangle
