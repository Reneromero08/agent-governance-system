/-
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B proof.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 price a truthful message before a shared Compass purchase
BRANCH_STATUS: OPEN
OFF_MOONSHOT: one-way communication on a finite calibration family
OFF-FRAME: resolves the addressed private setting

Prepend the thirteen modules listed in proof.py.
-/
set_option autoImplicit false
namespace Advice
open Action Wiring Inventory Placement

variable {I W J A : Type} [DecidableEq A]

-- A single representative table at an interior vertex must force
-- both its incident conflicts. Neither the sender nor the decoder
-- is otherwise restricted to a local position code.
def Hard (S : J → Sensor W I) (rep : I → J) (mark : I → Bool) : I → List I → Prop
  | i, [] => mark i = false
  | i, j::xs => (mark i = true → Conflict (S (rep i)) i j) ∧
      (mark j = true → Conflict (S (rep j)) i j) ∧ Hard S rep mark j xs

def group (S : J → Sensor W I) (send : J → A) (c : A) :
    {z : J // send z = c} → Sensor W I := fun z => S z.val

def keep (mark : I → Bool) (label : I → A) (c : A) (i : I) :=
  mark i && decide (label i = c)

variable {S : J → Sensor W I} {rep : I → J} {mark : I → Bool}

theorem pooled (send : J → A) (c : A) (i : I) (xs : List I)
    (hard : Hard S rep mark i xs) :
    Threat (group S send c) (keep mark (send ∘ rep) c) i xs := by
  induction xs generalizing i with
  | nil =>
    change mark i = false at hard
    simp [Threat,keep,hard]
  | cons j xs ih =>
    rw [Hard] at hard
    rw [Threat]
    refine ⟨?_, ih j hard.2.2⟩
    intro hit
    simp only [keep,Bool.and_eq_true,decide_eq_true_eq,Function.comp_apply] at hit
    rcases hit with ⟨on,eq⟩ | ⟨on,eq⟩
    · exact ⟨⟨rep i,eq⟩, hard.1 on⟩
    · exact ⟨⟨rep j,eq⟩, hard.2.1 on⟩

theorem used (label : I → A) (c : A) (xs : List I)
    (positive : 0 < amount (keep mark label c) xs) :
    ∃ i, label i = c := by
  induction xs with
  | nil => simp [amount] at positive
  | cons i xs ih =>
    by_cases eq : label i = c
    · exact ⟨i,eq⟩
    · apply ih
      simpa [amount,keep,eq] using positive

-- Count marked sites whose messages occur in the given list.
def listed (mark : I → Bool) (label : I → A) (cs : List A) (i : I) :=
  mark i && decide (label i ∈ cs)

theorem peel (mark : I → Bool) (label : I → A) (c : A) (cs : List A) (xs : List I) :
    amount (listed mark label (c::cs)) xs ≤
    amount (keep mark label c) xs + amount (listed mark label cs) xs := by
  induction xs with
  | nil => simp [amount]
  | cons i xs ih =>
    by_cases eq : label i = c <;> by_cases mem : label i ∈ cs <;>
      cases tag : mark i <;> simp [amount,listed,keep,eq,mem,tag] at ih ⊢ <;> omega

theorem slots (mark : I → Bool) (label : I → A) (cs : List A) (xs : List I)
    {limit : Nat} (cap : ∀ c, amount (keep mark label c) xs ≤ limit) :
    amount (listed mark label cs) xs ≤ cs.length * limit := by
  induction cs with
  | nil =>
    induction xs with
    | nil => simp [amount]
    | cons i xs ih =>
      have tail (c : A) : amount (keep mark label c) xs ≤ limit := by
        have h := cap c
        simp [amount] at h ⊢
        omega
      specialize ih tail
      simpa [amount,listed] using ih
  | cons c cs ih =>
    have h := peel mark label c cs xs
    have room := cap c
    rw [List.length_cons,Nat.add_mul,Nat.one_mul]
    omega

variable [DecidableEq I] {send : J → A} {stock : A → Stock I} {f h : Nat}

-- The receiver may learn the true table and change its entire plan
-- after buying. Only its stock depends exclusively on the message.
def Feasible (S : J → Sensor W I) (send : J → A) (stock : A → Stock I) (f : Nat) :=
  ∀ z, ∃ t, Fits t (stock (send z)) ∧ Evidence.Works (S z) t f

omit [DecidableEq A] in
theorem choose (plans : Feasible S send stock f) (c : A) :
    Places (group S send c) (stock c) f := by
  intro z
  obtain ⟨j,hj⟩ := z
  subst c
  exact plans j

theorem perMessage (base : W) (hide : ∀ z, Private (S z))
    (plans : Feasible S send stock f)
    {a b i : I} {xs : List I}
    (axes : ∀ z, Conflict (S z) a b)
    (adj : ∀ z, ∀ j ∈ i::xs, Conflict (S z) a j ∧ Conflict (S z) b j)
    (head : mark i = false) (hard : Hard S rep mark i xs)
    (size : 2 ≤ (i::xs).length)
    (price : ∀ z, billOf (stock (send z)) (a::b::i::xs) ≤
      (a::b::i::xs).length * (2*f+1) + (2+h)) (c : A) :
    amount (keep mark (send ∘ rep) c) (i::xs) ≤ 2*h-1 := by
  by_cases live : 0 < amount (keep mark (send ∘ rep) c) (i::xs)
  · obtain ⟨j,eq⟩ := used _ _ _ live
    change send (rep j) = c at eq
    let z : {w : J // send w = c} := ⟨rep j,eq⟩
    have ab : Edge (group S send c) a b := ⟨z,axes (rep j)⟩
    have links (x : I) (hx : x ∈ i::xs) :
        Edge (group S send c) a x ∧ Edge (group S send c) b x :=
      ⟨⟨z,(adj (rep j) x hx).1⟩,⟨z,(adj (rep j) x hx).2⟩⟩
    have bound := pathBill (S := group S send c) base (fun y => hide y.val) (choose plans c)
      ab _ i xs links (show keep mark (send ∘ rep) c i = false by simp [keep,head])
      (pooled send c i xs hard) size live
    have paid := price (rep j)
    rw [eq] at paid
    omega
  · omega

theorem capacity (base : W) (hide : ∀ z, Private (S z))
    (plans : Feasible S send stock f)
    {a b i : I} {xs : List I}
    (axes : ∀ z, Conflict (S z) a b)
    (adj : ∀ z, ∀ j ∈ i::xs, Conflict (S z) a j ∧ Conflict (S z) b j)
    (head : mark i = false) (hard : Hard S rep mark i xs)
    (size : 2 ≤ (i::xs).length)
    (price : ∀ z, billOf (stock (send z)) (a::b::i::xs) ≤
      (a::b::i::xs).length * (2*f+1) + (2+h))
    (cs : List A) (all : ∀ z, send z ∈ cs) :
    amount mark (i::xs) ≤ cs.length * (2*h-1) := by
  have cap := perMessage base hide plans axes adj head hard size price
  have result := slots mark (send ∘ rep) cs (i::xs) cap
  have eq : listed mark (send ∘ rep) cs = mark := by
    funext j
    simp [listed,all]
  rw [eq] at result
  exact result

-- Consequence at the individual bill, for any finite number of sites.
theorem exactPrice (base : W) (hide : ∀ z, Private (S z))
    (plans : Feasible S send stock f)
    {a b i : I} {xs : List I}
    (axes : ∀ z, Conflict (S z) a b)
    (adj : ∀ z, ∀ j ∈ i::xs, Conflict (S z) a j ∧ Conflict (S z) b j)
    (head : mark i = false) (hard : Hard S rep mark i xs)
    (size : 2 ≤ (i::xs).length)
    (price : ∀ z, billOf (stock (send z)) (a::b::i::xs) ≤
      (a::b::i::xs).length * (2*f+1) + 3)
    (cs : List A) (all : ∀ z, send z ∈ cs) :
    amount mark (i::xs) ≤ cs.length := by
  simpa using capacity (h := 1) base hide plans axes adj head hard size price cs all

-- Integer ceiling with positive inputs. The capacity inequality is
-- equivalent to the proposed price bound, including zero upgrades.
theorem threshold (n labels h : Nat) (sites : 0 < n) (menu : 0 < labels) :
    n ≤ labels * (2*h-1) ↔ 1 + ((n-1)/labels+1)/2 ≤ h := by
  rw [Nat.mul_comm]
  have q : (n-1)/labels < 2*h-1 ↔ n-1 < (2*h-1)*labels :=
    Nat.div_lt_iff_lt_mul menu
  generalize (n-1)/labels = t at q ⊢
  omega

theorem budget (base : W) (hide : ∀ z, Private (S z))
    (plans : Feasible S send stock f)
    {a b i : I} {xs : List I}
    (axes : ∀ z, Conflict (S z) a b)
    (adj : ∀ z, ∀ j ∈ i::xs, Conflict (S z) a j ∧ Conflict (S z) b j)
    (head : mark i = false) (hard : Hard S rep mark i xs)
    (size : 2 ≤ (i::xs).length)
    (price : ∀ z, billOf (stock (send z)) (a::b::i::xs) ≤
      (a::b::i::xs).length * (2*f+1) + (2+h))
    (cs : List A) (all : ∀ z, send z ∈ cs)
    (sites : 0 < amount mark (i::xs)) (menu : 0 < cs.length) :
    1 + ((amount mark (i::xs)-1)/cs.length+1)/2 ≤ h :=
  (threshold _ _ _ sites menu).mp (capacity base hide plans axes adj head hard size price cs all)
#print axioms pooled
#print axioms used
#print axioms peel
#print axioms slots
#print axioms choose
#print axioms perMessage
#print axioms capacity
#print axioms exactPrice
#print axioms threshold
#print axioms budget
end Advice
