/-
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B proof.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 distinguish knowing the price from knowing where to pay
BRANCH_STATUS: OPEN
OFF_MOONSHOT: anonymous categorical samples with a global corruption allowance
OFF-FRAME: resolves the addressed private setting

Prepend the twelve modules listed in proof.py.
-/
set_option autoImplicit false
namespace Placement
open Action Wiring Inventory

variable {I W J : Type} [DecidableEq I]
variable {S : J → Sensor W I} {d : Stock I} {f : Nat}

-- Buy once. The decoder may depend on the revealed table.
def Places (S : J → Sensor W I) (d : Stock I) (f : Nat) :=
  ∀ z, ∃ t, Fits t d ∧ Evidence.Works (S z) t f

def Edge (S : J → Sensor W I) (i j : I) := ∃ z, Conflict (S z) i j

def extra (d : Stock I) (f : Nat) (i : I) := d i - (2*f+1)

def total (d : Stock I) (f : Nat) (xs : List I) := (xs.map (extra d f)).sum

theorem minimum (base : W) (z : J) (hide : ∀ j, Private (S j))
    (plan : Places S d f) (i : I) : 2*f+1 ≤ d i := by
  obtain ⟨t,bank,ok⟩ := plan z
  have h := demand (hide z) (realizable _ bank ok.1) base i (Nat.succ_pos f) (Nat.succ_pos f)
  omega

theorem account (base : W) (z : J) (hide : ∀ j, Private (S j))
    (plan : Places S d f) (xs : List I) :
    billOf d xs = xs.length * (2*f+1) + total d f xs := by
  induction xs with
  | nil => simp [billOf,total]
  | cons i xs ih =>
    have floor := minimum base z hide plan i
    simp [billOf,total,Nat.add_mul] at ih ⊢
    have e : extra d f i = d i - (2*f+1) := rfl
    omega

theorem pair (base : W) (hide : ∀ j, Private (S j))
    (plan : Places S d f) {i j : I} (hit : Edge S i j) :
    1 ≤ extra d f i + extra d f j := by
  obtain ⟨z,edge⟩ := hit
  obtain ⟨t,bank,ok⟩ := plan z
  have lo := minimum base z hide plan i
  have hi := minimum base z hide plan j
  have h := cover base (hide z) bank (stable base ok.1 ok.2) i j edge
  unfold extra
  apply Classical.byContradiction
  intro no
  exact h (by simp [Thin]; omega) (by simp [Thin]; omega)

-- Each pair can use a *different* table and hence a different decoder.
def endpoints : List (I × I) → List I
  | [] => []
  | (i,j)::ps => i::j::endpoints ps

theorem matching (base : W) (hide : ∀ j, Private (S j))
    (plan : Places S d f) (ps : List (I × I))
    (hits : ∀ p ∈ ps, Edge S p.1 p.2) :
    ps.length ≤ total d f (endpoints ps) := by
  induction ps with
  | nil => exact Nat.zero_le _
  | cons p ps ih =>
    have h := pair base hide plan (hits p (by simp))
    specialize ih (fun a ha => hits a (by simp [ha]))
    simp only [endpoints,List.length_cons,total,List.map_cons,List.sum_cons] at ih ⊢
    omega

theorem chargeAll (base : W) (hide : ∀ j, Private (S j))
    (plan : Places S d f) (a : I) (xs : List I)
    (own : ∀ i ∈ xs, Edge S a i) (low : extra d f a = 0) :
    xs.length ≤ total d f xs := by
  induction xs with
  | nil => exact Nat.zero_le _
  | cons i xs ih =>
    have h := pair base hide plan (own i (by simp))
    specialize ih (fun j hj => own j (by simp [hj]))
    simp only [List.length_cons,total,List.map_cons,List.sum_cons] at ih ⊢
    omega

-- Sacrificing an observer upgrade forces every peer to pay.
theorem premium (base : W) (hide : ∀ j, Private (S j))
    (plan : Places S d f) {a b : I} {xs : List I} (axes : Edge S a b)
    (adj : ∀ i ∈ xs, Edge S a i ∧ Edge S b i)
    {k : Nat} (room : k < xs.length) (bound : k ≤ total d f xs) :
    (a::b::xs).length * (2*f+1) + (2+k) ≤ billOf d (a::b::xs) := by
  have ab := pair base hide plan axes
  obtain ⟨z,_⟩ := axes
  rw [account base z hide plan]
  have first := chargeAll base hide plan a xs (fun i h => (adj i h).1)
  have second := chargeAll base hide plan b xs (fun i h => (adj i h).2)
  have eq : total d f (a::b::xs) = extra d f a + (extra d f b + total d f xs) := by
    simp [total]
  rw [eq]
  omega

-- For a path, mark each still-uncertain vertex. A marked endpoint
-- makes the adjacent edge a possible conflict. Endpoints are clear.
def Threat (S : J → Sensor W I) (mark : I → Bool) : I → List I → Prop
  | i, [] => mark i = false
  | i, j::xs => ((mark i = true ∨ mark j = true) → Edge S i j) ∧ Threat S mark j xs

def amount (mark : I → Bool) (xs : List I) := (xs.map (fun i => (mark i).toNat)).sum

-- Charge the first incident edge separately when the path starts
-- clear. Each later paid vertex can cover at most two such edges.
theorem incident (base : W) (hide : ∀ j, Private (S j))
    (plan : Places S d f) (mark : I → Bool) (i : I) (xs : List I)
    (ok : Threat S mark i xs) :
    amount mark (i::xs) + (if mark i = false ∧ 0 < amount mark (i::xs) then 1 else 0)
      ≤ extra d f i + 2 * total d f xs := by
  induction xs generalizing i with
  | nil =>
    change mark i = false at ok
    simp [amount, ok]
  | cons j xs ih =>
    rw [Threat] at ok
    specialize ih j ok.2
    have h : (mark i = true ∨ mark j = true) → 1 ≤ extra d f i + extra d f j :=
      fun e => pair base hide plan (ok.1 e)
    cases hi : mark i <;> cases hj : mark j <;>
      simp [hi,hj,amount,total] at h ih ⊢ <;> first | omega | split <;> omega

omit [DecidableEq I] in
theorem width (mark : I → Bool) (xs : List I) : amount mark xs ≤ xs.length := by
  induction xs with
  | nil => simp [amount]
  | cons i xs ih =>
    cases hi : mark i <;> simp [amount,hi] at ih ⊢ <;> omega

-- Handles every nonempty uncertainty set, without any constraint
-- that the edge witnesses be jointly attainable.
theorem pathBill (base : W) (hide : ∀ j, Private (S j))
    (plan : Places S d f) {a b : I} (axes : Edge S a b)
    (mark : I → Bool) (i : I) (xs : List I)
    (adj : ∀ j ∈ i::xs, Edge S a j ∧ Edge S b j)
    (head : mark i = false) (ok : Threat S mark i xs)
    (size : 2 ≤ (i::xs).length) (live : 0 < amount mark (i::xs)) :
    (a::b::i::xs).length * (2*f+1) + (3 + amount mark (i::xs)/2)
        ≤ billOf d (a::b::i::xs) := by
  have h := incident base hide plan mark i xs ok
  simp only [head,live,and_self,ite_true] at h
  have len := width mark xs
  have e : amount mark (i::xs) = amount mark xs := by simp [amount,head]
  have eq : total d f (i::xs) = extra d f i + total d f xs := by simp [total]
  have pay : 1 + amount mark (i::xs)/2 ≤ total d f (i::xs) := by omega
  have room : 1 + amount mark (i::xs)/2 < (i::xs).length := by
    simp only [List.length_cons] at size ⊢
    omega
  have cost := premium base hide plan axes adj room pay
  omega

-- List the observers, the disjoint pairs and the remaining peers
-- once each. This works whether or not the peer order is a path.
theorem matchingBill (base : W) (hide : ∀ j, Private (S j))
    (plan : Places S d f) {a b : I} (axes : Edge S a b)
    (ps : List (I × I)) (rest : List I)
    (hits : ∀ p ∈ ps, Edge S p.1 p.2)
    (adj : ∀ i ∈ endpoints ps ++ rest, Edge S a i ∧ Edge S b i)
    (room : ps.length < (endpoints ps ++ rest).length) :
    (a::b::(endpoints ps ++ rest)).length * (2*f+1) + (2+ps.length)
      ≤ billOf d (a::b::(endpoints ps ++ rest)) := by
  apply premium base hide plan axes adj room
  have h := matching base hide plan ps hits
  simp only [total,List.map_append,List.sum_append] at h ⊢
  omega

omit [DecidableEq I] in
theorem includeOne (d : Stock I) (f : Nat) (xs : List I)
    (i : I) (inside : i ∈ xs) : extra d f i ≤ total d f xs := by
  induction xs with
  | nil => simp at inside
  | cons j xs ih =>
    simp only [total,List.map_cons,List.sum_cons] at ih ⊢
    rcases List.mem_cons.mp inside with e | h
    · subst j
      omega
    · specialize ih h
      omega

-- One joined group is enough even when no conflict edge is known.
theorem joinedBill (base : W) (hide : ∀ j, Private (S j))
    (plan : Places S d f) {a b : I} (axes : Edge S a b)
    (xs : List I) (adj : ∀ i ∈ xs, Edge S a i ∧ Edge S b i)
    (many : 1 < xs.length) (z : J) (axis : I → Prop)
    (flat : Ambiguous.Cliques (S z) axis)
    (outside : ∀ i ∈ xs, ¬ axis i)
    (joined : TwoPaths.Joined (S z) axis (fun i => i ∈ xs))
    (i j : I) (hi : i ∈ xs) (hj : j ∈ xs) (ne : i ≠ j) :
    (a::b::xs).length * (2*f+1) + 3 ≤ billOf d (a::b::xs) := by
  obtain ⟨t,stock,ok⟩ := plan z
  obtain ⟨q,hq,h⟩ := TwoPaths.pay _ joined i j hi hj ne outside base (hide z)
    flat stock ok.1 ok.2
  apply premium base hide plan axes adj many
  have part := includeOne d f xs q hq
  unfold extra at part
  omega

-- Relative to any individual bill at the stated price. Covers any
-- number r of added confirmations leaving at least one marked peer.
theorem gap (base : W) (hide : ∀ j, Private (S j))
    (plan : Places S d f) {a b : I} (axes : Edge S a b)
    (mark : I → Bool) (i : I) (xs : List I)
    (adj : ∀ j ∈ i::xs, Edge S a j ∧ Edge S b j)
    (head : mark i = false) (ok : Threat S mark i xs)
    (k r : Nat) (size : (i::xs).length = 2*k)
    (count : amount mark (i::xs) + r + 2 = 2*k)
    (live : 0 < amount mark (i::xs))
    (single : Nat) (bill : single = (a::b::i::xs).length * (2*f+1) + 3) :
    single + (k - 1 - (r+1)/2) ≤ billOf d (a::b::i::xs) := by
  have h := pathBill base hide plan axes mark i xs adj head ok (by omega) live
  omega

#print axioms minimum
#print axioms account
#print axioms pair
#print axioms matching
#print axioms chargeAll
#print axioms premium
#print axioms incident
#print axioms width
#print axioms pathBill
#print axioms matchingBill
#print axioms includeOne
#print axioms joinedBill
#print axioms gap
end Placement
