/-
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B resolution.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 compare the number of installed observers for partial and full recovery
BRANCH_STATUS: OPEN
OFF_MOONSHOT: one faulty peer and unknown common drift on finite trays
Lower bound on installed copies for identifying the entire setting.
-/
import Upper
set_option autoImplicit false

namespace Resolution
open FaultDepth

-- A positive number is one plus the number of errors still affordable.
-- Zero denotes a discarded hypothesis.
abbrev Profile := Nat → Nat

def update (v : Profile) (p code : Nat) (b : Bool) : Profile :=
  fun x => if report x p code = b then v x else v x - 1

def debit (copies : Profile) (p : Nat) : Profile :=
  fun i => if i = p then copies i - 1 else copies i

inductive Can : Profile → Profile → Prop
  | done {v c : Profile} (unique : ∀ x y, 0 < v x → 0 < v y → x = y) : Can v c
  | ask {v c : Profile} (p code : Nat) (range : p < 31) (available : 0 < c p)
    (both : ∀ b, Can (update v p code b) (debit c p)) : Can v c

theorem same {i p : Nat} (hi : i < 31) (hp : p < 31) (ne : i ≠ p) (code : Nat) :
    report i p code = report (i+32) p code := by
  have dv : divisor (i+64-p) = divisor (i+32+64-p) := by
    unfold divisor
    have h32 : (i+64-p)%32 ≠ 0 := by omega
    have hh : (i+32+64-p)%32 ≠ 0 := by omega
    simp only [ite_eq_left h32,ite_eq_left hh]
    rw [show (i+64-p)%2 = (i+32+64-p)%2 from by omega,
      show (i+64-p)%4 = (i+32+64-p)%4 from by omega,
      show (i+64-p)%8 = (i+32+64-p)%8 from by omega,
      show (i+64-p)%16 = (i+32+64-p)%16 from by omega]
  simp [report,dv]

theorem hidden {i p : Nat} (hi : i < 15) (hp : p < 31)
    (ne : i ≠ p) (other : i+16 ≠ p) (code : Nat) :
    report i p code = report (i+16) p code := by
  have dv : divisor (i+64-p) = divisor (i+16+64-p) := by
    unfold divisor
    have ha : (i+64-p)%16 ≠ 0 := by omega
    have hb : (i+16+64-p)%16 ≠ 0 := by omega
    simp only [ite_eq_left ha,ite_eq_left hb]
    rw [show (i+64-p)%2 = (i+16+64-p)%2 from by omega,
      show (i+64-p)%4 = (i+16+64-p)%4 from by omega,
      show (i+64-p)%8 = (i+16+64-p)%8 from by omega]
  simp [report,dv]

theorem pairDemand {v c : Profile} (win : Can v c) (i : Nat) (hi : i < 31)
    (a : 0 < v i) (b : 0 < v (i+32)) : v i + v (i+32) ≤ c i + 1 := by
  induction win with
  | done unique => have := unique _ _ a b; omega
  | @ask v c p code hp used _ ih =>
    by_cases agree : report i p code = report (i+32) p code
    · specialize ih (report i p code)
      simp [update,agree,debit] at ih
      split at ih <;> specialize ih a b <;> omega
    · have key : i = p := by
        apply Classical.byContradiction
        intro diff
        exact agree (same hi hp diff code)
      subst p
      by_cases large : 1 < v i
      · specialize ih (report (i+32) i code)
        simp [update,agree,debit] at ih
        omega
      · by_cases large' : 1 < v (i+32)
        · specialize ih (report i i code)
          simp [update,Ne.symm agree,debit] at ih
          omega
        · omega

-- Along the adversarial transcript, the total allowance of both settings
-- at i stays strictly greater than the number of unused copies there.
theorem persist {v c : Profile} {p code : Nat} (hp : p < 31) (used : 0 < c p)
    (both : ∀ b, Can (update v p code b) (debit c p))
    (i : Nat) (hi : i < 31) (hard : c i < v i + v (i+32))
    (answer : Bool) (untouched : i ≠ p → report i p code = answer) :
    debit c p i < update v p code answer i + update v p code answer (i+32) := by
  by_cases hit : i = p
  · subst p
    by_cases equal : report i i code = report (i+32) i code
    · have notBoth : v i = 0 ∨ v (i+32) = 0 := by
        apply Classical.byContradiction
        intro no
        have need := pairDemand (both (report i i code)) i hi
        simp [update,equal,debit] at need
        omega
      simp [debit,update,equal]
      split <;> omega
    · simp [debit,update]
      cases answer <;> cases ha : report i i code <;> cases hb : report (i+32) i code <;>
        simp [ha,hb] at equal ⊢ <;> omega
  · have h1 := untouched hit
    have h2 := (same hi hp hit code).symm.trans h1
    simpa [debit,hit,update,h1,h2] using hard

theorem neighbors {v c : Profile} (win : Can v c) (i : Nat) (hi : i < 15)
    (small : c i < v i + v (i+32)) (near : c (i+16) < v (i+16) + v (i+16+32)) : False := by
  induction win with
  | @done v c unique =>
    have left : ∃ x, (x = i ∨ x = i+32) ∧ 0 < v x := by
      by_cases h : 0 < v i
      · exact ⟨i,Or.inl rfl,h⟩
      exact ⟨i+32,Or.inr rfl,by omega⟩
    have right : ∃ y, (y = i+16 ∨ y = i+16+32) ∧ 0 < v y := by
      by_cases h : 0 < v (i+16)
      · exact ⟨i+16,Or.inl rfl,h⟩
      exact ⟨i+16+32,Or.inr rfl,by omega⟩
    obtain ⟨x,hx,l⟩ := left
    obtain ⟨y,hy,r⟩ := right
    have := unique _ _ l r
    omega
  | @ask v c p code hp used both ih =>
    let answer := if i = p then report (i+16) p code else report i p code
    apply ih answer
    · exact persist hp used both i (by omega) small answer (fun ne => by simp [answer,ne])
    · apply persist hp used both (i+16) (by omega) near answer
      intro ne
      unfold answer
      split
      · rfl
      · rename_i diff
        exact (hidden hi hp diff ne code).symm

def initial (f : Nat) : Profile :=
  fun x => if x%32 < 31 ∧ x < 64 then f+1 else 0

def bill (c : Profile) := c 15 + ((List.range 15).map (fun i => c i + c (i+16))).sum

theorem fullCost {f : Nat} {c : Profile} (win : Can (initial f) c) :
    31*(2*f+1)+15 ≤ bill c := by
  have live (i : Nat) (hi : i < 31) :
      initial f i = f+1 ∧ initial f (i+32) = f+1 := by
    unfold initial
    constructor <;> split <;> omega
  have floorAt (i : Nat) (hi : i < 31) : 2*f+1 ≤ c i := by
    have demand := pairDemand win i hi
    rw [(live i hi).1,(live i hi).2] at demand
    omega
  have bundle (i : Nat) (hi : i < 15) : 4*f+3 ≤ c i + c (i+16) := by
    have a := floorAt i (by omega)
    have b := floorAt (i+16) (by omega)
    have clash := neighbors win i hi
    obtain ⟨l,r⟩ := live i (by omega)
    obtain ⟨u,w⟩ := live (i+16) (by omega)
    rw [l,r,u,w] at clash
    apply Classical.byContradiction
    intro no
    exact clash (by omega) (by omega)
  have amount (xs : List Nat) (small : ∀ i ∈ xs, i < 15) :
      xs.length*(4*f+3) ≤ (xs.map (fun i => c i + c (i+16))).sum := by
    induction xs with
    | nil => simp
    | cons i xs ih =>
      have h := ih (fun j hj => small j (by simp [hj]))
      have hi := bundle i (small i (by simp))
      rw [List.length_cons,Nat.succ_mul,List.map_cons,List.sum_cons]
      omega
  have total := amount (List.range 15) (fun _ m => List.mem_range.mp m)
  rw [List.length_range] at total
  have single := floorAt 15 (by decide)
  unfold bill
  omega

theorem minimum (c : Profile) (win : Can (initial 1) c) : 108 ≤ bill c := fullCost win

abbrev Q := Nat × Nat

def base : List Q :=
  (List.range 31).map (fun p => (p,48)) ++ (List.range 15).map (fun p => (p,96))
def extra : List Q :=
  (List.range 31).map (fun p => (p,63)) ++ (List.range 31).map (fun p => (p,32))

def installed : Nat → List Q
  | 0 => base
  | f+1 => extra ++ installed f

def observed (x : Nat) (q : Q) := report x q.1 q.2

def witness (x y : Nat) : Q :=
  if x%32 = y%32 then (x%32,48) else
  if x%16 = y%16 then (x%16,96) else
  if x%16 ≠ 15 then ((x+16)%32,48) else ((y+16)%32,48)

def marker (x : Nat) : Q := (x%32,if x < 32 then 63 else 32)

def settings := (List.range 64).filter (fun x => x%32 < 31)

def separates (x y : Nat) (q : Q) := observed x q != observed y q

def checkPair (x y : Nat) : Bool :=
  (x == y) ||
    (base.contains (witness x y) && separates x y (witness x y) &&
     extra.contains (marker x) && separates x y (marker x) &&
     extra.contains (marker y) && separates x y (marker y) && marker x != marker y)

set_option maxHeartbeats 4000000 in
theorem checked : (settings.all fun x => settings.all (checkPair x)) = true := by
  decide +kernel

def differs (qs : List Q) (x y : Nat) := (qs.filter (separates x y)).length

theorem distances (x y : Nat) (hx : x ∈ settings) (hy : y ∈ settings) (neq : x ≠ y) :
    1 ≤ differs base x y ∧ 2 ≤ differs extra x y := by
  have h := List.all_eq_true.mp (List.all_eq_true.mp checked x hx) y hy
  simp [checkPair,neq] at h
  obtain ⟨⟨⟨⟨⟨⟨a,b⟩,c⟩,d⟩,e⟩,g⟩,k⟩ := h
  have m : witness x y ∈ base.filter (separates x y) := List.mem_filter.mpr ⟨a,b⟩
  have l : marker x ∈ extra.filter (separates x y) := List.mem_filter.mpr ⟨c,d⟩
  have r : marker y ∈ extra.filter (separates x y) := List.mem_filter.mpr ⟨e,g⟩
  constructor
  · exact List.length_pos_of_mem m
  · unfold differs
    generalize extra.filter (separates x y) = qs at l r ⊢
    match qs with
    | [] => simp at l
    | [_] => simp at l r; exact False.elim (k (l.trans r.symm))
    | _::_::_ => simp

theorem distance (f x y : Nat) (hx : x ∈ settings) (hy : y ∈ settings) (neq : x ≠ y) :
    2*f+1 ≤ differs (installed f) x y := by
  have bounds := distances x y hx hy neq
  induction f with
  | zero => exact bounds.1
  | succ f ih =>
    have add : differs (installed (f+1)) x y = differs extra x y + differs (installed f) x y := by
      simp [installed,differs]
    omega

def countFor (qs : List Q) : Profile := fun p => (qs.map Prod.fst).count p

theorem usable (f : Nat) :
    (installed f).length = 31*(2*f+1)+15 ∧ ∀ q ∈ installed f, q.1 < 31 := by
  induction f with
  | zero => decide +kernel
  | succ f ih =>
    constructor
    · rw [installed,List.length_append,ih.1]
      have sz : extra.length = 62 := by decide
      omega
    · intro q h
      rw [installed,List.mem_append] at h
      rcases h with a|a
      · have ok : ∀ q ∈ extra, q.1 < 31 := by decide +kernel
        exact ok q a
      · exact ih.2 q a

theorem sufficient (qs : List Q) (v : Profile) (legal : ∀ q ∈ qs, q.1 < 31)
    (room : ∀ x y, x ≠ y → 0 < v x → 0 < v y → v x + v y ≤ differs qs x y + 1) :
    Can v (countFor qs) := by
  induction qs generalizing v with
  | nil =>
    apply Can.done
    intro x y hx hy
    apply Classical.byContradiction
    intro ne
    have bound := room x y ne hx hy
    simp [differs] at bound
    omega
  | cons q qs ih =>
    apply Can.ask q.1 q.2 (legal q (by simp)) (by simp [countFor])
    intro b
    have eq : debit (countFor (q::qs)) q.1 = countFor qs := by
      funext i
      by_cases hi : i = q.1
      · simp [debit,countFor,hi]
      · simp [debit,countFor,hi,Ne.symm hi]
    rw [eq]
    apply ih _ (fun u hu => legal u (by simp [hu]))
    intro x y ne hx hy
    have bound := room x y ne (by unfold update at hx; split at hx <;> omega)
      (by unfold update at hy; split at hy <;> omega)
    have cut : differs (q::qs) x y =
        (if report x q.1 q.2 = report y q.1 q.2 then 0 else 1) + differs qs x y := by
      by_cases test : report x q.1 q.2 = report y q.1 q.2
      · simp [differs,separates,observed,test]
      · have yes : separates x y q = true := by simp [separates,observed,test]
        simp [differs,yes,test,Nat.add_comm]
    rw [cut] at bound
    unfold update at hx hy ⊢
    cases b <;> cases ha : report x q.1 q.2 <;> cases hb : report y q.1 q.2 <;>
      simp [ha,hb] at hx hy bound ⊢ <;> omega

theorem achieved (f : Nat) : Can (initial f) (countFor (installed f)) := by
  apply sufficient _ _ (usable f).2
  intro x y ne hx hy
  have mem (z : Nat) (hz : 0 < initial f z) : z ∈ settings := by
    unfold initial at hz
    simp [settings]
    split at hz <;> omega
  have d := distance f x y (mem x hx) (mem y hy) ne
  unfold initial
  split <;> split <;> omega

theorem addCost (qs rs : List Q) :
    bill (countFor (qs++rs)) = bill (countFor qs) + bill (countFor rs) := by
  have plus (i : Nat) : countFor (qs++rs) i = countFor qs i + countFor rs i := by
    simp [countFor]
  have sum (xs : List Nat) :
      (xs.map (fun i => countFor (qs++rs) i + countFor (qs++rs) (i+16))).sum =
      (xs.map (fun i => countFor qs i + countFor qs (i+16))).sum +
      (xs.map (fun i => countFor rs i + countFor rs (i+16))).sum := by
    induction xs with
    | nil => rfl
    | cons i xs ih =>
      simp only [List.map_cons,List.sum_cons]
      rw [ih,plus,plus]
      omega
  unfold bill
  rw [sum,plus]
  omega

theorem optimal (f : Nat) :
    Can (initial f) (countFor (installed f)) ∧
    bill (countFor (installed f)) = 46+62*f ∧
    ∀ c, Can (initial f) c → 46+62*f ≤ bill c := by
  refine ⟨achieved f,?_, fun c win => ?_⟩
  · induction f with
    | zero => decide +kernel
    | succ f ih =>
      have cost : bill (countFor extra) = 62 := by decide +kernel
      rw [installed,addCost,ih,cost]
      omega
  · have bound := fullCost win
    omega

#print axioms same
#print axioms hidden
#print axioms pairDemand
#print axioms persist
#print axioms neighbors
#print axioms fullCost
#print axioms minimum
#print axioms checked
#print axioms distances
#print axioms distance
#print axioms usable
#print axioms sufficient
#print axioms achieved
#print axioms addCost
#print axioms optimal

end Resolution
