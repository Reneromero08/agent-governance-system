/-
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B verify.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 identify what remains observable when the reference moves
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact pulse model on shifted primitive sums
What can be identified with a shifted reset and a changed command tray?
-/
import Std
set_option autoImplicit false
set_option maxHeartbeats 1200000

namespace Reference
variable {a b c d m n p q r s u x y z k w : Nat}

theorem cancelMod (h : (x+c) % m = (y+c) % m) : x % m = y % m := by
  obtain ⟨i,j,e⟩ := Nat.mod_eq_mod_iff.mp h
  exact Nat.mod_eq_mod_iff.mpr ⟨i,j,by omega⟩

-- Extend the relabelling periodically from a complete tray to Nat.
-- Positive pairs and triples alone already force additivity.
theorem additive (f : Nat → Nat) (positive : 0 < m)
    (pair : ∀ i j, m ∣ i+j+b → m ∣ f i+f j+c)
    (triple : ∀ i j t, m ∣ i+j+t+b → m ∣ f i+f j+f t+c)
    (i j : Nat) : f (i+j) % m = (f i+f j) % m := by
  let t := (m-1)*(i+j+b)
  have e : m ∣ i+j+t+b := by
    have eq : m*(i+j+b) = (m-1)*(i+j+b)+(i+j+b) := by
      conv => lhs; lhs; rw [← Nat.sub_add_cancel positive]
      rw [Nat.succ_mul]
    rw [show i+j+t+b = m*(i+j+b) from by dsimp [t]; omega]
    exact Nat.dvd_mul_right _ _
  have left := Nat.dvd_iff_mod_eq_zero.mp (pair (i+j) t e)
  have right := Nat.dvd_iff_mod_eq_zero.mp (triple i j t e)
  rw [Nat.add_assoc] at left
  rw [Nat.add_assoc (f i+f j)] at right
  exact cancelMod (left.trans right.symm)

theorem generator (f : Nat → Nat)
    (add : ∀ i j, f (i+j) % m = (f i+f j) % m) (t : Nat) :
    f t % m = (f 1*t) % m := by
  induction t with
  | zero =>
    have h : (f 0+f 0) % m = (0+f 0) % m := by simpa using (add 0 0).symm
    simpa using cancelMod h
  | succ t ih =>
    rw [add, Nat.mul_succ, ← Nat.mod_add_mod, ih, Nat.mod_add_mod]

theorem unitScale (f : Nat → Nat)
    (add : ∀ i j, f (i+j) % m = (f i+f j) % m)
    (ontoOne : ∃ i, f i % m = 1) : m.Coprime (f 1) := by
  obtain ⟨i,rfl'⟩ := ontoOne
  rw [generator f add] at rfl'
  have h := (Nat.dvd_mod_iff (Nat.gcd_dvd_left m (f 1))).mpr
    (Nat.dvd_mul_right_of_dvd (Nat.gcd_dvd_right m (f 1)) i)
  rw [rfl'] at h
  exact Nat.dvd_one.mp h

-- The base includes the preparation. Each label contributes its
-- weighted effect. Scaling both leaves all finite transcripts intact.
def signal (e : Nat → Nat) : List Nat → Nat
  | [] => 0
  | j :: js => e j + signal e js

theorem scaleWords (e f : Nat → Nat)
    (law : ∀ j, f j % m = (u*e j) % m) (js : List Nat) :
    signal f js % m = (u*signal e js) % m := by
  induction js with
  | nil => simp [signal]
  | cons j js ih =>
    simp only [signal,Nat.mul_add]
    rw [Nat.add_mod, law, ih, ← Nat.add_mod]

theorem allWords (e f : Nat → Nat) (co : m.Coprime u)
    (law : ∀ j, f j % m = (u*e j) % m)
    (base : c % m = (u*b) % m) (js : List Nat) :
    m ∣ c+signal f js ↔ m ∣ b+signal e js := by
  rw [Nat.dvd_iff_mod_eq_zero, Nat.add_mod, base, scaleWords e f law, ← Nat.add_mod,
      ← Nat.mul_add, ← Nat.dvd_iff_mod_eq_zero]
  exact ⟨co.dvd_of_dvd_mul_left, fun h => Nat.dvd_mul_left_of_dvd h _⟩

-- Applies to any metric with a certified separation for disagreeing outputs.
theorem separation {A B : Type} (dist : A → A → Nat) (answer : A → B)
    (old left right : A) (budget gap : Nat)
    (minimum : answer left ≠ answer right → gap ≤ dist left right)
    (triangle : dist left right ≤ dist old left + dist old right)
    (l : dist old left ≤ budget) (r' : dist old right ≤ budget)
    (safe : 2*budget < gap) : answer left = answer right := by
  apply Classical.byContradiction
  intro h
  have := minimum h
  omega

theorem collision {World Evidence Output : Type}
    (obs : World → Evidence) (goal : World → Output)
    (v w' : World) (same : obs v = obs w') (different : goal v ≠ goal w') :
    ¬ ∃ f : Evidence → Output, ∀ t, f (obs t) = goal t := by
  rintro ⟨f,h⟩
  exact different ((h v).symm.trans ((congrArg f same).trans (h w')))

-- All coordinates here include the common unit used to normalize a.
-- z hits at the old origin and q on x. The suffix w sums to -kz.
theorem level (pos : 0 < k) (old : k*p ∣ b+z)
    (now : k*p ∣ b+x+q) (word : k*p ∣ k*z+w) :
    k*p ∣ b+x+(k+1)*q+w ↔ p ∣ x := by
  have h := Nat.dvd_add (Nat.dvd_mul_left_of_dvd now (k+1)) word
  have e : (k+1)*(b+x+q)+(k*z+w) = b+x+(k+1)*q+w+k*x+k*(b+z) := by
    simp only [Nat.mul_add,Nat.succ_mul]
    omega
  rw [e, Nat.dvd_add_left (Nat.dvd_mul_left_of_dvd old k)] at h
  rw [← Nat.mul_dvd_mul_iff_left (b := p) (c := x) pos]
  exact ⟨fun a' => (Nat.dvd_add_right a').mp h, fun t => (Nat.dvd_add_left t).mp h⟩

abbrev Ticket := List Nat
def separate (i j : Ticket) : Prop := ∀ v ∈ i, v ∉ j

-- A label can occur many times in one ballot. A wrong ballot must
-- consume a changed label that no later ballot can use.
theorem damaged (ws : List Ticket) (bad : List Nat) (wrong : Ticket → Bool)
    (disjoint : ws.Pairwise separate)
    (witness : ∀ w' ∈ ws, wrong w' = true → ∃ j ∈ w', j ∈ bad) :
    ws.countP wrong ≤ bad.length := by
  induction ws generalizing bad with
  | nil => simp
  | cons t ts ih =>
    rw [List.pairwise_cons] at disjoint
    rw [List.countP_cons]
    by_cases err : wrong t = true
    · obtain ⟨v,mem,broken⟩ := witness t (by simp) err
      have rest : ∀ w' ∈ ts, wrong w' = true → ∃ j ∈ w', j ∈ bad.erase v := by
        intro w' hw h
        obtain ⟨j,hj,bj⟩ := witness w' (by simp [hw]) h
        have ne : j ≠ v := by
          intro e
          subst j
          exact disjoint.1 w' hw v mem hj
        exact ⟨j,hj,(List.mem_erase_of_ne ne).mpr bj⟩
      have bound := ih (bad.erase v) disjoint.2 rest
      rw [List.length_erase_of_mem broken] at bound
      have := List.length_pos_of_mem broken
      simp only [err, ite_true]
      omega
    simp only [err]
    exact ih bad disjoint.2 (fun u' hu => witness u' (by simp [hu]))

theorem quorum (ws : List Ticket) (bad : List Nat) (reply : Ticket → Bool)
    (truth guess : Bool) (disjoint : ws.Pairwise separate)
    (witness : ∀ w' ∈ ws, reply w' ≠ truth → ∃ j ∈ w', j ∈ bad)
    (budget : bad.length ≤ 2*s)
    (votes : 2*s+1 ≤ ws.countP (fun w' => decide (reply w' = guess))) :
    guess = truth := by
  apply Classical.byContradiction
  intro ne
  have h := damaged ws bad (fun w' => decide (reply w' = guess)) disjoint (by
    intro w' hw eq
    have same : reply w' = guess := of_decide_eq_true eq
    exact witness w' hw (same ▸ ne))
  omega

theorem enough (ws : List Ticket) (vote : Ticket → Bool) (count : ws.length = 4*s+1) :
    2*s+1 ≤ ws.countP vote ∨ 2*s+1 ≤ ws.countP (fun t => !(vote t)) := by
  have total : ∀ l : List Ticket, l.countP vote + l.countP (fun t => !(vote t)) = l.length := by
    intro l
    induction l with
    | nil => simp
    | cons t ts ih =>
      cases h : vote t <;> simp [h] <;> omega
  have := total ws
  omega

-- At a tie, if all hits must use damaged ballots, another miss which
-- also fails the alternate test would need a further damaged ballot.
theorem tieBreak (hits : List Ticket) (miss : Ticket) (bad : List Nat) (other : Prop)
    (tied : hits.length = bad.length)
    (disjoint : (miss :: hits).Pairwise separate)
    (conflict : other → ∀ t ∈ miss :: hits, ∃ j ∈ t, j ∈ bad) : ¬other := by
  intro h
  have bnd := damaged _ bad (fun _ => true) disjoint (fun t ht _ => conflict h t ht)
  have e : (miss :: hits).countP (fun _ => true) = (miss :: hits).length :=
    List.countP_eq_length.mpr (by simp)
  rw [e, List.length_cons] at bnd
  omega

theorem lastLevel (old : 64 ∣ b+z) (current : 64 ∣ b+x+q) (below : 32 ∣ x) :
    q % 64 = z % 64 ∨ q % 64 = (z+32) % 64 := by omega

-- Odd single-label ballots hit either target only at the corresponding
-- label or its partner. The inverse of the repetition count is j.
theorem decodeOdd (j : Nat) (unit : (k*j) % 64 = 1)
    (root : (k*x) % 64 = z % 64) (parity : k % 2 = 1)
    (target : (k*y) % 64 = z % 64 ∨ (k*y) % 64 = (z+32) % 64) :
    y % 64 = x % 64 ∨ y % 64 = (x+32) % 64 := by
  have cancel (t : Nat) (h : (k*y) % 64 = (k*t) % 64) : y % 64 = t % 64 := by
    have invert (a' : Nat) : (k*a' % 64)*j % 64 = a' % 64 := by
      rw [Nat.mod_mul_mod, Nat.mul_right_comm, ← Nat.mod_mul_mod, unit, Nat.one_mul]
    simpa only [invert] using congrArg (fun v => v*j % 64) h
  rcases target with h | h
  · exact Or.inl (cancel x (h.trans root.symm))
  right
  apply cancel
  rw [Nat.mul_add]
  omega

theorem complementary (t : Nat) :
    (33*t) % 64 = (if t % 2 = 1 then (t+32) % 64 else t % 64) ∧
    (33*(33*t)) % 64 = t % 64 := by
  split <;> omega

-- A hit purchased on r, then reused without modification on r+d.
theorem sumProbe (co : m.Coprime a) (hit : m ∣ b+(r+x)*a) :
    m ∣ b+(r+d+x)*a ↔ m ∣ d := by
  rw [Nat.add_right_comm r d x, Nat.add_mul, ← Nat.add_assoc, Nat.dvd_add_right hit]
  exact ⟨co.dvd_of_dvd_mul_right, fun t => Nat.dvd_mul_right_of_dvd t a⟩

theorem offsetControl (co : Nat.Coprime 64 a) (hit : 64 ∣ b+(r+x)*a)
    (below : 32 ∣ d) :
    64 ∣ b+(r+(d+32)+x)*a ↔ ¬ (64 ∣ b+(r+d+x)*a) := by
  rw [sumProbe co hit, sumProbe co hit]
  omega

#print axioms cancelMod
#print axioms additive
#print axioms generator
#print axioms unitScale
#print axioms scaleWords
#print axioms allWords
#print axioms separation
#print axioms collision
#print axioms level
#print axioms damaged
#print axioms quorum
#print axioms enough
#print axioms tieBreak
#print axioms lastLevel
#print axioms decodeOdd
#print axioms complementary
#print axioms sumProbe
#print axioms offsetControl

end Reference
