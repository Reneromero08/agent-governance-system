/-
FRAME: bridge
CONSTRUCTION INPUTS: anonymous composition games, prior weight images, available probes and paid signs
VERIFICATION INPUTS: independent networks, complete tiny games, held out schedules, cold checks and ablations
CARRIER: catalytic_tape
REPRO: python -B run61.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, discover a search program for superposed causes and their consequences
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite sign actions, sparse programs, single reference calibration and signed clocks
-/
import Std
set_option autoImplicit false
namespace Inverse61

-- Bound to the three truth tables in the decoded program by formal61.py.
def undo (p q : Bool) : Bool := p != q
def mix (p q : Bool) : Bool := p != q
def admissible (p q : Bool) : Bool := !p || q

variable {A I J : Type}

def add (x y : I → Bool) : I → Bool := fun i => mix (x i) (y i)
def effect (m : A → I → Bool) : List A → I → Bool
  | [] => fun _ => false
  | a :: tail => add (effect m tail) (m a)

theorem cancel (x y : I → Bool) : add (add x y) y = x := by
-- BEGIN_PROOF:cancel
  funext i
  simp only [add, mix]
  cases x i <;> cases y i <;> decide
-- END_PROOF:cancel

theorem swap (x y z : I → Bool) : add (add x y) z = add (add x z) y := by
-- BEGIN_PROOF:swap
  funext i
  simp only [add, mix]
  cases x i <;> cases y i <;> cases z i <;> decide
-- END_PROOF:swap

-- Some generator in every witness must touch a demanded bit. Moving
-- that generator to the front preserves every other output as well.
theorem peel (m : A → I → Bool) (xs : List A) (i : I)
    (hit : effect m xs i = true) :
    ∃ a rest, m a i = true ∧ rest.length + 1 = xs.length ∧
      ∀ (K : Type) (f : A → K → Bool), effect f xs = add (effect f rest) (f a) := by
-- BEGIN_PROOF:peel
  induction xs with
  | nil => simp [effect] at hit
  | cons a tail ih =>
    cases h : m a i with
    | true => exact ⟨a,tail,h,rfl,fun _ _ => rfl⟩
    | false =>
      have yes : effect m tail i = true := by
        simp [effect, add, mix, h] at hit
        exact hit
      obtain ⟨b,ys,hb,len,all⟩ := ih yes
      refine ⟨b,a::ys,hb,by simp [len],?_⟩
      intro K f
      rw [effect,effect,all K f,swap]
-- END_PROOF:peel

-- A pivot can be any discrepant observation, including the one with
-- fewest possible causes. The empty residual needs no extra changes.
def step (m : A → I → Bool) (t : A → J → Bool) (pick : (I → Bool) → I) :
    Nat → (I → Bool) → (J → Bool) → Prop
  | 0, y, z => y = (fun _ => false) ∧ z = (fun _ => false)
  | n+1, y, z => y (pick y) = true ∧ ∃ a, admissible (y (pick y)) (m a (pick y)) = true ∧
      ∃ prev, step m t pick n (fun i => undo (y i) (m a i)) prev ∧ z = add prev (t a)

theorem sound (m : A → I → Bool) (t : A → J → Bool) (pick : (I → Bool) → I)
    {n : Nat} {y : I → Bool} {z : J → Bool} (ok : step m t pick n y z) :
    ∃ xs, xs.length = n ∧ effect m xs = y ∧ effect t xs = z := by
-- BEGIN_PROOF:sound
  induction n generalizing y z with
  | zero =>
    obtain ⟨hy,hz⟩ := ok
    exact ⟨[],rfl,hy.symm,hz.symm⟩
  | succ n ih =>
    obtain ⟨_,a,_,prev,valid,rfl⟩ := ok
    obtain ⟨xs,len,hy,hz⟩ := ih valid
    change effect m xs = add y (m a) at hy
    exact ⟨a::xs,by simp [len],by rw [effect,hy,cancel],by rw [effect,hz]⟩
-- END_PROOF:sound

theorem complete (m : A → I → Bool) (t : A → J → Bool) (pick : (I → Bool) → I)
    (select : ∀ y, y ≠ (fun _ => false) → y (pick y) = true)
    (xs : List A) (minimal : ∀ ys, effect m ys = effect m xs → xs.length ≤ ys.length) :
    step m t pick xs.length (effect m xs) (effect t xs) := by
-- BEGIN_PROOF:complete
  suffices result : ∀ n : Nat, ∀ ws : List A, ws.length = n →
      (∀ ys, effect m ys = effect m ws → ws.length ≤ ys.length) →
      step m t pick n (effect m ws) (effect t ws) from result _ xs rfl minimal
  intro n
  induction n with
  | zero =>
    intro ws len _
    have eq := List.eq_nil_of_length_eq_zero len
    subst ws
    exact ⟨rfl,rfl⟩
  | succ n ih =>
    intro ws len best
    have nz : effect m ws ≠ (fun _ => false) := by
      intro h
      have bad := best [] h.symm
      rw [len] at bad
      simp at bad
    have h := select (effect m ws) nz
    obtain ⟨a,rs,ha,short,keep⟩ := peel m ws _ h
    have optimal : ∀ ys, effect m ys = effect m rs → rs.length ≤ ys.length := by
      intro ys agree
      have eq : effect m (a::ys) = effect m ws := by
        rw [effect,agree,keep I m]
      have le := best _ eq
      simp only [List.length_cons] at le
      omega
    refine ⟨h,a,by simp [admissible,h,ha],effect t rs,?_,keep J t⟩
    change step m t pick n (add (effect m ws) (m a)) _
    rw [keep I m,cancel]
    exact ih rs (by omega) optimal
-- END_PROOF:complete

theorem disjoint (m : A → I → Bool) (pivots : List I) (xs : List A)
    (unique : pivots.Nodup)
    (active : ∀ i ∈ pivots, effect m xs i = true)
    (apart : ∀ a i j, i ∈ pivots → j ∈ pivots → m a i = true → m a j = true → i = j) :
    pivots.length ≤ xs.length := by
-- BEGIN_PROOF:disjoint
  induction pivots generalizing xs with
  | nil => simp
  | cons i tail ih =>
    obtain ⟨a,rest,ha,short,keep⟩ := peel m xs i (active i (by simp))
    obtain ⟨fresh,nd⟩ := List.nodup_cons.mp unique
    have left : ∀ j ∈ tail, effect m rest j = true := by
      intro j mem
      have hj : m a j = false := by
        cases e : m a j with
        | false => rfl
        | true =>
          have eq := apart a i j (by simp) (by simp [mem]) ha e
          exact absurd (eq.symm ▸ mem) fresh
      have h := active j (by simp [mem])
      rw [keep I m] at h
      simpa [add,mix,hj] using h
    have le := ih rest nd left (fun b j k h g => apart b j k (by simp [h]) (by simp [g]))
    simp only [List.length_cons]
    omega
-- END_PROOF:disjoint

#print axioms cancel
#print axioms swap
#print axioms peel
#print axioms sound
#print axioms complete
#print axioms disjoint
end Inverse61
