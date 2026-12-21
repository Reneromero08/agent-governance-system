/-
FRAME: readout
OFF-FRAME: recovering anonymous station memberships from source contacts
CARRIER: catalytic_tape
REPRO: python3 -B atoll_proof.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, synthesizing rules that challenge local explanations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact finite path banks, no hardware claim
-/
import Std
set_option autoImplicit false
namespace Atoll

-- Remove a reserved slot by moving the last slot into its place.
def skip (a d x : Nat) := if x = d then a else x

theorem smaller (a d x : Nat) (ha : a ≤ d) (hx : x ≤ d) (ne : x ≠ a) :
    skip a d x < d := by
-- BEGIN_PROOF:smaller
  unfold skip
  split <;> omega
-- END_PROOF:smaller

theorem unique (a d x y : Nat) (hx : x ≠ a) (hy : y ≠ a)
    (eq : skip a d x = skip a d y) : x = y := by
-- BEGIN_PROOF:unique
  unfold skip at eq
  split at eq <;> split at eq <;> omega
-- END_PROOF:unique

theorem count (m n : Nat) (f : Nat → Nat)
    (bound : ∀ i, i < m → f i < n)
    (inj : ∀ i j, i < m → j < m → f i = f j → i = j) : m ≤ n := by
-- BEGIN_PROOF:count
  induction m generalizing n f with
  | zero => omega
  | succ m ih =>
    have a := bound m (by omega)
    cases n with
    | zero => omega
    | succ n =>
      suffices m ≤ n by omega
      have diff : ∀ i, i < m → f i ≠ f m := by
        intro i hi eq
        have := inj i m (by omega) (by omega) eq
        omega
      apply ih n (fun i => skip (f m) n (f i))
      · intro i hi
        exact smaller _ _ _ (by omega) (Nat.le_of_lt_succ (bound i (by omega))) (diff i hi)
      · intro i j hi hj eq
        exact inj i j (by omega) (by omega) (unique _ n _ _ (diff i hi) (diff j hj) eq)
-- END_PROOF:count

theorem pairBound (m d : Nat) (a b : Nat → Nat)
    (ha : ∀ i, i < m → a i < d+1)
    (hb : ∀ i, i < m → b i < d)
    (inj : ∀ i j, i < m → j < m → a i = a j → b i = b j → i = j) :
    m ≤ (d+1)*d := by
-- BEGIN_PROOF:pairBound
  have step : ∀ i j, i < m → a i < a j → a i*d+b i < a j*d+b j := by
    intro i j hi lt
    have r := Nat.mul_le_mul_right d (show a i + 1 ≤ a j from lt)
    rw [Nat.succ_mul] at r
    have := hb i hi
    omega
  apply count m _ (fun i => a i*d+b i)
  · intro i hi
    have r := Nat.mul_le_mul_right d (ha i hi)
    change (a i+1)*d ≤ (d+1)*d at r
    rw [Nat.succ_mul (a i)] at r
    have := hb i hi
    omega
  · intro i j hi hj eq
    have l := step i j hi
    have r := step j i hj
    have e : a i = a j := by omega
    apply inj i j hi hj e
    rw [e] at eq
    omega
-- END_PROOF:pairBound

-- m+1 sources, each having d+1 slots indexed by 0 through d.
-- meet i j names the station shared by distinct sources i and j.
-- slot i x is an injective index among stations of source i.
theorem nonstar {V : Type} (m d : Nat) (has : Nat → V → Prop)
    (slot : Nat → V → Nat) (meet : Nat → Nat → V)
    (small : ∀ i x, i ≤ m → has i x → slot i x ≤ d)
    (faithful : ∀ i x y, i ≤ m → has i x → has i y → slot i x = slot i y → x = y)
    (hits : ∀ i j, i ≤ m → j ≤ m → i ≠ j → has i (meet i j) ∧ has j (meet i j))
    (only : ∀ i j x y, i ≤ m → j ≤ m → i ≠ j →
      has i x → has j x → has i y → has j y → x = y)
    (missing : ∀ x, ∃ j, j ≤ m ∧ ¬has j x) : m+1 ≤ (d+1)*d+1 := by
-- BEGIN_PROOF:nonstar
  classical
  let p := fun i => meet 0 (i+1)
  let avoid := fun x => Classical.choose (missing x)
  let j := fun i => avoid (p i)
  let x := fun i => meet (j i) (i+1)
  let y := fun i => meet (j i) 0
  have info : ∀ i, i < m → has 0 (p i) ∧ has (i+1) (p i) ∧
      j i ≤ m ∧ ¬has (j i) (p i) ∧ has (j i) (x i) ∧ has (i+1) (x i) ∧
      has (j i) (y i) ∧ has 0 (y i) ∧ slot (j i) (x i) ≠ slot (j i) (y i) := by
    intro i hi
    obtain ⟨a,b⟩ := hits 0 (i+1) (by omega) hi (by omega)
    change has 0 (p i) at a
    change has (i+1) (p i) at b
    have h : j i ≤ m ∧ ¬has (j i) (p i) := Classical.choose_spec (missing (p i))
    have l : j i ≠ i+1 := fun e => h.2 (e.symm ▸ b)
    have r : j i ≠ 0 := fun e => h.2 (e.symm ▸ a)
    have u : has (j i) (x i) ∧ has (i+1) (x i) := hits (j i) (i+1) h.1 hi l
    have v : has (j i) (y i) ∧ has 0 (y i) := hits (j i) 0 h.1 (by omega) r
    refine ⟨a,b,h.1,h.2,u.1,u.2,v.1,v.2,?_⟩
    intro eq
    have ex := faithful _ _ _ h.1 u.1 v.1 eq
    have ey := only 0 (i+1) (x i) (p i) (by omega) hi (by omega) (ex.symm ▸ v.2) u.2 a b
    exact h.2 (ey ▸ u.1)
  apply Nat.succ_le_succ
  apply pairBound m d (fun i => slot 0 (p i))
    (fun i => skip (slot (j i) (y i)) d (slot (j i) (x i)))
  · intro i hi
    exact Nat.lt_succ_of_le (small _ _ (by omega) (info i hi).1)
  · intro i hi
    obtain ⟨_,_,a,_,b,_,c,_,e⟩ := info i hi
    exact smaller _ _ _ (small _ _ a c) (small _ _ a b) e
  · intro i k hi hk e f
    obtain ⟨a,b,c,h,u,v,_,_,z⟩ := info i hi
    obtain ⟨a',b',_,_,u',v',_,_,z'⟩ := info k hk
    have ep : p i = p k := faithful _ _ _ (by omega) a a' e
    have ej : j i = j k := congrArg avoid ep
    have ey : y i = y k := congrArg (fun q => meet q 0) ej
    rw [← ej,← ey] at f z'
    rw [← ej] at u'
    have ex : x i = x k := faithful _ _ _ c u u' (unique _ d _ _ z z' f)
    by_cases eq : i=k
    · exact eq
    have w := only (i+1) (k+1) (x i) (p i) hi hk (by omega) v (ex.symm ▸ v') b (ep.symm ▸ b')
    exact False.elim (h (w ▸ u))
-- END_PROOF:nonstar

end Atoll
#print axioms Atoll.smaller
#print axioms Atoll.unique
#print axioms Atoll.count
#print axioms Atoll.pairBound
#print axioms Atoll.nonstar
