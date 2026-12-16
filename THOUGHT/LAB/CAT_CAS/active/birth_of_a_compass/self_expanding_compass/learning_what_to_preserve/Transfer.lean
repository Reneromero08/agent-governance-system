/-
FRAME: bridge
CONSTRUCTION INPUTS: anonymous agreement grids, public row families, parent program, permitted repairs and sampled witness pairs
VERIFICATION INPUTS: sealed decisions, complete drifts, one substitution anywhere, rival policies and restoration
CARRIER: catalytic_tape
REPRO: python -B run73.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, can a reader learn which constraints to preserve during repair
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite cyclic instruments with an opaque calibration channel and a reversible neural register
-/
import Lines

namespace Transfer73
set_option autoImplicit false

theorem block (m k i : Nat) (hi : i < m) :
    (List.range (k*m+i+1)).countP (fun x => decide (m ∣ x)) =
    (List.range (k*m)).countP (fun x => decide (m ∣ x)) + 1 := by
-- BEGIN_PROOF:block
  induction i with
  | zero =>
    simp [List.range_succ,Nat.dvd_mul_left]
  | succ i ih =>
    have hn : ¬ m ∣ k*m+i.succ := by
      rw [Nat.dvd_iff_mod_eq_zero,Nat.mul_add_mod_of_lt hi]
      omega
    have prev := ih (by omega)
    rw [List.range_succ,List.countP_append]
    change (List.range (k*m+i+1)).countP _ + _ = _
    rw [prev]
    simp [hn]
-- END_PROOF:block

theorem multiples (m k : Nat) (hm : 0<m) :
    (List.range (k*m)).countP (fun x => decide (m ∣ x)) = k := by
-- BEGIN_PROOF:multiples
  induction k with
  | zero => simp
  | succ k ih =>
    have hb := block m k (m-1) (by omega)
    have he : k*m+(m-1)+1=k.succ*m := by rw [Nat.succ_mul]; omega
    rw [he,ih] at hb
    exact hb
-- END_PROOF:multiples

theorem kernel (q m x : Nat) (d : Int) (hq : 0<q)
    (hm : (Int.gcd d q)*m=q) :
    ((q:Int) ∣ d*x) ↔ m ∣ x := by
-- BEGIN_PROOF:kernel
  let h : Int := Int.gcd d q
  have eq : h*m=(q:Int) := by
    unfold h
    rw [← Int.natCast_mul,hm]
  have nz : h ≠ 0 := by
    intro hz
    rw [hz,Int.zero_mul] at eq
    omega
  constructor
  · rintro ⟨a,ha⟩
    obtain ⟨u,v,hb⟩ := Lines72.bezout d q
    change h = _ at hb
    apply Int.ofNat_dvd.mp
    apply Int.dvd_of_mul_dvd_mul_left nz
    exact ⟨a*u+v*x,by grind⟩
  · intro hx
    obtain ⟨b,hb⟩ := Int.ofNat_dvd.mpr hx
    obtain ⟨a,ha⟩ := Int.gcd_dvd_left d q
    change d=h*a at ha
    exact ⟨a*b,by grind⟩
-- END_PROOF:kernel

def agreements (q : Nat) (a b : Int) : Nat :=
  (List.range q).countP (fun (r : Nat) => decide ((a*r)%q=(b*r)%q))

theorem agreement_count (q : Nat) (a b : Int) (hq : 0<q) :
    agreements q a b = Int.gcd (a-b) q := by
-- BEGIN_PROOF:agreement_count
  obtain ⟨m,hm⟩ : Int.gcd (a-b) q ∣ q := by
    exact Int.ofNat_dvd.mp (Int.gcd_dvd_right (a-b) q)
  have hp : 0<m := by
    by_cases hz : m=0
    · rw [hz,Nat.mul_zero] at hm
      omega
    · omega
  unfold agreements
  calc
    _ = (List.range q).countP (fun r => decide (m ∣ r)) := by
      apply List.countP_congr
      intro r _
      simp only [decide_eq_true_eq,Int.emod_eq_emod_iff_emod_sub_eq_zero,
        ← Int.dvd_iff_emod_eq_zero,← Int.sub_mul]
      exact kernel q m r (a-b) hq hm.symm
    _ = _ := by
      have h := multiples m (Int.gcd (a-b) q) hp
      rw [← hm] at h
      exact h
-- END_PROOF:agreement_count

def separated {I : Type} (q : Nat) (g z : I → Int) : Prop :=
  ∀ i j, i ≠ j → ∀ r : Int, (z i+g i*r)%q ≠ (z j+g j*r)%q

-- The learner sees equality counts. The proof uses no factorization.
theorem transfer {I : Type} (q : Nat) (hq : 0<q)
    (g z : I → Int) (s : I → I)
    (inj : ∀ i j, i ≠ j → s i ≠ s j)
    (old : separated q g z)
    (matchCount : ∀ i j, agreements q (g i) (g j)=agreements q (g (s i)) (g (s j))) :
    separated q g (fun i => z (s i)) := by
-- BEGIN_PROOF:transfer
  intro i j h r equal
  have hc := matchCount i j
  rw [agreement_count q _ _ hq,agreement_count q _ _ hq] at hc
  have div := (Lines72.crossing q (g i) (g j) (z (s i)) (z (s j))).mp ⟨r,equal⟩
  rw [hc] at div
  obtain ⟨r',hr⟩ := (Lines72.crossing q (g (s i)) (g (s j)) (z (s i)) (z (s j))).mpr div
  exact old (s i) (s j) (inj i j h) r' hr
-- END_PROOF:transfer

#print axioms block
#print axioms multiples
#print axioms kernel
#print axioms agreement_count
#print axioms transfer
end Transfer73
