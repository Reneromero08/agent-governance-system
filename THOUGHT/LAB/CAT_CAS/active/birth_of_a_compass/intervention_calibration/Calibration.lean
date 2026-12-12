/-
Calibrating commands on copies of a hidden primitive sum.
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B verify.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 calibrate interventions on hidden primitive sums
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact synthetic measurements on primitive sums
-/
import Std
set_option autoImplicit false
set_option maxHeartbeats 1500000

namespace Calibration

-- The second term after a net coefficient n is b + n*a.
def Hit (p a b n : Nat) : Prop := p ∣ b + n*a

variable {p a b x y z u v w h j g d t q : Nat}

theorem subDvd {m n : Nat} (le : n ≤ m) (dv : p ∣ m - n) :
    m % p = n % p := by
  calc m % p = (m - n + n) % p := by rw [Nat.sub_add_cancel le]
       _ = n % p := by rw [Nat.add_mod, Nat.mod_eq_zero_of_dvd dv, Nat.zero_add, Nat.mod_mod]

theorem cancel (e : (z + x) % p = (z + y) % p) : x % p = y % p := by
  rcases Nat.le_total y x with l | l
  · apply subDvd l
    have d := Nat.dvd_of_mod_eq_zero (Nat.sub_mod_eq_zero_of_mod_eq e)
    rwa [Nat.add_sub_add_left] at d
  · symm
    apply subDvd l
    have d := Nat.dvd_of_mod_eq_zero (Nat.sub_mod_eq_zero_of_mod_eq e.symm)
    rwa [Nat.add_sub_add_left] at d

theorem sameRoot (co : p.Coprime a) (hx : Hit p a b x) (hy : Hit p a b y) :
    x % p = y % p := by
  have e : (x*a) % p = (y*a) % p := cancel
    ((Nat.mod_eq_zero_of_dvd hx).trans (Nat.mod_eq_zero_of_dvd hy).symm)
  rcases Nat.le_total y x with l | l
  · apply subDvd l
    apply co.dvd_of_dvd_mul_right
    rw [Nat.mul_sub_right_distrib]
    exact Nat.dvd_of_mod_eq_zero (Nat.sub_mod_eq_zero_of_mod_eq e)
  · symm
    apply subDvd l
    apply co.dvd_of_dvd_mul_right
    rw [Nat.mul_sub_right_distrib]
    exact Nat.dvd_of_mod_eq_zero (Nat.sub_mod_eq_zero_of_mod_eq e.symm)

theorem totalHit (e : Hit p a (a+b) x) : Hit p a b (x+1) := by
  unfold Hit at *
  rw [Nat.add_mul, Nat.one_mul]
  rw [show b + (x*a+a) = a+b+x*a by omega]
  exact e

theorem shift {r s : Nat} (e : x % p = y % p) (f : r % p = s % p) :
    (x+r) % p = (y+s) % p := by
  rw [Nat.add_mod, Nat.add_mod y, e, f]

theorem scale (k : Nat) (e : x % p = y % p) : k*x % p = k*y % p := by
  rw [← Nat.mul_mod_mod, ← Nat.mul_mod_mod k y, e]

-- The public supports of the two separate references are sufficient.
theorem referenceRoots {a' b' : Nat} (ca : p.Coprime a) (ca' : p.Coprime a')
    (zb : p ∣ b) (oc : p ∣ a'+b')
    (zero : Hit p a b (g*u+d)) (one : Hit p a' b' (g*v+d)) :
    (g*u+d) % p = 0 % p ∧ (g*v+d) % p = 1 % p := by
  exact ⟨sameRoot ca zero (by simpa [Hit] using zb),
         sameRoot ca' one (by simpa [Hit, Nat.add_comm] using oc)⟩

-- If two commands are separated by h, their images are separated by g*h.
theorem spacing {k : Nat} (sep : (v+h) % p = u % p)
    (gap : (g*u+d) % p = (g*v+d+k) % p) : g*h % p = k % p := by
  apply cancel (z := g*v+d)
  calc
    _ = (g*(v+h)+d) % p := by rw [Nat.mul_add, Nat.add_right_comm]
    _ = (g*u+d) % p := shift (scale g sep) rfl
    _ = _ := gap

-- u and v are preimages of 0 and 1, h = v-u, q = u+h*t mod p.
theorem referenceCorrection (zero : (g*u+d) % p = 0 % p) (one : (g*v+d) % p = 1 % p)
    (sep : (u+h) % p = v % p) (cmd : q % p = (u+h*t) % p) :
    (g*q+d) % p = t % p := by
  have gh : g*h % p = 1 % p := spacing sep (d := d) (by
    calc
      _ = 1 % p := one
      _ = (0+1) % p := rfl
      _ = _ := shift zero.symm rfl)
  calc
    _ = (g*(u+h*t)+d) % p := shift (scale g cmd) rfl
    _ = (g*u+d+t*(g*h)) % p := by rw [Nat.mul_add, ← Nat.mul_assoc, Nat.mul_comm (g*h),
                                           Nat.add_right_comm]
    _ = (0+t*1) % p := shift zero (scale t gh)
    _ = _ := by simp

-- Three actual hits on one preparation. h = u-v and j = u-w.
theorem localRoots (co : p.Coprime a) (first : Hit p a b (g*u+d))
    (total : Hit p a (a+b) (g*v+d)) (paired : Hit p a b (g*w+d+d))
    (sep : (v+h) % p = u % p) (off : (w+j) % p = u % p) :
    g*h % p = 1 % p ∧ g*j % p = d % p :=
  ⟨spacing sep (sameRoot co first (totalHit total)),
   spacing off (sameRoot co first paired)⟩

-- An inferred identity is valid precisely when the physical map is identity.
theorem localTrust (gh : g*h % p = 1 % p) (gj : g*j % p = d % p) :
    (h % p = 1 % p ∧ j % p = 0 % p) ↔ (g % p = 1 % p ∧ d % p = 0 % p) := by
  constructor
  · rintro ⟨h1,j0⟩
    exact ⟨by simpa using (scale g h1).symm.trans gh,
           by simpa using gj.symm.trans (scale g j0)⟩
  · rintro ⟨g1,d0⟩
    have eh := scale h g1
    have ej := scale j g1
    rw [Nat.mul_comm h g, Nat.mul_one] at eh
    rw [Nat.mul_comm j g, Nat.mul_one] at ej
    exact ⟨eh.symm.trans gh, ej.symm.trans (gj.trans d0)⟩

theorem localCorrection (gh : g*h % p = 1 % p) (gj : g*j % p = d % p)
    (cmd : (q+j) % p = (h*t) % p) : (g*q+d) % p = t % p := by
  calc
    _ = (g*q+g*j) % p := shift rfl gj.symm
    _ = (g*(q+j)) % p := by rw [Nat.mul_add]
    _ = (g*(h*t)) % p := scale g cmd
    _ = (t*(g*h)) % p := by rw [← Nat.mul_assoc, Nat.mul_comm]
    _ = (t*1) % p := scale t gh
    _ = _ := by simp

-- Two actual paired hits implement one step without any affine assumption.
theorem origin (co : p.Coprime a) (first : Hit p a b x) (pair : Hit p a b (x+z)) :
    z % p = 0 % p := by
  apply cancel (z := x)
  rw [Nat.add_zero]
  exact sameRoot co pair first

theorem successor (co : p.Coprime a) (total : Hit p a (a+b) (x+y))
    (second : Hit p a b (y+z)) : z % p = (x+1) % p := by
  apply cancel (z := y)
  rw [show y + (x+1) = x+y+1 by omega]
  exact sameRoot co second (totalHit total)

-- X holds labels in the recovered order. Y holds intermediate labels.
theorem walkInverse (F X Y : Nat → Nat) (co : p.Coprime a)
    (first : Hit p a b (F u)) (pair : Hit p a b (F u + F (X 0)))
    (total : ∀ i, i+1 < p → Hit p a (a+b) (F (X i)+F (Y i)))
    (second : ∀ i, i+1 < p → Hit p a b (F (Y i)+F (X (i+1)))) :
    ∀ i, i < p → F (X i) % p = i := by
  intro i hi
  induction i with
  | zero => exact (origin co first pair).trans (Nat.mod_eq_of_lt hi)
  | succ i ih =>
    have prev := ih (by omega)
    calc
      _ = (F (X i)+1) % p := successor co (total i hi) (second i hi)
      _ = (i+1) % p := by rw [← Nat.mod_add_mod, prev]
      _ = _ := Nat.mod_eq_of_lt hi

-- A witness for the full walk must use only legal command labels.
def Trace (p a b : Nat) (F : Nat → Nat) : Prop :=
  ∃ (u : Nat) (X Y : Nat → Nat), u < p ∧
    (∀ i, i < p → X i < p) ∧ (∀ i, i+1 < p → Y i < p) ∧
    Hit p a b (F u) ∧ Hit p a b (F u + F (X 0)) ∧
    (∀ i, i+1 < p → Hit p a (a+b) (F (X i)+F (Y i))) ∧
    (∀ i, i+1 < p → Hit p a b (F (Y i)+F (X (i+1))))

def Covers (p : Nat) (F : Nat → Nat) : Prop :=
  ∀ i, i < p → ∃ m, m < p ∧ F m % p = i

theorem hitMod (hx : Hit p a b x) (e : y % p = x % p) : Hit p a b y := by
  apply Nat.dvd_of_mod_eq_zero
  have h : y*a % p = x*a % p := by
    rw [Nat.mul_comm y, Nat.mul_comm x]
    exact scale a e
  exact (shift (rfl : b % p = b % p) h).trans (Nat.mod_eq_zero_of_dvd hx)

-- Existence of a root r is independent of the actuator. For a prime it
-- follows from invertibility of a (see Resolution.targetExists).
theorem traceIffCovers (F : Nat → Nat) (hp : 0 < p) (co : p.Coprime a)
    {r : Nat} (root : Hit p a b r) : Trace p a b F ↔ Covers p F := by
  constructor
  · rintro ⟨u,X,Y,_,bound,_,first,pair,total,second⟩ i hi
    exact ⟨X i, bound i hi, walkInverse F X Y co first pair total second i hi⟩
  intro onto
  let X := fun i => Classical.choose (onto (i%p) (Nat.mod_lt i hp))
  have spec (i : Nat) : X i < p ∧ F (X i) % p = i % p :=
    Classical.choose_spec (onto (i%p) (Nat.mod_lt i hp))
  let Y := fun i => X (r+(p-1)*(i+1))
  have together (i : Nat) : Hit p a b (F (Y i)+F (X (i+1))) := by
    apply hitMod root
    calc
      _ = (r+(p-1)*(i+1)+(i+1)) % p := shift (spec _).2 (spec _).2
      _ = (r+p*(i+1)) % p := by
        rw [Nat.add_assoc, ← Nat.succ_mul, Nat.succ_eq_add_one, Nat.sub_add_cancel hp]
      _ = r % p := Nat.add_mul_mod_self_left _ _ _
  refine ⟨X r, X, Y, (spec r).1, fun i _ => (spec i).1, fun i _ => (spec _).1,
          hitMod root (spec r).2, hitMod root ?_, ?_, fun i _ => together i⟩
  · exact shift (spec r).2 (spec 0).2
  intro i _
  have hx : Hit p a b (F (X i)+F (Y i)+1) := by
    apply hitMod (together i)
    rw [show F (X i)+F (Y i)+1 = F (Y i)+(F (X i)+1) by omega]
    apply shift rfl
    exact (shift (spec i).2 (rfl : 1%p = 1%p)).trans (spec (i+1)).2.symm
  unfold Hit at *
  rw [Nat.add_mul, Nat.one_mul] at hx
  rw [show a+b+(F (X i)+F (Y i))*a = b+((F (X i)+F (Y i))*a+a) by omega]
  exact hx

-- Equal public support at cap two is checked independently in the test.
-- With only second-term reads even arbitrary pulse sums s can alias.
theorem scaleAlias (s : Nat) :
    (Hit 11 17 63 (3*s) ↔ Hit 11 17 5103 s) ∧
    ¬ Hit 11 17 80 3 ∧ Hit 11 17 5120 1 := by
  unfold Hit
  omega

-- With both bits but no composition an offset can hide the substitution.
theorem offsetAlias (m : Nat) :
    (Hit 11 17 63 (m+4) ↔ Hit 11 17 5103 m) ∧
    (Hit 11 17 80 (m+4) ↔ Hit 11 17 5120 m) ∧
    ¬ Hit 11 17 63 ((2+4)+(0+4)) ∧ Hit 11 17 5103 (2+0) := by
  unfold Hit
  omega

-- A permutation fixing zero can fool even the paired-zero interface.
def twist (m : Nat) : Nat := if m = 0 then 0 else if m = 7 then 4 else (m+4) % 11

theorem twistPermutation : ∀ i j : Fin 11,
    twist i.val < 11 ∧ (twist i.val = twist j.val → i = j) := by
  decide

theorem twistAlias (m : Nat) :
    (Hit 11 17 63 (twist m) ↔ Hit 11 17 5103 m) ∧
    (Hit 11 17 80 (twist m) ↔ Hit 11 17 5120 m) ∧
    (Hit 11 17 63 (twist m+twist 0) ↔ Hit 11 17 5103 (m+0)) ∧
    ¬ Hit 11 17 63 (twist 1+twist 1) ∧ Hit 11 17 5103 (1+1) := by
  have a : twist 0 = 0 := rfl
  have b : twist 1 = 5 := rfl
  rw [a,b]
  unfold Hit twist
  split
  · omega
  split <;> omega

#print axioms sameRoot
#print axioms referenceRoots
#print axioms referenceCorrection
#print axioms localRoots
#print axioms localTrust
#print axioms localCorrection
#print axioms origin
#print axioms successor
#print axioms walkInverse
#print axioms traceIffCovers
#print axioms scaleAlias
#print axioms offsetAlias
#print axioms twistPermutation
#print axioms twistAlias

end Calibration
