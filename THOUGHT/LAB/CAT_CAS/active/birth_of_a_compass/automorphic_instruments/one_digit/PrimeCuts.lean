/- Ordered information before a single observation.
FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh order212.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
LEAN_OVERRIDE: user_requested
-/
import Std
set_option autoImplicit false
namespace PrimeCuts
variable {I J : Type}

-- Levels are indexed from 0 through n. The cut c asks whether k > c.
def Same (cs : List Nat) (k x : Nat) : Prop :=
  ∀ c ∈ cs, k ≤ c ↔ x ≤ c

def Works (e : I → J → Nat → Prop) (n : Nat) (cs : List Nat) : Prop :=
  ∀ i k, k ≤ n → ∃ j, ∀ x, x ≤ n → Same cs k x → e i j x

def Bad (e : I → J → Nat → Prop) (n a b : Nat) : Prop :=
  a ≤ b ∧ b ≤ n ∧ ∃ i, ¬ ∃ j, ∀ k, a ≤ k → k ≤ b → e i j k

def Hits (F : Nat → Nat → Prop) (l : Nat) (cs : List Nat) : Prop :=
  ∀ a b, l ≤ a → F a b → ∃ c ∈ cs, a ≤ c ∧ c < b

-- Consecutive witnesses may share a level but cannot share a gap.
inductive Pack (F : Nat → Nat → Prop) : Nat → Nat → Prop where
  | empty (l) : Pack F l 0
  | more {l a b q} : l ≤ a → F a b → Pack F b q → Pack F l (q+1)

theorem bounds (P : Nat → Prop) (n : Nat) (ex : ∃ x, x ≤ n ∧ P x) :
    ∃ a b, P a ∧ P b ∧ b ≤ n ∧ ∀ x, x ≤ n → P x → a ≤ x ∧ x ≤ b := by
-- BEGIN_PROOF:bounds
  induction n with
  | zero =>
    obtain ⟨x,hx,px⟩ := ex
    exact ⟨x,x,px,px,hx,fun y hy _ => by omega⟩
  | succ n ih =>
    by_cases old : ∃ x, x ≤ n ∧ P x
    · obtain ⟨a,b,pa,pb,hb,h⟩ := ih old
      by_cases top : P (n+1)
      · have ab := h b hb pb
        refine ⟨a,n+1,pa,top,Nat.le_refl _,?_⟩
        intro x hx px
        by_cases low : x ≤ n
        · exact ⟨(h x low px).1,hx⟩
        · omega
      · refine ⟨a,b,pa,pb,by omega,?_⟩
        intro x hx px
        have ne : x ≠ n+1 := fun eq => top (eq ▸ px)
        exact h x (by omega) px
    · obtain ⟨x,hx,px⟩ := ex
      have high : ¬ x ≤ n := fun h => old ⟨x,h,px⟩
      refine ⟨x,x,px,px,hx,?_⟩
      intro y hy py
      have high' : ¬ y ≤ n := fun h => old ⟨y,h,py⟩
      omega
-- END_PROOF:bounds

theorem coverage (e : I → J → Nat → Prop) (n : Nat) (cs : List Nat) :
    Works e n cs ↔ Hits (Bad e n) 0 cs := by
-- BEGIN_PROOF:coverage
  constructor
  · rintro ok a b _ ⟨ab,bn,i,bad⟩
    apply Classical.byContradiction
    intro miss
    obtain ⟨j,win⟩ := ok i a (by omega)
    apply bad
    refine ⟨j,?_⟩
    intro k ak kb
    apply win k (by omega)
    intro c hc
    constructor
    · intro ac
      exact Nat.le_of_not_lt fun ck => miss ⟨c,hc,ac,by omega⟩
    · exact Nat.le_trans ak
  · intro hits i k kn
    obtain ⟨a,b,sa,sb,bn,h⟩ := bounds (Same cs k) n ⟨k,kn,fun _ _ => Iff.rfl⟩
    have ab := (h b bn sb).1
    have ok : ∃ j, ∀ x, a ≤ x → x ≤ b → e i j x := by
      apply Classical.byContradiction
      intro bad
      obtain ⟨c,hc,ac,cb⟩ := hits a b (Nat.zero_le _) ⟨ab,bn,i,bad⟩
      exact (Nat.not_le_of_gt cb) ((sb c hc).mp ((sa c hc).mpr ac))
    obtain ⟨j,win⟩ := ok
    exact ⟨j, fun x xn sx => win x (h x xn sx).1 (h x xn sx).2⟩
-- END_PROOF:coverage

theorem packing_bound {F : Nat → Nat → Prop} {l q : Nat} (pack : Pack F l q)
    (cs : List Nat) (hits : Hits F l cs) : q ≤ cs.length := by
-- BEGIN_PROOF:packing_bound
  induction pack generalizing cs with
  | empty => exact Nat.zero_le _
  | @more l a b q la f _ ih =>
    obtain ⟨c,hc,ac,cb⟩ := hits a b la f
    have rest : Hits F b (cs.erase c) := by
      intro x y bx xy
      obtain ⟨d,hd,xd,dy⟩ := hits x y (by omega) xy
      exact ⟨d,(List.mem_erase_of_ne (by omega : d ≠ c)).mpr hd,xd,dy⟩
    have small := ih _ rest
    rw [List.length_erase_of_mem hc] at small
    have pos := List.length_pos_of_mem hc
    omega
-- END_PROOF:packing_bound

theorem construct (F : Nat → Nat → Prop) (n : Nat)
    (proper : ∀ a b, F a b → a < b ∧ b ≤ n)
    (fuel l : Nat) (enough : n ≤ l+fuel) :
    ∃ cs, Hits F l cs ∧ Pack F l cs.length ∧ ∀ c ∈ cs, l ≤ c ∧ c < n := by
-- BEGIN_PROOF:construct
  induction fuel generalizing l with
  | zero =>
    refine ⟨[],?_,Pack.empty l,by simp⟩
    intro a b la f
    have h := proper a b f
    omega
  | succ fuel ih =>
    by_cases someBad : ∃ b, b ≤ n ∧ ∃ a, l ≤ a ∧ F a b
    · obtain ⟨b,_,⟨a,la,f⟩,_,_,first⟩ := bounds (fun y => ∃ x, l ≤ x ∧ F x y) n someBad
      have h := proper a b f
      obtain ⟨cs,hits,pack,range⟩ := ih b (by omega)
      refine ⟨(b-1)::cs,?_,Pack.more la f pack,?_⟩
      · intro x y lx xy
        have hy := proper x y xy
        have byy := (first y hy.2 ⟨x,lx,xy⟩).1
        by_cases bx : b ≤ x
        · obtain ⟨d,hd,r⟩ := hits x y bx xy
          exact ⟨d,List.mem_cons_of_mem _ hd,r⟩
        · exact ⟨b-1,List.mem_cons_self,by omega,by omega⟩
      · intro c hc
        rcases List.mem_cons.mp hc with eq | tail
        · omega
        · have x := range c tail
          omega
    · refine ⟨[],?_,Pack.empty l,by simp⟩
      intro a b la f
      exact False.elim (someBad ⟨b,(proper a b f).2,a,la,f⟩)
-- END_PROOF:construct

theorem minimum (e : I → J → Nat → Prop) (n : Nat)
    (possible : ∀ i k, k ≤ n → ∃ j, e i j k) :
    ∃ cs, Works e n cs ∧ Pack (Bad e n) 0 cs.length ∧
      (∀ c ∈ cs, c < n) ∧ ∀ qs, Works e n qs → cs.length ≤ qs.length := by
-- BEGIN_PROOF:minimum
  have proper : ∀ a b, Bad e n a b → a < b ∧ b ≤ n := by
    rintro a b ⟨ab,bn,i,bad⟩
    refine ⟨?_,bn⟩
    by_cases eq : a = b
    · obtain ⟨j,win⟩ := possible i b bn
      exact False.elim (bad ⟨j,fun x ax xb => by rwa [show x = b by omega]⟩)
    · omega
  obtain ⟨cs,h,p,r⟩ := construct _ n proper n 0 (by omega)
  exact ⟨cs,(coverage e n cs).mpr h,p,fun c hc => (r c hc).2,
    fun qs ok => packing_bound p qs ((coverage e n qs).mp ok)⟩
-- END_PROOF:minimum

theorem singleton (e : I → J → Nat → Prop) (n : Nat) (i : I) (k : Nat)
    (kn : k ≤ n) (bad : ∀ j, ¬ e i j k) (cs : List Nat) : ¬ Works e n cs := by
-- BEGIN_PROOF:singleton
  intro h
  obtain ⟨j,win⟩ := h i k kn
  exact bad j (win k kn (fun _ _ => Iff.rfl))
-- END_PROOF:singleton

end PrimeCuts
#print axioms PrimeCuts.bounds
#print axioms PrimeCuts.coverage
#print axioms PrimeCuts.packing_bound
#print axioms PrimeCuts.construct
#print axioms PrimeCuts.minimum
#print axioms PrimeCuts.singleton
