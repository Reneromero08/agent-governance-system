/-
Selective resolution for all normalized coprime sums.
FRAME: calibration
CARRIER: catalytic_tape
REPRO: lean Resolution.lean
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 characterize ambiguity and bound the exact channel count
BRANCH_STATUS: OPEN
OFF_MOONSHOT: no bound on reply length or search time
-/
import Std
set_option autoImplicit false
set_option maxHeartbeats 2500000

namespace Resolution

-- The only divisors of a prime are one and itself.
def Prime (p : Nat) : Prop := 1 < p ∧ ∀ d, d ∣ p → d = 1 ∨ d = p

theorem separate {p q : Nat} (hp : Prime p) (hq : Prime q) (ne : p ≠ q) :
    p.Coprime q := by
  rcases hp.2 _ (Nat.gcd_dvd_left p q) with h|h
  · exact h
  have d := Nat.gcd_dvd_right p q
  rw [h] at d
  exact False.elim ((hq.2 _ d).elim (by have := hp.1; omega) ne)

theorem repeated (m : Nat) (f : Nat → Nat) (h : ∀ i, f i < m) :
    ∃ i j, i < j ∧ f i = f j := by
  induction m generalizing f with
  | zero => have := h 0; omega
  | succ m ih =>
    by_cases top : ∃ i, f i = m
    · obtain ⟨i, hi⟩ := top
      by_cases again : ∃ j, i < j ∧ f j = m
      · obtain ⟨j, hj, eq⟩ := again
        exact ⟨i, j, hj, hi.trans eq.symm⟩
      obtain ⟨u,v,lt,eq⟩ := ih (fun t => f (i+1+t)) (by
        intro t
        have out : f (i+1+t) ≠ m := fun z => again ⟨_, by omega, z⟩
        have := h (i+1+t)
        omega)
      exact ⟨i+1+u, i+1+v, by omega, eq⟩
    · exact ih f (by
        intro i
        have ne : f i ≠ m := fun e => top ⟨i,e⟩
        have := h i
        omega)

-- A positive power returning to 1, via repeated residues and cancellation.
theorem period {x m : Nat} (hm : 1 < m) (co : m.Coprime x) :
    ∃ e : Nat, 0 < e ∧ (x^e) % m = 1 := by
  obtain ⟨i,j,lt,eq⟩ := repeated m (fun t => (x^t) % m) (fun _ => Nat.mod_lt _ (by omega))
  change x^i % m = x^j % m at eq
  have dvd := Nat.dvd_of_mod_eq_zero (Nat.sub_mod_eq_zero_of_mod_eq eq.symm)
  have step : x^j = x^i * x^(j-i) := by
    rw [← Nat.pow_add, Nat.add_sub_of_le (by omega : i ≤ j)]
  rw [step, ← Nat.mul_sub_one] at dvd
  have h := (co.pow_right i).dvd_of_dvd_mul_left dvd
  have z : 0 < x := by
    by_cases hx : 0 < x
    · exact hx
    have : x = 0 := by omega
    rw [this, Nat.coprime_zero_right] at co
    omega
  have hpos : 0 < x^(j-i) := Nat.pow_pos z
  refine ⟨j-i, by omega, ?_⟩
  obtain ⟨t,ht⟩ := h
  have e : x^(j-i) = m*t+1 := by omega
  rw [e,Nat.mul_add_mod, Nat.mod_eq_of_lt hm]

theorem scale {v : Nat} (hv : 1 < v) (x : Nat) (hx : 0 < x) :
    ∃ j : Nat, v^j ≤ x ∧ x < v^j * v := by
  induction x using Nat.strongRecOn with
  | ind x ih =>
    by_cases h : x < v
    · exact ⟨0,by simpa using (show 1 ≤ x from hx),by simpa using h⟩
    obtain ⟨j,lo,hi⟩ := ih (x/v) (Nat.div_lt_self hx hv) (Nat.div_pos (by omega) (by omega))
    exact ⟨j+1,by rw [Nat.pow_succ]; exact (Nat.le_div_iff_mul_le (by omega)).mp lo,
                by rw [Nat.pow_succ]; exact (Nat.div_lt_iff_lt_mul (by omega)).mp hi⟩

theorem nearby {x y d e : Nat} (hd : 0 < d) (he : 0 < e)
    (lo : d ≤ x) (eq : x/d = y/e) : x*e < 2*(y*d) := by
  have h1 := Nat.lt_mul_div_succ x hd
  have h2 := Nat.div_pos lo hd
  have h3 : x/d + 1 ≤ 2*(y/e) := by omega
  calc
    x*e < (d*(x/d+1))*e := Nat.mul_lt_mul_of_pos_right h1 he
    _ ≤ (d*(2*(y/e)))*e := Nat.mul_le_mul_right _ (Nat.mul_le_mul_left _ h3)
    _ = 2*((y/e*e)*d) := by ac_rfl
    _ ≤ 2*(y*d) := Nat.mul_le_mul_left _ (Nat.mul_le_mul_right _ (Nat.div_mul_le_self y e))

-- Divide successive powers of u by the largest v-power below each one.
-- Equal integer parts give two ratios strictly within a factor of two.
theorem closePowers {u v : Nat} (hu : 1 < u) (hv : 1 < v) :
    ∃ i j : Nat, 0 < i ∧ 0 < j ∧ u^i < 2*v^j ∧ v^j < 2*u^i := by
  have hpos : 0 < u := by omega
  have vpos : 0 < v := by omega
  have s := fun i : Nat => scale hv (u^i) (Nat.pow_pos hpos)
  let d (i : Nat) := Classical.choose (s i)
  have ds (i : Nat) : v^(d i) ≤ u^i ∧ u^i < v^(d i)*v := Classical.choose_spec (s i)
  obtain ⟨i,j,lt,eq⟩ := repeated v (fun i => u^i / v^(d i)) (fun i =>
    Nat.div_lt_of_lt_mul (ds i).2)
  have ci := nearby (Nat.pow_pos vpos) (Nat.pow_pos vpos) (ds i).1 eq
  have cj := nearby (Nat.pow_pos vpos) (Nat.pow_pos vpos) (ds j).1 eq.symm
  have dl : d i < d j := by
    by_cases h : d i < d j
    · exact h
    have a : 2*u^i ≤ u^j := by
      have hh := Nat.pow_le_pow_right hpos (show i+1 ≤ j from lt)
      rw [Nat.pow_succ,Nat.mul_comm] at hh
      exact Nat.le_trans (Nat.mul_le_mul_right _ (show 2 ≤ u from hu)) hh
    have b := Nat.pow_le_pow_right vpos (show d j ≤ d i by omega)
    have wrong := Nat.mul_le_mul a b
    rw [Nat.mul_assoc] at wrong
    exact False.elim (Nat.not_le_of_gt cj wrong)
  let w := u^i * v^(d i)
  have x : u^j * v^(d i) = w * u^(j-i) := by
    unfold w
    rw [Nat.mul_right_comm (u^i), ← Nat.pow_add, Nat.add_sub_of_le (by omega : i ≤ j)]
  have y : u^i * v^(d j) = w * v^(d j - d i) := by
    unfold w
    rw [Nat.mul_assoc, ← Nat.pow_add, Nat.add_sub_of_le (by omega : d i ≤ d j)]
  rw [x,y,Nat.mul_left_comm 2] at cj ci
  exact ⟨j-i,d j - d i,by omega,by omega,Nat.lt_of_mul_lt_mul_left cj,
         Nat.lt_of_mul_lt_mul_left ci⟩

structure Powers (p q k B C : Nat) : Prop where
  fromP : ∃ i : Nat, 0 < i ∧ B = p^i
  fromQ : ∃ j : Nat, 0 < j ∧ C = q^j
  lt : C < B
  near : B < 2*C
  bp : q^k ∣ B-1
  cq : p^k ∣ C-1

theorem liftPeriod {p e m : Nat} (h : p^e % m = 1) (i : Nat) :
    m ∣ (p^e)^i - 1 := by
  apply Nat.dvd_of_mod_eq_zero
  apply Nat.sub_mod_eq_zero_of_mod_eq
  rw [Nat.pow_mod, h, Nat.one_pow]

-- The two powers can additionally return to 1 modulo any positive
-- modulus coprime to the two primes.
theorem powersMod {p q k M : Nat} (hp : Prime p) (hq : Prime q)
    (ne : p ≠ q) (hk : 0 < k) (hm : 0 < M) (mp : M.Coprime p) (mq : M.Coprime q) :
    ∃ B C, (Powers p q k B C ∨ Powers q p k B C) ∧ M ∣ B-1 := by
  have co := separate hp hq ne
  have gt {r : Nat} (hr : Prime r) : 1 < M*r^k :=
    Nat.lt_of_lt_of_le (Nat.one_lt_pow (by omega : k ≠ 0) hr.1)
      (Nat.le_mul_of_pos_left _ hm)
  obtain ⟨m,hm',hmq⟩ := period (gt hq) (mp.mul_left (co.symm.pow_left k))
  obtain ⟨n,hn,hnp⟩ := period (gt hp) (mq.mul_left (co.pow_left k))
  have hu := Nat.one_lt_pow (by omega : m ≠ 0) hp.1
  have hv := Nat.one_lt_pow (by omega : n ≠ 0) hq.1
  obtain ⟨i,j,hi,hj,lo,up⟩ := closePowers hu hv
  have a : ∃ s : Nat, 0 < s ∧ (p^m)^i = p^s :=
    ⟨m*i,Nat.mul_pos hm' hi,(Nat.pow_mul _ _ _).symm⟩
  have b : ∃ s : Nat, 0 < s ∧ (q^n)^j = q^s :=
    ⟨n*j,Nat.mul_pos hn hj,(Nat.pow_mul _ _ _).symm⟩
  have cop := (co.pow m n).pow i j
  have diff : (p^m)^i ≠ (q^n)^j := by
    intro e
    rw [← e,Nat.coprime_self] at cop
    have := Nat.one_lt_pow (by omega : i ≠ 0) hu
    omega
  have d := liftPeriod hmq i
  have e := liftPeriod hnp j
  have s := Nat.dvd_trans (Nat.dvd_mul_left (q^k) M) d
  have t := Nat.dvd_trans (Nat.dvd_mul_left (p^k) M) e
  by_cases big : (q^n)^j < (p^m)^i
  · exact ⟨_,_,.inl ⟨a,b,big,lo,s,t⟩, Nat.dvd_trans (Nat.dvd_mul_right M _) d⟩
  · exact ⟨_,_,.inr ⟨b,a,by omega,up,t,s⟩, Nat.dvd_trans (Nat.dvd_mul_right M _) e⟩

theorem powers {p q k : Nat} (hp : Prime p) (hq : Prime q) (ne : p ≠ q) (hk : 0 < k) :
    ∃ B C, Powers p q k B C ∨ Powers q p k B C := by
  obtain ⟨B,C,h,_⟩ := powersMod hp hq ne hk (by decide : 0 < 1)
    (Nat.coprime_one_left p) (Nat.coprime_one_left q)
  exact ⟨B,C,h⟩

structure Equation where
  a : Nat
  b : Nat
  c : Nat
  pos : 0 < a
  ordered : a ≤ b
  sum : a + b = c
  primitive : a.Coprime b

-- Threshold tests encode exactly an exponent capped at k, or the full
-- exponent if the prime belongs to F. The term position is retained.
def Same (F : Nat → Prop) (k x y : Nat) : Prop :=
  ∀ t, Prime t → ∀ i : Nat, i ≤ k ∨ F t → (t^i ∣ x ↔ t^i ∣ y)

def Agree (F : Nat → Prop) (k : Nat) (x y : Equation) : Prop :=
  Same F k x.a y.a ∧ Same F k x.b y.b ∧ Same F k x.c y.c

theorem hiddenRaise {F : Nat → Prop} {k p n x : Nat} (hp : Prime p)
    (hidden : ¬ F p) (sat : p^k ∣ x) : Same F k x (p^n*x) := by
  intro t ht i permitted
  constructor
  · intro divides
    exact Nat.dvd_trans divides (Nat.dvd_mul_left x _)
  · intro divides
    by_cases eq : t = p
    · subst t
      have h := permitted.resolve_right hidden
      exact Nat.dvd_trans (Nat.pow_dvd_pow p h) sat
    · exact ((separate ht hp eq).pow i n).dvd_of_dvd_mul_left divides

theorem predecessor {x : Nat} (h : 0 < x) : x.Coprime (x-1) := by
  rw [Nat.coprime_iff_gcd_eq_one, Nat.gcd_self_sub_right (show 1 ≤ x from h), Nat.gcd_one_right]

-- Reducing (B-C, C-1) divides both by the same gcd as (B-1, C-1).
theorem scaledTwins {F : Nat → Prop} {p q k B C : Nat}
    (hp : Prime p) (hq : Prime q) (ne : p ≠ q) (hk : 0 < k)
    (fp : ¬ F p) (fq : ¬ F q) (pow : Powers p q k B C) :
    ∃ x y : Equation, x.a < x.b ∧ y.a < y.b ∧ x.c < y.c ∧ Agree F k x y ∧
      y.a = x.a ∧ y.b = B*x.b := by
  obtain ⟨u,hu,eu⟩ := pow.fromP
  obtain ⟨v,hv,ev⟩ := pow.fromQ
  have low := pow.lt
  have high := pow.near
  have hb : 1 < B := eu.symm ▸ Nat.one_lt_pow (by omega : u ≠ 0) hp.1
  have hc : 1 < C := ev.symm ▸ Nat.one_lt_pow (by omega : v ≠ 0) hq.1
  have cop : B.Coprime C := by rw [eu,ev]; exact (separate hp hq ne).pow u v
  obtain ⟨g,a,b,hg,ab,ea,eb⟩ := Nat.exists_coprime'
    (Nat.gcd_pos_of_pos_left (C-1) (show 0 < B-C by omega))
  let c := a+b
  have ec : B-1 = c*g := by unfold c; rw [Nat.add_mul,← ea,← eb]; omega
  have pa : 0 < a := by
    by_cases h : a = 0
    · rw [h,Nat.zero_mul] at ea; omega
    · omega
  have le : a ≤ b := Nat.le_of_mul_le_mul_right (by rw [← ea,← eb]; omega) hg
  have pg : p.Coprime g := by
    have b' := predecessor (show 0 < B by omega)
    have d : p ∣ B := by rw [eu]; simpa using Nat.pow_dvd_pow p (show 1 ≤ u from hu)
    exact (b'.coprime_dvd_left d).coprime_dvd_right ⟨c, by rw [ec,Nat.mul_comm]⟩
  have qg : q.Coprime g := by
    have c' := predecessor (show 0 < C by omega)
    have d : q ∣ C := by rw [ev]; simpa using Nat.pow_dvd_pow q (show 1 ≤ v from hv)
    exact (c'.coprime_dvd_left d).coprime_dvd_right ⟨b, by rw [eb,Nat.mul_comm]⟩
  have sb : p^k ∣ b := (pg.pow_left k).dvd_of_dvd_mul_right (eb ▸ pow.cq)
  have sc : q^k ∣ c := (qg.pow_left k).dvd_of_dvd_mul_right (ec ▸ pow.bp)
  have strict : a < b := by
    have bl := Nat.le_of_dvd (show 0 < b by omega) sb
    have big := Nat.one_lt_pow (by omega : k ≠ 0) hp.1
    by_cases h : a = b
    · rw [h,Nat.coprime_self] at ab; omega
    · omega
  have ax : a.Coprime B := by
    have t : B.Coprime (B-C) := by
      rw [Nat.coprime_iff_gcd_eq_one, Nat.gcd_self_sub_right (show C ≤ B by omega)]
      exact cop
    rw [ea] at t
    exact t.symm.coprime_mul_right
  have le' : a < B*b := Nat.lt_of_lt_of_le strict (Nat.le_mul_of_pos_left _ (by omega))
  have eq : a + B*b = C*c := by
    apply Nat.mul_right_cancel hg
    rw [Nat.add_mul,Nat.mul_assoc,Nat.mul_assoc,← ea,← eb,← ec,
        Nat.mul_sub_one,Nat.mul_sub_one,Nat.mul_comm C B]
    have := Nat.le_mul_of_pos_right B (show 0 < C by omega)
    omega
  have hi : c < C*c := by
    have := Nat.mul_lt_mul_of_pos_right hc (show 0 < c by unfold c; omega)
    simpa using this
  refine ⟨⟨a,b,c,pa,le,rfl,ab⟩, ⟨a,B*b,C*c,pa,Nat.le_of_lt le',eq,ax.mul_right ab⟩,
          strict,le',hi,⟨fun _ _ _ _ => Iff.rfl,?_,?_⟩,rfl,rfl⟩
  · change Same F k b (B*b)
    rw [eu]
    exact hiddenRaise hp fp sb
  · change Same F k c (C*c)
    rw [ev]
    exact hiddenRaise hq fq sc

theorem makeTwins {F : Nat → Prop} {p q k B C : Nat}
    (hp : Prime p) (hq : Prime q) (ne : p ≠ q) (hk : 0 < k)
    (fp : ¬ F p) (fq : ¬ F q) (pow : Powers p q k B C) :
    ∃ x y : Equation, x.a < x.b ∧ y.a < y.b ∧ x.c < y.c ∧ Agree F k x y := by
  obtain ⟨x,y,a,b,c,d,_⟩ := scaledTwins hp hq ne hk fp fq pow
  exact ⟨x,y,a,b,c,d⟩

theorem collision {F : Nat → Prop} {k p q : Nat} (hk : 0 < k)
    (hp : Prime p) (hq : Prime q) (ne : p ≠ q) (fp : ¬ F p) (fq : ¬ F q) :
    ∃ x y : Equation, x.a < x.b ∧ y.a < y.b ∧ x.c < y.c ∧ Agree F k x y := by
  obtain ⟨B,C,h|h⟩ := powers hp hq ne hk
  · exact makeTwins hp hq ne hk fp fq h
  · exact makeTwins hq hp (Ne.symm ne) hk fq fp h

theorem primeDivisor (n : Nat) (hn : 1 < n) : ∃ p, Prime p ∧ p ∣ n := by
  induction n using Nat.strongRecOn with
  | ind n ih =>
    by_cases h : Prime n
    · exact ⟨n,h,Nat.dvd_refl _⟩
    obtain ⟨d,dv,u,v⟩ : ∃ d, d ∣ n ∧ d ≠ 1 ∧ d ≠ n := by
      apply Classical.byContradiction
      intro no
      apply h
      refine ⟨hn,?_⟩
      intro d dv
      by_cases u : d = 1
      · exact .inl u
      · exact .inr (Classical.byContradiction fun v => no ⟨d,dv,u,v⟩)
    have := Nat.pos_of_dvd_of_pos dv (show 0 < n by omega)
    have := Nat.le_of_dvd (show 0 < n by omega) dv
    obtain ⟨p,hp,dp⟩ := ih d (by omega) (by omega)
    exact ⟨p,hp,Nat.dvd_trans dp dv⟩

-- After dividing by a common gcd, a prime on just one side would
-- force every power of that prime to divide the gcd.
theorem unitSide {g m n : Nat} (hg : 0 < g) (hm : 0 < m) (co : m.Coprime n)
    (all : ∀ p, Prime p → ∀ i : Nat, p^i ∣ m*g → p^i ∣ n*g) : m = 1 := by
  by_cases e : m = 1
  · exact e
  obtain ⟨p,hp,d⟩ := primeDivisor m (by omega)
  have every (i : Nat) : p^i ∣ g := by
    induction i with
    | zero => simp
    | succ i ih =>
      apply ((co.coprime_dvd_left d).pow_left (i+1)).dvd_of_dvd_mul_left
      apply all p hp (i+1)
      rw [Nat.pow_succ']
      exact Nat.mul_dvd_mul d ih
  have := Nat.le_of_dvd hg (every g)
  have := Nat.lt_of_lt_of_le (Nat.lt_two_pow_self (n := g)) (Nat.pow_le_pow_left hp.1 g)
  omega

theorem allPowers {x y : Nat} (hx : 0 < x) (hy : 0 < y)
    (all : ∀ p, Prime p → ∀ i : Nat, p^i ∣ x ↔ p^i ∣ y) : x = y := by
  obtain ⟨g,m,n,hg,co,ex,ey⟩ := Nat.exists_coprime' (Nat.gcd_pos_of_pos_left y hx)
  rw [ex,ey] at all ⊢
  have hm : 0 < m := Nat.pos_of_dvd_of_pos ⟨g,ex⟩ hx
  have hn : 0 < n := Nat.pos_of_dvd_of_pos ⟨g,ey⟩ hy
  rw [unitSide hg hm co (fun p h i => (all p h i).mp),
      unitSide hg hn co.symm (fun p h i => (all p h i).mpr)]

theorem recover {k x y : Nat} {F : Nat → Prop} (hx : 0 < x) (hy : 0 < y)
    (s : Same F k x y) (asked : ∀ p, Prime p → p^k ∣ x → F p) : x = y := by
  apply allPowers hx hy
  intro p hp i
  by_cases low : i ≤ k
  · exact s p hp i (.inl low)
  by_cases sat : p^k ∣ x
  · exact s p hp i (.inr (asked p hp sat))
  have d := Nat.pow_dvd_pow p (show k ≤ i by omega)
  exact iff_of_false (fun h => sat (Nat.dvd_trans d h))
    (fun h => sat ((s p hp k (.inl (Nat.le_refl _))).mpr (Nat.dvd_trans d h)))

theorem missing {k x y : Nat} {F : Nat → Prop} (hx : 0 < x) (hy : 0 < y)
    (s : Same F k x y) (ne : x ≠ y) : ∃ p, Prime p ∧ p^k ∣ x ∧ ¬ F p := by
  apply Classical.byContradiction
  intro no
  exact ne (recover hx hy s fun p hp d => Classical.byContradiction fun f => no ⟨p,hp,d,f⟩)

theorem Equation.bpos (x : Equation) : 0 < x.b := Nat.lt_of_lt_of_le x.pos x.ordered
theorem Equation.cpos (x : Equation) : 0 < x.c := by
  have := x.sum
  have := x.pos
  omega

theorem twoMatch (x y : Equation)
    (h : (x.a = y.a ∧ x.b = y.b) ∨ (x.a = y.a ∧ x.c = y.c) ∨
         (x.b = y.b ∧ x.c = y.c)) : x = y := by
  have := x.sum
  have := y.sum
  have ax : x.a = y.a := by omega
  have bx : x.b = y.b := by omega
  have cx : x.c = y.c := by omega
  cases x; cases y
  simp_all

def Separates (k : Nat) (F : Nat → Prop) : Prop :=
  ∀ x y : Equation, Agree F k x y → x = y

def AtMostOneMissing (F : Nat → Prop) : Prop :=
  ∀ p q, Prime p → Prime q → ¬ F p → ¬ F q → p = q

theorem oneMatch {k x y z w : Nat} {F : Nat → Prop} (hk : 0 < k)
    (one : AtMostOneMissing F) (hx : 0 < x) (hy : 0 < y) (hz : 0 < z) (hw : 0 < w)
    (co : x.Coprime z) (s : Same F k x y) (t : Same F k z w) : x = y ∨ z = w := by
  by_cases a : x = y
  · exact .inl a
  by_cases b : z = w
  · exact .inr b
  obtain ⟨p,hp,d,fp⟩ := missing hx hy s a
  obtain ⟨q,hq,e,fq⟩ := missing hz hw t b
  rw [← one p q hp hq fp fq] at e
  exact False.elim (Nat.not_coprime_of_dvd_of_dvd
    (Nat.one_lt_pow (by omega : k ≠ 0) hp.1) d e co)

theorem fixedCriterion {k : Nat} (hk : 0 < k) (F : Nat → Prop) :
    Separates k F ↔ AtMostOneMissing F := by
  constructor
  · intro sep p q hp hq fp fq
    apply Classical.byContradiction
    intro ne
    obtain ⟨x,y,_,_,lt,s⟩ := collision hk hp hq ne fp fq
    rw [sep x y s] at lt
    omega
  · intro one x y s
    have ac : x.a.Coprime x.c := by
      rw [← x.sum,Nat.coprime_iff_gcd_eq_one,Nat.gcd_self_add_right]
      exact x.primitive
    have bc : x.b.Coprime x.c := by
      rw [← x.sum,Nat.coprime_iff_gcd_eq_one,Nat.gcd_add_self_right]
      exact x.primitive.symm
    have := oneMatch hk one x.pos y.pos x.bpos y.bpos x.primitive s.1 s.2.1
    have := oneMatch hk one x.pos y.pos x.cpos y.cpos ac s.1 s.2.2
    have := oneMatch hk one x.bpos y.bpos x.cpos y.cpos bc s.2.1 s.2.2
    apply twoMatch
    omega

theorem noUniform {k : Nat} (hk : 0 < k) : ¬ Separates k (fun _ => False) := by
  intro sep
  have two : Prime 2 := by
    refine ⟨by decide,fun d dvd => ?_⟩
    have := Nat.pos_of_dvd_of_pos dvd (by decide)
    have := Nat.le_of_dvd (by decide : 0 < 2) dvd
    omega
  have three : Prime 3 := by
    refine ⟨by decide,fun d dvd => ?_⟩
    have := Nat.pos_of_dvd_of_pos dvd (by decide)
    have := Nat.le_of_dvd (by decide : 0 < 3) dvd
    have ne : d ≠ 2 := by intro e; rw [e] at dvd; exact absurd dvd (by decide)
    omega
  have := (fixedCriterion hk _).mp sep 2 3 two three id id
  omega

-- Given a prime panel covering the support, its saturated slots are public.
def Covers (axes : List Nat) (x : Equation) : Prop :=
  ∀ p, Prime p → p ∣ x.a ∨ p ∣ x.b ∨ p ∣ x.c → p ∈ axes

theorem finiteSupport (x : Equation) :
    ∃ axes : List Nat, Covers axes x ∧ ∀ p ∈ axes, Prime p := by
  classical
  refine ⟨(List.range (x.c+1)).filter (fun p => decide (Prime p)),?_,?_⟩
  · intro p hp d
    simp only [List.mem_filter,List.mem_range,decide_eq_true_eq]
    refine ⟨?_,hp⟩
    have := x.sum
    rcases d with h|h|h
    · have := Nat.le_of_dvd x.pos h; omega
    · have := Nat.le_of_dvd x.bpos h; omega
    · have := Nat.le_of_dvd x.cpos h; omega
  · intro p h
    exact of_decide_eq_true (List.mem_filter.mp h).2

def sat (k t : Nat) (axes : List Nat) := axes.filter fun p => decide (p^k ∣ t)

def plan (a b c : List Nat) :=
  if b.length ≤ a.length ∧ c.length ≤ a.length then b ++ c
  else if c.length ≤ b.length then a ++ c else a ++ b

def queries (k : Nat) (axes : List Nat) (x : Equation) :=
  plan (sat k x.a axes) (sat k x.b axes) (sat k x.c axes)

theorem publicPlan {k : Nat} {axes : List Nat} {x y : Equation}
    (pr : ∀ p ∈ axes, Prime p) (h : Agree (fun _ => False) k x y) :
    queries k axes x = queries k axes y := by
  have eq {t u : Nat} (s : Same (fun _ => False) k t u) :
      sat k t axes = sat k u axes := by
    apply List.filter_congr
    intro p mem
    simp only [s p (pr p mem) k (.inl (Nat.le_refl _))]
  unfold queries
  rw [eq h.1,eq h.2.1,eq h.2.2]

theorem planCost (a b c : List Nat) :
    (plan a b c).length = a.length + b.length + c.length -
      max a.length (max b.length c.length) ∧
    3*(plan a b c).length ≤ 2*(a.length + b.length + c.length) := by
  unfold plan
  split
  · simp only [List.length_append]; omega
  · split <;> simp only [List.length_append] <;> omega

theorem adaptiveRecovery {k : Nat} {axes : List Nat} {x y : Equation}
    (hk : 0 < k) (cov : Covers axes x)
    (h : Agree (fun p => p ∈ queries k axes x) k x y) : x = y := by
  have mem {p t : Nat} (hp : Prime p) (d : p^k ∣ t)
      (term : t = x.a ∨ t = x.b ∨ t = x.c) : p ∈ sat k t axes := by
    have dv : p ∣ t := Nat.dvd_trans
      (by simpa using Nat.pow_dvd_pow p (show 1 ≤ k from hk) : p ∣ p^k) d
    simp only [sat,List.mem_filter,decide_eq_true_eq]
    refine ⟨cov p hp ?_,d⟩
    rcases term with rfl|rfl|rfl
    · exact .inl dv
    · exact .inr (.inl dv)
    · exact .inr (.inr dv)
  apply twoMatch
  unfold queries plan at h
  split at h
  · exact .inr (.inr ⟨recover x.bpos y.bpos h.2.1 fun _ hp d =>
        List.mem_append.mpr (.inl (mem hp d (.inr (.inl rfl)))),
      recover x.cpos y.cpos h.2.2 fun _ hp d =>
        List.mem_append.mpr (.inr (mem hp d (.inr (.inr rfl))))⟩)
  · split at h
    · exact .inr (.inl ⟨recover x.pos y.pos h.1 fun _ hp d =>
        List.mem_append.mpr (.inl (mem hp d (.inl rfl))),
        recover x.cpos y.cpos h.2.2 fun _ hp d =>
        List.mem_append.mpr (.inr (mem hp d (.inr (.inr rfl))))⟩)
    · exact .inl ⟨recover x.pos y.pos h.1 fun _ hp d =>
        List.mem_append.mpr (.inl (mem hp d (.inl rfl))),
        recover x.bpos y.bpos h.2.1 fun _ hp d =>
        List.mem_append.mpr (.inr (mem hp d (.inr (.inl rfl))))⟩

#print axioms powers
#print axioms collision
#print axioms noUniform
#print axioms fixedCriterion
#print axioms finiteSupport
#print axioms publicPlan
#print axioms planCost
#print axioms adaptiveRecovery

-- A channel is the complete threshold sequence at a prime, with the
-- occupied term included. The public threshold prefix cannot be corrupted.
abbrev View := Nat → Nat → Prop × Prop × Prop
def report (x : Equation) : View :=
  fun p i => (p^i ∣ x.a, p^i ∣ x.b, p^i ∣ x.c)

def ExceptAt (k : Nat) (x : Equation) (w : View) (p : Nat) : Prop :=
  ∀ t, Prime t → ∀ i, i ≤ k ∨ t ≠ p → report x t i = w t i

def OneFault (k : Nat) (x : Equation) (w : View) (p : Nat) : Prop :=
  ExceptAt k x w p ∧ ∃ i, report x p i ≠ w p i

theorem reportAgree {x y : Equation} {F : Nat → Prop} {k : Nat} :
    Agree F k x y ↔
    ∀ p, Prime p → ∀ i : Nat, i ≤ k ∨ F p → report x p i = report y p i := by
  constructor
  · intro h p hp i hi
    exact Prod.ext (propext (h.1 p hp i hi))
      (Prod.ext (propext (h.2.1 p hp i hi)) (propext (h.2.2 p hp i hi)))
  · intro h
    exact ⟨fun p hp i hi => Iff.of_eq (congrArg Prod.fst (h p hp i hi)),
           fun p hp i hi => Iff.of_eq (congrArg (fun z => z.2.1) (h p hp i hi)),
           fun p hp i hi => Iff.of_eq (congrArg (fun z => z.2.2) (h p hp i hi))⟩

-- If a full vector with at most one altered channel still represents
-- an equation, it represents the original one.
theorem detectOne {k p : Nat} (hk : 0 < k) {x y : Equation}
    (h : ExceptAt k x (report y) p) : x = y := by
  have one : AtMostOneMissing (fun t => t ≠ p) := by
    intro r s _ _ a b
    exact (Classical.byContradiction a : r = p).trans (Classical.byContradiction b : s = p).symm
  exact (fixedCriterion hk _).mpr one x y (reportAgree.mpr h)

-- A splice of two valid exact views is one changed channel from each.
-- It uses genuine exponent readings even on the altered channels.
theorem ambiguousRepair {k p q : Nat} (hk : 0 < k)
    (hp : Prime p) (hq : Prime q) (ne : p ≠ q) :
    ∃ (x y : Equation) (w : View), x.c < y.c ∧ OneFault k x w p ∧ OneFault k y w q := by
  obtain ⟨x,y,_,_,lt,h⟩ := collision (F := fun t => t ≠ p ∧ t ≠ q)
    hk hp hq ne (fun t => t.1 rfl) (fun t => t.2 rfl)
  have eq := reportAgree.mp h
  let w : View := fun t => if t = p then report y t else report x t
  have ex : ExceptAt k x w p := by
    intro t ht i hi
    by_cases e : t = p
    · rw [show w t = report y t by simp [w,e]]
      exact eq t ht i (.inl (hi.resolve_right (fun n => n e)))
    · simp [w,e]
  have ey : ExceptAt k y w q := by
    intro t ht i hi
    by_cases e : t = p
    · simp [w,e]
    · rw [show w t = report x t by simp [w,e]]
      exact (eq t ht i (hi.imp_right (fun d => ⟨e,d⟩))).symm
  refine ⟨x,y,w,lt,⟨ex,?_⟩,ey,?_⟩
  · apply Classical.byContradiction
    intro no
    have all (t i : Nat) : report x t i = w t i := by
      by_cases e : t = p
      · subst t
        exact Classical.byContradiction fun d => no ⟨i,d⟩
      · simp [w,e]
    have same : y = x := detectOne (p := q) hk fun t ht i hi =>
      (ey t ht i hi).trans (all t i).symm
    rw [same] at lt
    omega
  · apply Classical.byContradiction
    intro no
    have all (t : Nat) (ht : Prime t) (i : Nat) : report y t i = w t i := by
      by_cases e : t = q
      · subst t
        exact Classical.byContradiction fun d => no ⟨i,d⟩
      · exact ey t ht i (.inr e)
    have same : x = y := detectOne (p := p) hk fun t ht i hi =>
      (ex t ht i hi).trans (all t ht i).symm
    rw [same] at lt
    omega

theorem noCorrection {k p q : Nat} (hk : 0 < k)
    (hp : Prime p) (hq : Prime q) (ne : p ≠ q) :
    ¬ ∃ decode : View → Equation, ∀ x w t, Prime t → OneFault k x w t → decode w = x := by
  rintro ⟨decode,ok⟩
  obtain ⟨x,y,w,lt,a,b⟩ := ambiguousRepair hk hp hq ne
  rw [← ok x w p hp a, ← ok y w q hq b] at lt
  omega

#print axioms detectOne
#print axioms ambiguousRepair
#print axioms noCorrection

-- Relaxed model, implied by one altered exponent with its owner unchanged.
-- C unchanged: either B is measured correctly or A is correct and the
-- measured B differs by an integer factor of at least two.
def unchangedTotal (A B C : Nat) (x : Equation) : Prop :=
  x.c = C ∧ (x.b = B ∨ (x.a = A ∧ (2*x.b ≤ B ∨ 2*B ≤ x.b)))

def possible (A B C : Nat) (x : Equation) : Prop :=
  unchangedTotal A B C x ∨ (x.a = A ∧ x.b = B)

theorem sameTotalUnique {A B C : Nat} {x y : Equation}
    (hx : unchangedTotal A B C x) (hy : unchangedTotal A B C y) : x = y := by
  have := x.sum
  have := y.sum
  have := x.pos
  have := y.pos
  have := x.ordered
  have := y.ordered
  unfold unchangedTotal at hx hy
  apply twoMatch
  omega

theorem oneTrustedBit {A B C k : Nat} {S : Equation → Prop}
    (fit : ∀ z, S z → possible A B C z)
    (cap : ∀ x y, S x → S y → Same (fun _ => False) k x.c y.c)
    {x y : Equation} (hx : S x) (hy : S y) (ne : x ≠ y) :
    ∃ p i : Nat, Prime p ∧ k < i ∧
       ∀ u v, S u → S v → (p^i ∣ u.c ↔ p^i ∣ v.c) → u = v := by
  have orig {u v : Equation} (hu : u.a = A ∧ u.b = B)
      (hv : v.a = A ∧ v.b = B) : u = v :=
    twoMatch u v (.inl ⟨hu.1.trans hv.1.symm, hu.2.trans hv.2.symm⟩)
  have pair : ∀ z, S z → z = x ∨ z = y := by
    intro z hz
    rcases fit x hx with a|a <;> rcases fit y hy with b|b
    · exact False.elim (ne (sameTotalUnique a b))
    · exact (fit z hz).imp (fun h => sameTotalUnique h a) (fun h => orig h b)
    · exact (fit z hz).symm.imp (fun h => orig h a) (fun h => sameTotalUnique h b)
    · exact False.elim (ne (orig a b))
  have diff : x.c ≠ y.c := by
    intro eq
    apply ne
    rcases fit x hx with a|a <;> rcases fit y hy with b|b
    · exact sameTotalUnique a b
    · exact sameTotalUnique a ⟨eq.symm.trans a.1, .inl b.2⟩
    · exact sameTotalUnique ⟨eq.trans b.1, .inl a.2⟩ b
    · exact orig a b
  obtain ⟨p,i,hp,split⟩ : ∃ p i : Nat, Prime p ∧ ¬ (p^i ∣ x.c ↔ p^i ∣ y.c) := by
    apply Classical.byContradiction
    intro h
    exact diff (allPowers x.cpos y.cpos (fun p hp i =>
      Classical.byContradiction (fun d => h ⟨p,i,hp,d⟩)))
  have gt : k < i := by
    by_cases le : i ≤ k
    · exact False.elim (split (cap x y hx hy p hp i (.inl le)))
    · omega
  refine ⟨p,i,hp,gt,?_⟩
  intro u v hu hv same
  rcases pair u hu with rfl|rfl <;> rcases pair v hv with e|e <;> subst v
  · rfl
  · exact False.elim (split same)
  · exact False.elim (split same.symm)
  · rfl

-- The measured A,B,C need not form an equation. One faulty saturated
-- exponent replaces a term by another in an integer prime-power ratio.
def raised (k x y : Nat) : Prop :=
  ∃ p n : Nat, Prime p ∧ 0 < n ∧ p^k ∣ x ∧ y = p^n*x

def shift (k x y : Nat) : Prop := raised k x y ∨ raised k y x

def admissible (k A B C : Nat) (x : Equation) : Prop :=
  (x.a = A ∧ x.b = B ∧ x.c = C) ∨
  (shift k x.a A ∧ x.b = B ∧ x.c = C) ∨
  (x.a = A ∧ shift k x.b B ∧ x.c = C) ∨
  (x.a = A ∧ x.b = B ∧ shift k x.c C)

theorem shiftGap {k x y : Nat} (s : shift k x y) : 2*x ≤ y ∨ 2*y ≤ x := by
  have twice {u v : Nat} (h : raised k u v) : 2*u ≤ v := by
    obtain ⟨p,n,hp,hn,_,rfl⟩ := h
    exact Nat.mul_le_mul_right u (Nat.one_lt_pow (by omega : n ≠ 0) hp.1)
  exact s.imp twice twice

theorem capPreserved {k x y : Nat} (s : shift k x y) :
    Same (fun _ => False) k x y := by
  have same {u v : Nat} (h : raised k u v) : Same (fun _ => False) k u v := by
    obtain ⟨p,n,hp,_,sat,rfl⟩ := h
    exact hiddenRaise hp id sat
  rcases s with h|h
  · exact same h
  · exact fun p hp i hi => (same h p hp i hi).symm

theorem fits {k A B C : Nat} {x : Equation} (h : admissible k A B C x) :
    possible A B C x := by
  rcases h with ⟨a,b,_⟩|⟨_,b,c⟩|⟨a,s,c⟩|⟨a,b,_⟩
  · exact .inr ⟨a,b⟩
  · exact .inl ⟨c,.inl b⟩
  · exact .inl ⟨c,.inr ⟨a,shiftGap s⟩⟩
  · exact .inr ⟨a,b⟩

theorem cappedC {k A B C : Nat} {x : Equation} (h : admissible k A B C x) :
    Same (fun _ => False) k x.c C := by
  have hc : x.c = C ∨ shift k x.c C := by
    rcases h with ⟨_,_,e⟩|⟨_,_,e⟩|⟨_,_,e⟩|⟨_,_,e⟩
    · exact .inl e
    · exact .inl e
    · exact .inl e
    · exact .inr e
  rcases hc with e|s
  · rw [e]
    exact fun _ _ _ _ => Iff.rfl
  · exact capPreserved s

theorem separateRepairs {k A B C : Nat} {x y : Equation}
    (hx : admissible k A B C x) (hy : admissible k A B C y) (ne : x ≠ y) :
    ∃ p i : Nat, Prime p ∧ k < i ∧
      ∀ u v, admissible k A B C u → admissible k A B C v →
      (p^i ∣ u.c ↔ p^i ∣ v.c) → u = v := by
  apply oneTrustedBit (A := A) (B := B) (C := C) (fun _ h => fits h) _ hx hy ne
  intro u v hu hv p hp i hi
  exact (cappedC hu p hp i hi).trans (cappedC hv p hp i hi).symm

theorem atMostTwoRepairs {k A B C : Nat} {x y z : Equation}
    (hx : admissible k A B C x) (hy : admissible k A B C y)
    (hz : admissible k A B C z) (ne : x ≠ y) : z = x ∨ z = y := by
  obtain ⟨p,i,_,_,split⟩ := separateRepairs hx hy ne
  by_cases h : p^i ∣ x.c ↔ p^i ∣ z.c
  · exact .inl (split z x hz hx h.symm)
  have bad : ¬ (p^i ∣ x.c ↔ p^i ∣ y.c) := fun e => ne (split x y hx hy e)
  exact .inr (split z y hz hy (by omega))

#print axioms sameTotalUnique
#print axioms oneTrustedBit
#print axioms separateRepairs
#print axioms atMostTwoRepairs

-- Coherent substitution. A locked strategy may adapt future requests
-- to earlier replies. Any private random tape can first be fixed.
inductive Strategy (Request Outcome : Type) where
  | finish (value : Outcome)
  | ask (q : Request) (next : Bool → Strategy Request Outcome)

def interact {Q R : Type} (read : Q → Bool) : Strategy Q R → List (Q × Bool) × R
  | .finish value => ([], value)
  | .ask q next =>
    let t := interact read (next (read q))
    ((q, read q) :: t.1, t.2)

theorem indistinguishable {Q R : Type} (s : Strategy Q R)
    {live substitute : Q → Bool} (same : ∀ q, live q = substitute q) :
    interact live s = interact substitute s := by
  rw [funext same]

theorem noClosedDetector {Q : Type} (s : Strategy Q Bool)
    {live substitute : Q → Bool} (same : ∀ q, live q = substitute q) :
    ¬ ((interact live s).2 = true ∧ (interact substitute s).2 = false) := by
  rw [indistinguishable s same]
  simp

def shear (x : Equation) (m : Nat) : Equation where
  a := x.a
  b := x.b + m*x.a
  c := x.c + m*x.a
  pos := x.pos
  ordered := by have := x.ordered; omega
  sum := by rw [← Nat.add_assoc, x.sum]
  primitive := by
    rw [Nat.coprime_iff_gcd_eq_one,Nat.gcd_add_mul_right_right]
    exact x.primitive

def observed (x : Equation) (p m : Nat) : Prop := p ∣ (shear x m).b

-- The unsigned determinant vanishes exactly on equal reduced ratios.
def gap (x y : Equation) : Nat :=
  (x.b*y.a - y.b*x.a) + (y.b*x.a - x.b*y.a)

theorem nonzeroGap {x y : Equation} (ne : x ≠ y) : 0 < gap x y := by
  have inject {u v : Equation} (e : u.b*v.a = v.b*u.a) : u.a ∣ v.a := by
    apply u.primitive.dvd_of_dvd_mul_left
    rw [e]
    exact Nat.dvd_mul_left _ _
  by_cases e : x.b*y.a = y.b*x.a
  · have eq := Nat.dvd_antisymm (inject e) (inject e.symm)
    rw [eq] at e
    exact False.elim (ne (twoMatch x y (.inl ⟨eq,Nat.mul_right_cancel y.pos e⟩)))
  · unfold gap; omega

theorem gapTest {x y : Equation} {p m : Nat} (co : p.Coprime y.a)
    (predicted : observed y p m) :
    observed x p m ↔ p ∣ gap x y := by
  let X := (x.b + m*x.a)*y.a
  let Y := (y.b + m*y.a)*x.a
  have hy : p ∣ Y := Nat.dvd_trans predicted (Nat.dvd_mul_right _ x.a)
  have reduce : observed x p m ↔ p ∣ X :=
    ⟨fun h => Nat.dvd_trans h (Nat.dvd_mul_right _ y.a),co.dvd_of_dvd_mul_right⟩
  have de : (X-Y)+(Y-X) = gap x y := by
    unfold X Y gap
    rw [Nat.add_mul, Nat.add_mul, Nat.mul_assoc m x.a, Nat.mul_assoc m y.a,
        Nat.mul_comm y.a x.a]
    omega
  rw [reduce, ← de]
  constructor
  · intro hx
    exact Nat.dvd_add (Nat.dvd_sub hx hy) (Nat.dvd_sub hy hx)
  · intro d
    by_cases le : X ≤ Y
    · have h : p ∣ Y-X := by simpa [Nat.sub_eq_zero_of_le le] using d
      apply (Nat.dvd_add_left h).mp
      rw [Nat.add_sub_of_le le]
      exact hy
    · have l : Y ≤ X := by omega
      have h : p ∣ X-Y := by simpa [Nat.sub_eq_zero_of_le l] using d
      have := Nat.dvd_add h hy
      rwa [Nat.sub_add_cancel l] at this

theorem targetExists (y : Equation) {p : Nat} (hp : Prime p)
    (co : p.Coprime y.a) : ∃ m < p, observed y p m := by
  obtain ⟨n,hn,he⟩ := period hp.1 co
  cases n with
  | zero => omega
  | succ j =>
    let d := y.b*(p-1)
    refine ⟨(d*y.a^j)%p, Nat.mod_lt _ (by have := hp.1; omega), ?_⟩
    change p ∣ y.b + (d*y.a^j % p)*y.a
    apply Nat.dvd_of_mod_eq_zero
    have h : y.b + d = y.b*p := by
      unfold d
      rw [Nat.mul_sub_one]
      have := Nat.le_mul_of_pos_right y.b (show 0 < p by have := hp.1; omega)
      omega
    rw [← Nat.add_mod_mod, Nat.mod_mul_mod, Nat.mul_assoc, ← Nat.pow_succ,
        ← Nat.mul_mod_mod, he, Nat.mul_one, Nat.add_mod_mod, h]
    exact Nat.mod_eq_zero_of_dvd (Nat.dvd_mul_left _ _)

theorem heightTest {x y : Equation} {p m : Nat} (ne : x ≠ y)
    (co : p.Coprime y.a) (large : x.c*y.c < p) (yes : observed y p m) :
    ¬ observed x p m := by
  intro also
  have lower := Nat.le_of_dvd (nonzeroGap ne) ((gapTest co yes).mp also)
  have := x.sum
  have := y.sum
  have := Nat.mul_le_mul (show x.b ≤ x.c by omega) (show y.a ≤ y.c by omega)
  have h := Nat.mul_le_mul (show x.a ≤ x.c by omega) (show y.b ≤ y.c by omega)
  rw [Nat.mul_comm x.a y.b] at h
  unfold gap at lower
  omega

theorem outside {M : Nat} (hm : 0 < M) : ∃ p, Prime p ∧ M.Coprime p := by
  obtain ⟨p,hp,d⟩ := primeDivisor (M+1) (by omega)
  have h : M.Coprime (M+1) := by
    rw [Nat.coprime_iff_gcd_eq_one,Nat.gcd_self_add_right,Nat.gcd_one_right]
  exact ⟨p,hp,h.coprime_dvd_right d⟩

theorem somePrimeSeparates {x y : Equation} (ne : x ≠ y) :
    ∃ p m, Prime p ∧ m < p ∧ observed y p m ∧ ¬ observed x p m := by
  obtain ⟨p,hp,hco⟩ := outside (Nat.mul_pos (nonzeroGap ne) y.pos)
  obtain ⟨d,co⟩ := Nat.coprime_mul_iff_right.mp hco.symm
  obtain ⟨m,lt,h⟩ := targetExists y hp co
  exact ⟨p,m,hp,lt,h,fun e => (Nat.not_coprime_of_dvd_of_dvd hp.1
    (Nat.dvd_refl _) ((gapTest co h).mp e)) d⟩


theorem occupiedBlind {x y : Equation} {k p : Nat} (hk : 0 < k) (hp : Prime p)
    (s : Agree (fun _ => False) k x y) (used : p ∣ x.a ∨ p ∣ x.b ∨ p ∣ x.c)
    (m : Nat) : observed x p m ↔ observed y p m := by
  have supp {u v : Nat} (h : Same (fun _ => False) k u v) : p ∣ u ↔ p ∣ v := by
    simpa using h p hp 1 (.inl hk)
  have cancel {t : Nat} (co : p.Coprime t) (n : Nat) :
      p ∣ n*t ↔ p ∣ n :=
    ⟨co.dvd_of_dvd_mul_right, fun h => Nat.dvd_trans h (Nat.dvd_mul_right _ _)⟩
  have btest {z : Equation} (h : p ∣ z.b) :
      observed z p m ↔ p ∣ m := by
    change p ∣ z.b + m*z.a ↔ p ∣ m
    rw [Nat.dvd_add_right h]
    exact cancel (z.primitive.symm.coprime_dvd_left h) m
  have ctest {z : Equation} (h : p ∣ z.c) (n : Nat) :
      observed z p (n+1) ↔ p ∣ n := by
    have ac : z.a.Coprime z.c := by
      rw [← z.sum,Nat.coprime_iff_gcd_eq_one,Nat.gcd_self_add_right]
      exact z.primitive
    change p ∣ z.b + (n+1)*z.a ↔ p ∣ n
    have eq : z.b + (n+1)*z.a = z.c + n*z.a := by
      rw [Nat.succ_mul,← z.sum]; omega
    rw [eq,Nat.dvd_add_right h]
    exact cancel (ac.symm.coprime_dvd_left h) n
  rcases used with a|b|c
  · have left := Nat.dvd_trans a (Nat.dvd_mul_left x.a m)
    have right := Nat.dvd_trans ((supp s.1).mp a) (Nat.dvd_mul_left y.a m)
    exact (Nat.dvd_add_left left).trans ((supp s.2.1).trans (Nat.dvd_add_left right).symm)
  · exact (btest b).trans (btest ((supp s.2.1).mp b)).symm
  · cases m with
    | zero => simpa [observed,shear] using supp s.2.1
    | succ n => exact (ctest c n).trans (ctest ((supp s.2.2).mp c) n).symm

-- A fixed finite bank fails on some valid pairs, even for adaptive
-- sequences of actions and even when the actuator reaches the true sum.
theorem fixedModulus {M k : Nat} (hm : 0 < M) (hk : 0 < k) :
    ∃ x y : Equation, x.c < y.c ∧ Agree (fun _ => False) k x y ∧
      ∀ d, d ∣ M → ∀ m, observed x d m ↔ observed y d m := by
  obtain ⟨p,hp,mp⟩ := outside hm
  obtain ⟨q,hq,mc⟩ := outside (Nat.mul_pos hm (show 0 < p by have := hp.1; omega))
  have mq := mc.coprime_dvd_left (Nat.dvd_mul_right M p)
  have pq := mc.coprime_dvd_left (Nat.dvd_mul_left p M)
  have ne : p ≠ q := by
    intro e
    rw [← e,Nat.coprime_self] at pq
    have := hp.1
    omega
  obtain ⟨B,C,pow,modB⟩ := powersMod hp hq ne hk hm mp mq
  have hb : 1 < B := by
    rcases pow with h|h <;> have := h.lt <;> have := h.near <;> omega
  have ex : ∃ x y : Equation, x.a < x.b ∧ y.a < y.b ∧ x.c < y.c ∧
      Agree (fun _ => False) k x y ∧ y.a = x.a ∧ y.b = B*x.b := by
    rcases pow with h|h
    · exact scaledTwins hp hq ne hk id id h
    · exact scaledTwins hq hp (Ne.symm ne) hk id id h
  obtain ⟨x,y,_,_,lt,s,a,b⟩ := ex
  refine ⟨x,y,lt,s,?_⟩
  intro d hd m
  have add : d ∣ (B-1)*x.b :=
    Nat.dvd_trans (Nat.dvd_trans hd modB) (Nat.dvd_mul_right _ _)
  change d ∣ x.b + m*x.a ↔ d ∣ y.b + m*y.a
  have eq : y.b = (B-1)*x.b + x.b := by
    rw [b,← Nat.succ_mul, Nat.succ_eq_add_one, Nat.sub_add_cancel (by omega : 1 ≤ B)]
  rw [a,eq,Nat.add_assoc, Nat.dvd_add_right add]

theorem fixedPanel (S : List Nat) {k : Nat}
    (pr : ∀ p ∈ S, Prime p) (hk : 0 < k) :
    ∃ x y : Equation, x.c < y.c ∧ Agree (fun _ => False) k x y ∧
      ∀ d ∈ S, ∀ m, observed x d m ↔ observed y d m := by
  have common : ∃ M : Nat, 0 < M ∧ ∀ p ∈ S, p ∣ M := by
    induction S with
    | nil => exact ⟨1,by decide,by simp⟩
    | cons a l ih =>
      obtain ⟨M,hm,d⟩ := ih (fun p h => pr p (List.mem_cons_of_mem _ h))
      have := (pr a (by simp)).1
      refine ⟨a*M, Nat.mul_pos (by omega) hm, ?_⟩
      intro t h
      rcases List.mem_cons.mp h with e|h
      · rw [e]; exact Nat.dvd_mul_right _ _
      · exact Nat.dvd_trans (d t h) (Nat.dvd_mul_left _ _)
  obtain ⟨M,hm,h⟩ := common
  obtain ⟨x,y,lt,s,blind⟩ := fixedModulus hm hk
  exact ⟨x,y,lt,s,fun d hd => blind d (h d hd)⟩

#print axioms indistinguishable
#print axioms noClosedDetector
#print axioms nonzeroGap
#print axioms gapTest
#print axioms targetExists
#print axioms heightTest
#print axioms somePrimeSeparates
#print axioms occupiedBlind
#print axioms fixedModulus
#print axioms fixedPanel

end Resolution
