/-
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B proof.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 seek a cheaper calibration using arbitrary pairs of the original observers
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synthetic binary hierarchies with local frequency lists and reliable calibration
OFF-FRAME: resolves the addressed private setting

After Action, Wiring, Inventory, Cycles and Inquiry. A cycle needs only
one overlap on each surviving link, possibly in different worlds.
-/
set_option autoImplicit false
namespace Exact
open Action Wiring Inventory Cycles

variable {W I Q R : Type} [DecidableEq I]
variable {s : Sensor W I} {D : I → Prop} {step mate : I → I}
variable {t : Plan I} {base : W} {c : Stock I} {v : Lives W I} {f : Nat}

def Connected (s : Sensor W I) (D : I → Prop) :=
  ∀ p, ∀ color : I → Bool,
    (∀ i, D i → i ≠ p → ∀ j, D j → j ≠ p → Meet s p i j → color i = color j) →
    ∃ bit, ∀ i, D i → i ≠ p → color i = bit

def walk (step : I → I) (z : I) : Nat → I
  | 0 => z
  | n+1 => step (walk step z n)

structure Circuit (s : Sensor W I) (D : I → Prop) (step mate : I → I) : Prop where
  outside : ∀ i, D i → ¬ D (mate i)
  distinct : ∀ i, D i → ∀ j, D j → mate i = mate j → i = j
  closed : ∀ i, D i → D (step i)
  tour : ∀ i, D i → ∀ j, D j → ∃ n, walk step i n = j
  link : ∀ i, D i → ∀ p, i ≠ p → step i ≠ p → mate (step i) ≠ p → Meet s p i (step i)

omit [DecidableEq I] in
theorem connected (h : Circuit s D step mate) (someD : ∃ i, D i) : Connected s D := by
  classical
  intro p color agree
  have start : ∃ z, D z ∧ ∀ i, D i → i = p ∨ mate (step i) = p → step i = z := by
    by_cases low : D p
    · refine ⟨step p,h.closed p low,?_⟩
      intro i hi e
      rcases e with eq | eq
      · exact congrArg step eq
      · exact False.elim (h.outside _ (h.closed _ hi) (eq.symm ▸ low))
    by_cases own : ∃ z, D z ∧ mate z = p
    · obtain ⟨z,hz,eq⟩ := own
      refine ⟨z,hz,?_⟩
      intro i hi e
      rcases e with same | same
      · exact False.elim (low (same ▸ hi))
      · exact h.distinct _ (h.closed _ hi) z hz (same.trans eq.symm)
    obtain ⟨z,hz⟩ := someD
    refine ⟨z,hz,?_⟩
    intro i hi e
    rcases e with same | same
    · exact False.elim (low (same ▸ hi))
    · exact False.elim (own ⟨_,h.closed _ hi,same⟩)
  obtain ⟨z,hz,restart⟩ := start
  have along (n : Nat) : D (walk step z n) ∧
      (walk step z n ≠ p → color (walk step z n) = color z) := by
    induction n with
    | zero => exact ⟨hz,fun _ => rfl⟩
    | succ n ih =>
      let i := walk step z n
      refine ⟨h.closed i ih.1,?_⟩
      intro ne
      change color (step i) = color z
      by_cases cut : i = p ∨ mate (step i) = p
      · exact congrArg color (restart i ih.1 cut)
      have ip : i ≠ p := fun e => cut (Or.inl e)
      have qp : mate (step i) ≠ p := fun e => cut (Or.inr e)
      exact (agree i ih.1 ip _ (h.closed i ih.1) ne
        (h.link i ih.1 p ip ne qp)).symm.trans (ih.2 ip)
  refine ⟨color z,?_⟩
  intro i hi ne
  obtain ⟨n,eq⟩ := h.tour z hz i hi
  rw [← eq] at ne ⊢
  exact (along n).2 ne

theorem obstruction (joined : Connected s D) (hide : Private s) (many : Plural D)
    (bank : Fits t c) (ok : Fixed s t v) (same : Uniform s base t v)
    (short : ∀ k, D k → c k < v base k false + v base k true) : False := by
  induction t generalizing v c with
  | done u z =>
    have one (i : I) (hi : D i) : u = i := by
      rcases alive _ _ _ (short i hi) with a | b
      · exact congrArg Prod.fst (ok base i false [] a)
      · exact congrArg Prod.fst (ok base i true [] b)
    obtain ⟨i,hi,j,hj,ne⟩ := many
    exact ne ((one i hi).symm.trans (one j hj))
  | ask p test next ih =>
    obtain ⟨used,fits⟩ := bank
    obtain ⟨bit,constant⟩ := joined p (fun k => test (s base k false p)) (by
      intro i hi ip j hj jp overlap
      obtain ⟨a,b,e⟩ := overlap
      exact (exterior hide same i ip (short i hi) a).trans
        ((congrArg test e).trans (exterior hide same j jp (short j hj) b).symm))
    apply ih bit (fits bit) (fixedStep ok bit) (uniformStep same bit)
    intro k hk
    have both := fun b => realizable _ (fits b) (fixedStep ok b)
    exact preserve hide used both base k (short k hk) bit (constant k hk)

theorem impossible (w : W) (hide : Private s) (many : Plural D)
    (circuit : Circuit s D step mate) (thin : ∀ k, D k → c k ≤ 2*f+1)
    (bank : Fits t c) (ok : Fixed s t (fun _ _ _ => f+1)) (same : Equal s t f) : False := by
  have u : Uniform s w t (fun _ _ _ => f+1) :=
    fun i x noise e v => same i x noise (Nat.le_of_lt_succ e) w v
  apply obstruction (connected circuit ⟨_,many.choose_spec.1⟩) hide many bank ok u
  intro k hk
  have bound := thin k hk
  change c k < f+1 + (f+1)
  omega

-- Q may be any calibration menu and R any reply alphabet. Each node
-- can condition its entire continuation on the exact answer.
inductive Policy (I Q R : Type)
  | stop (t : Plan I)
  | ask (x : Q) (next : R → Policy I Q R)

def Valid (s : Sensor W I) (c : Stock I) (f : Nat) (read : W → Q → R)
    (P : W → Prop) : Policy I Q R → Prop
  | .stop t => Fits t c ∧ Fixed (Inquiry.restrict s P) t (fun _ _ _ => f+1) ∧
      Equal (Inquiry.restrict s P) t f
  | .ask x next => ∀ z, (∃ w, P w ∧ read w x = z) →
      Valid s c f read (fun w => P w ∧ read w x = z) (next z)

def cost (value : Q → R) : Policy I Q R → Nat
  | .stop _ => 0
  | .ask x next => cost value (next (value x)) + 1

def Block (s : Sensor W I) (c : Stock I) (f : Nat) (P : W → Prop) :=
  (∃ w, P w) ∧ ∃ D step mate, Plural D ∧ Circuit (Inquiry.restrict s P) D step mate ∧
    ∀ i, D i → c i ≤ 2*f+1

-- An adversary can retain just a subset of compatible worlds at each
-- step. The subset must stay nonempty and the answer precedes the next query.
def Wall (s : Sensor W I) (c : Stock I) (f : Nat) (read : W → Q → R) :
    Nat → (W → Prop) → Prop
  | 0, P => Block s c f P
  | b+1, P => Block s c f P ∧ ∀ x, ∃ z T,
      (∀ w, T w → P w ∧ read w x = z) ∧ Wall s c f read b T

variable {read : W → Q → R} {P U : W → Prop} {b : Nat}

omit [DecidableEq I] in
theorem now (hard : Wall s c f read b P) : Block s c f P := by
  cases b with
  | zero => exact hard
  | succ _ => exact hard.1

theorem lower (hide : Private s) (hard : Wall s c f read b P)
    (sub : ∀ w, P w → U w) (u : Policy I Q R) (good : Valid s c f read U u) :
    ∃ w, P w ∧ b < cost (read w) u := by
  induction u generalizing b U P with
  | stop t =>
    obtain ⟨⟨w,hw⟩,D,step,mate,many,circuit,thin⟩ := now hard
    obtain ⟨bank,ok,same⟩ := good
    let extend : {w // P w} → {w // U w} := fun a => ⟨a.val, sub _ a.property⟩
    exact False.elim (impossible (s := Inquiry.restrict s P) ⟨w,hw⟩
      (fun a => hide a.val) many circuit thin bank
      (fun a => ok (extend a)) (fun i x n e a d => same i x n e (extend a) (extend d)))
  | ask x next ih =>
    cases b with
    | zero =>
      obtain ⟨w,hw⟩ := (now hard).1
      exact ⟨w,hw,Nat.zero_lt_succ _⟩
    | succ b =>
      obtain ⟨z,T,agree,rest⟩ := hard.2 x
      have extend (w : W) (h : T w) : U w ∧ read w x = z :=
        ⟨sub _ (agree _ h).1,(agree _ h).2⟩
      obtain ⟨a,ha⟩ := (now rest).1
      obtain ⟨w,hw,gt⟩ := ih z rest extend (good z ⟨a,extend _ ha⟩)
      refine ⟨w,(agree w hw).1,?_⟩
      rw [cost,(agree w hw).2]
      exact Nat.succ_lt_succ gt

#print axioms connected
#print axioms obstruction
#print axioms impossible
#print axioms now
#print axioms lower
end Exact
