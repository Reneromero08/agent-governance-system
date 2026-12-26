/-
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B proof.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 learn the order and cost of using complementary observers
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synthetic coordinate panels with reliable calibration and private binary markers
OFF-FRAME: resolves the addressed private setting

Prepend Action, Wiring, Inventory, Capacity and Packing.
-/
set_option autoImplicit false
namespace Grid
open Action Wiring Inventory Capacity

variable {W I : Type} [DecidableEq I]
variable {s : Sensor W I} {v : Lives W I} {base : W}
variable {q p : I} {c : Stock I} {t : Plan I} {f : Nat}
variable {test : Nat → Bool} {next : Bool → Plan I}

-- Only the axis witnesses and their receiver have to agree outside q.
def Axis (s : Sensor W I) (q : I) (xs : List I) :=
  ∀ p, p ≠ q → ∃ z, ∀ i, (i = q ∨ i ∈ xs) → i ≠ p → ∃ w, s w i false p = z

-- A single bit can preserve all charges if each external charged peer
-- honestly gives that bit. Preserve handles an internal peer at p too.
theorem keep (hide : Private s) (xs : List I) (bank : Fits (.ask p test next) c)
    (ok : Fixed s (.ask p test next) v) (b : Bool)
    (honest : ∀ i ∈ xs, c i < v base i false + v base i true → i ≠ p →
      test (s base i false p) = b) :
    rest c base v xs ≤ rest (spend c p) base (update s v p test b) xs := by
  unfold rest
  induction xs with
  | nil => exact Nat.le_refl 0
  | cons i tail ih =>
    simp only [List.map_cons,List.sum_cons]
    apply Nat.add_le_add _ (ih fun j hj => honest j (by simp [hj]))
    by_cases h : c i < v base i false + v base i true
    · have yes := preserve hide bank.1
        (fun bit => realizable _ (bank.2 bit) (fixedStep ok bit)) base i h b
        (honest i (by simp) h)
      simp [unit,h,yes]
    · simp [unit,h]

-- At an ordinary observer one reply preserves both private volumes
-- and every peer whose lives still exceed its personal stock.
theorem ordinary (hide : Private s) (xs : List I) (common : Axis s q xs)
    (ne : p ≠ q) (bank : Fits (.ask p test next) c)
    (ok : Fixed s (.ask p test next) v) (same : Uniform s base (.ask p test next) v) :
    ∃ b, mass q c base v xs ≤ mass q (spend c p) base (update s v p test b) xs := by
  obtain ⟨z,shared⟩ := common p ne
  let b := test z
  refine ⟨b,?_⟩
  have own (x : Bool) : update s v p test b base q x = v base q x := by
    by_cases live : 0 < v base q x
    · obtain ⟨a,eq⟩ := shared q (.inl rfl) (Ne.symm ne)
      have e := firstBit same q x live a
      cases x
      · simp [update,e,eq,b]
      · rw [← hide a q p (Ne.symm ne)] at e
        simp [update,e,eq,b]
    · simp [update,Nat.eq_zero_of_not_pos live]
  have sum : rest c base v xs ≤ rest (spend c p) base (update s v p test b) xs := by
    apply keep hide xs bank ok
    intro i hi h ip
    obtain ⟨a,eq⟩ := shared i (.inr hi) ip
    exact (exterior hide same i ip h a).trans (congrArg test eq)
  have paid : spend c p q = c q := by simp [spend,Ne.symm ne]
  unfold mass
  rw [paid,own,own]
  exact Nat.add_le_add_left sum _

theorem bound (hide : Private s) (xs : List I) (common : Axis s q xs)
    (nd : xs.Nodup) (out : q ∉ xs)
    (bank : Fits t c) (ok : Fixed s t v) (same : Uniform s base t v) :
    mass q c base v xs ≤ 2^(c q) := by
  induction t generalizing c v with
  | done u b => exact stop u b xs nd out ok
  | ask p test next ih =>
    have child := fun b => ih b (bank.2 b) (fixedStep ok b) (uniformStep same b)
    by_cases eq : p = q
    · subst p
      apply Nat.le_trans (cut hide xs out bank ok)
      have summed := Nat.add_le_add (child false) (child true)
      have hi := bank.1
      have he : c q = (c q-1)+1 := by omega
      simp only [spend,ite_true] at summed
      conv => rhs; rw [he,Nat.pow_succ]
      omega
    obtain ⟨b,keep⟩ := ordinary hide xs common eq bank ok same
    apply Nat.le_trans keep
    have ev : spend c p q = c q := by simp [spend,Ne.symm eq]
    simpa only [ev] using child b

omit [DecidableEq I] in
theorem initial (c : Stock I) (w : W) (f : Nat) (xs : List I) :
    count c f xs ≤ rest c w (fun _ _ _ => f+1) xs := by
  induction xs with
  | nil => exact Nat.le_refl 0
  | cons i a ih =>
    unfold count rest at ih ⊢
    by_cases e : c i = 2*f+1
    · have small : c i < f+1+(f+1) := by omega
      simp only [List.filter_cons,Thin,decide_eq_true e,ite_true,List.length_cons,
        List.map_cons,List.sum_cons,unit,ite_eq_left small]
      omega
    · simp only [List.filter_cons,Thin,decide_eq_true_eq,ite_eq_right e,List.map_cons,
        List.sum_cons]
      omega

theorem reserve (w : W) (hide : Private s) (xs : List I) (common : Axis s q xs)
    (nd : xs.Nodup) (out : q ∉ xs)
    (bank : Fits t c) (ok : Fixed s t (fun _ _ _ => f+1)) (same : Equal s t f) :
    2*ball (c q) (f+1) + count c f xs ≤ 2^(c q) := by
  have u : Uniform s w t (fun _ _ _ => f+1) :=
    fun i x noise e v => same i x noise (Nat.le_of_lt_succ e) w v
  have h := bound hide xs common nd out bank ok u
  have k := initial c w f xs
  simp only [mass] at h
  omega

-- At every receiver, some *other* member is compatible with each
-- external member and each witness on the chosen axes. The center can
-- depend on the receiver. On a cycle use its incoming blocker there.
def Blocked (s : Sensor W I) (D : I → Prop) (line : I → List I) :=
  ∀ p, ∃ m, D m ∧ m ≠ p ∧
    ∀ i, (D i ∨ ∃ q, D q ∧ i ∈ line q) → i ≠ p →
      ∃ w u, s w i false p = s u m false p

def Limited (c : Stock I) (line : I → List I) (f : Nat) (q : I) :=
  count c f (line q) ≤ 2^(c q - (f+1))

-- Follow a common exterior answer. Track only the first private setting
-- of each blocker. Losing it alone already consumes f+1 copies there.
theorem chase (hide : Private s) (D : I → Prop) (line : I → List I)
    (axes : ∀ q, D q → Axis s q (line q) ∧ (line q).Nodup ∧ q ∉ line q)
    (cycle : Blocked s D line) (orig : Stock I)
    (bank : Fits t c) (ok : Fixed s t v) (same : Uniform s base t v)
    (paid : ∀ q, D q → c q + (f+1) ≤ orig q + v base q false)
    (held : ∀ q, D q → count orig f (line q) ≤ rest c base v (line q)) :
    ∃ q, D q ∧ Limited orig line f q := by
  induction t generalizing c v with
  | done name x =>
    obtain ⟨m,dm,ne,_⟩ := cycle name
    have dead : v base m false = 0 := by
      apply Nat.eq_zero_of_not_pos
      intro live
      exact ne (congrArg Prod.fst (ok base m false [] live)).symm
    obtain ⟨ax,nd,out⟩ := axes m dm
    have a := bound hide _ ax nd out bank ok same
    have e := held m dm
    have z := paid m dm
    refine ⟨m,dm,?_⟩
    unfold Limited
    apply Nat.le_trans _ (Nat.pow_le_pow_right (n := 2) (by decide)
      (show c m ≤ orig m - (f+1) by omega))
    unfold mass at a
    omega
  | ask p test next ih =>
    by_cases dead : ∃ q, D q ∧ v base q false = 0
    · obtain ⟨q,dq,h⟩ := dead
      obtain ⟨ax,nd,out⟩ := axes q dq
      have a := bound hide _ ax nd out bank ok same
      have e := held q dq
      have z := paid q dq
      refine ⟨q,dq,?_⟩
      unfold Limited
      apply Nat.le_trans _ (Nat.pow_le_pow_right (n := 2) (by decide)
        (show c q ≤ orig q - (f+1) by omega))
      unfold mass at a
      omega
    have live (q : I) (dq : D q) : 0 < v base q false :=
      Nat.pos_of_ne_zero fun h => dead ⟨q,dq,h⟩
    obtain ⟨m,dm,mp,center⟩ := cycle p
    let bit := test (s base m false p)
    have hm := firstBit same m false (live m dm)
    apply ih bit (bank.2 bit) (fixedStep ok bit) (uniformStep same bit)
    · intro q dq
      have z := paid q dq
      by_cases eq : q = p
      · subst q
        have use := bank.1
        simp only [spend,ite_true,update]
        split <;> omega
      obtain ⟨a,b,h⟩ := center q (.inl dq) eq
      have samebit : test (s base q false p) = bit :=
        (firstBit same q false (live q dq) a).trans ((congrArg test h).trans (hm b).symm)
      simpa [spend,eq,update,samebit] using z
    · intro q dq
      apply Nat.le_trans (held q dq)
      apply keep hide _ bank ok
      intro i hi short ip
      obtain ⟨a,b,h⟩ := center i (.inr ⟨q,dq,hi⟩) ip
      exact (exterior hide same i ip short a).trans ((congrArg test h).trans (hm b).symm)

theorem breakCycle (w : W) (hide : Private s) (D : I → Prop) (line : I → List I)
    (axes : ∀ q, D q → Axis s q (line q) ∧ (line q).Nodup ∧ q ∉ line q)
    (cycle : Blocked s D line)
    (bank : Fits t c) (ok : Fixed s t (fun _ _ _ => f+1)) (same : Equal s t f) :
    ∃ q, D q ∧ Limited c line f q := by
  have u : Uniform s w t (fun _ _ _ => f+1) :=
    fun i x noise e v => same i x noise (Nat.le_of_lt_succ e) w v
  exact chase hide D line axes cycle c bank ok u (fun _ _ => Nat.le_refl _)
    (fun q _ => initial c w f (line q))

-- D ranges over nonempty vertex sets with an internal predecessor
-- at every point. In a finite directed graph these contain a cycle.
def Needs (nodes : List I) (edge : I → I → Prop) (D : I → Prop) :=
  (∃ m, D m) ∧ (∀ m, D m → m ∈ nodes) ∧
    ∀ p, D p → ∃ m, D m ∧ m ≠ p ∧ edge m p

def Hits (nodes : List I) (edge : I → I → Prop) (F : I → Prop) :=
  ∀ D, Needs nodes edge D → ∃ q, D q ∧ F q

def Meet (s : Sensor W I) (p i m : I) := ∃ w u, s w i false p = s u m false p

-- A receiver cannot distinguish two other observers by disjoint
-- supports. A witness on q's axis agrees with every other observer
-- outside q, and agrees at q with an incoming blocker.
def Network (s : Sensor W I) (line : I → List I) (nodes : List I)
    (edge : I → I → Prop) :=
  ∀ p, ∀ m ∈ nodes, m ≠ p → ∀ q ∈ nodes,
    (q ≠ p → Meet s p q m) ∧
    (q ≠ p ∨ edge m p → ∀ i ∈ line q, i ≠ p → Meet s p i m)

omit [DecidableEq I] in
theorem blockedBy {nodes : List I} {edge : I → I → Prop} {line : I → List I}
    {D : I → Prop} (net : Network s line nodes edge) (h : Needs nodes edge D) :
    Blocked s D line := by
  intro p
  obtain ⟨⟨u,hu⟩,inside,pred⟩ := h
  have found : ∃ m, D m ∧ m ≠ p ∧ (D p → edge m p) := by
    by_cases dp : D p
    · obtain ⟨m,dm,ne,e⟩ := pred p dp
      exact ⟨m,dm,ne,fun _ => e⟩
    · exact ⟨u,hu,fun eq => dp (eq ▸ hu),fun d => False.elim (dp d)⟩
  obtain ⟨m,dm,ne,e⟩ := found
  have center := net p m (inside m dm) ne
  refine ⟨m,dm,ne,?_⟩
  intro i hi ip
  rcases hi with di | ⟨q,dq,iq⟩
  · exact (center i (inside i di)).1 ip
  apply (center q (inside q dq)).2 _ i iq ip
  by_cases eq : q = p
  · exact .inr (e (eq ▸ dq))
  · exact .inl eq

-- For a screened receiver, after paying f+1 its capacity at least
-- doubles on each increment of remaining width.
theorem narrow (a h d k f : Nat) (wide : 2*f+1 ≤ a)
    (floor : ∀ j, 2*f+1 ≤ j → j < h → 2^(j-(f+1)) < k)
    (paid : d ≤ 2^(a-(f+1))) (cap : d ≤ k) : h+d ≤ a+k := by
  by_cases lt : a < h
  · have step (i : Nat) : a+i ≤ h →
        d+i ≤ 2^(a+i-(f+1)) ∧ d+i ≤ k := by
      intro limit
      induction i with
      | zero => exact ⟨paid,cap⟩
      | succ i rec =>
        obtain ⟨e,_⟩ := rec (by omega)
        have pos : 0 < 2^(a+i-(f+1)) := Nat.two_pow_pos _
        have small := floor (a+i) (by omega) (by omega)
        rw [show a+i.succ-(f+1) = a+i-(f+1)+1 by omega,Nat.pow_succ]
        omega
    have result := (step (h-a) (by omega)).2
    omega
  · omega

-- r is the number k-1 of disjoint witnesses on this axis.
def Floors (r f b h : Nat) :=
  (∀ j, 2*f+1 ≤ j → j < b → 2^j < 2*ball j (f+1) + r) ∧
  (h = b ∨ ∀ j, 2*f+1 ≤ j → j < h → 2^(j-(f+1)) < r)

theorem axisPrice (w : W) (hide : Private s) (line : I → List I)
    (ax : Axis s q (line q)) (nd : (line q).Nodup) (out : q ∉ line q)
    (b h : Nat) (floor : Floors (line q).length f b h)
    (bank : Fits t c) (ok : Fixed s t (fun _ _ _ => f+1)) (same : Equal s t f) :
    (line q).length * (2*f+1) + b ≤ billOf c (line q) + c q ∧
    (Limited c line f q → (line q).length * (2*f+1) + h ≤ billOf c (line q) + c q) := by
  have good := stable w ok same
  have room := reserve w hide _ ax nd out bank ok same
  have price := accounting w hide bank good (line q)
  rw [show 2*f+2 = 2*f+1+1 by rfl, Nat.mul_succ] at price
  have need := demand hide (realizable _ bank ok) w q (Nat.zero_lt_succ _) (Nat.zero_lt_succ _)
  change f+1+(f+1) ≤ c q + 1 at need
  have cap : count c f (line q) ≤ (line q).length := List.length_filter_le _ _
  have ordinary := Capacity.compare (c q) b _ _ f (by omega) floor.1 room cap
  refine ⟨by omega,?_⟩
  intro low
  rcases floor.2 with eq | small
  · omega
  have limited := narrow (c q) h _ _ f (by omega) small low cap
  omega

-- Each ordinary peer appears once, either in an axis list or in extra.
-- The grouped bill makes the no-double-counting requirement explicit.
def portions (c : Stock I) (line : I → List I) (nodes : List I) :=
  (nodes.map (fun q => billOf c (line q) + c q)).sum

def fee (b h : Stock I) (nodes : List I) (F : I → Prop) [DecidablePred F] :=
  (nodes.map (fun q => if F q then h q else b q)).sum

omit [DecidableEq I] in
theorem total (nodes : List I) (line : I → List I) (b h : Stock I)
    (F : I → Prop) [DecidablePred F]
    (each : ∀ q ∈ nodes, (line q).length * (2*f+1) + (if F q then h q else b q)
      ≤ billOf c (line q) + c q) :
    (nodes.map line).flatten.length * (2*f+1) + fee b h nodes F ≤ portions c line nodes := by
  induction nodes with
  | nil => simp [portions,fee]
  | cons q nodes ih =>
    have one := each q (by simp)
    specialize ih fun i hi => each i (by simp [hi])
    unfold portions fee at *
    simp only [List.map_cons,List.flatten_cons,List.length_append,Nat.add_mul,List.sum_cons]
    omega

theorem lower (w : W) (hide : Private s) (line : I → List I) (nodes extra : List I)
    (edge : I → I → Prop) (net : Network s line nodes edge)
    (axes : ∀ q ∈ nodes, Axis s q (line q) ∧ (line q).Nodup ∧ q ∉ line q)
    (b h : Stock I) (floor : ∀ q ∈ nodes, Floors (line q).length f (b q) (h q))
    (price : Nat) (best : ∀ (F : I → Prop) [DecidablePred F],
      Hits nodes edge F → price ≤ fee b h nodes F)
    (bank : Fits t c) (ok : Fixed s t (fun _ _ _ => f+1)) (same : Equal s t f) :
    ((nodes.map line).flatten.length + extra.length) * (2*f+1) + price ≤
      portions c line nodes + billOf c extra := by
  classical
  have hits : Hits nodes edge (Limited c line f) := by
    intro D need
    exact breakCycle w hide D line (fun q dq => axes q (need.2.1 q dq))
      (blockedBy net need) bank ok same
  have every (q : I) (hq : q ∈ nodes) :
      (line q).length * (2*f+1) + (if Limited c line f q then h q else b q)
        ≤ billOf c (line q) + c q := by
    obtain ⟨ax,nd,out⟩ := axes q hq
    have z := axisPrice w hide line ax nd out _ _ (floor q hq) bank ok same
    split
    · exact z.2 (by assumption)
    · exact z.1
  have group := total nodes line b h _ every
  have opt := best _ hits
  have other := accounting w hide bank (stable w ok same) extra
  rw [show 2*f+2 = 2*f+1+1 by rfl,Nat.mul_succ] at other
  have cap : count c f extra ≤ extra.length := List.length_filter_le _ _
  rw [Nat.add_mul]
  omega

-- Explicit floor certificates for the registered six-letter thresholds.
theorem sixClean : Floors 5 0 3 4 := by
  constructor
  · intro j lo hi
    have choices : j = 1 ∨ j = 2 := by omega
    rcases choices with rfl | rfl <;> decide
  · right
    intro j lo hi
    have choices : j = 1 ∨ j = 2 ∨ j = 3 := by omega
    rcases choices with rfl | rfl | rfl <;> decide

theorem sixFault : Floors 5 1 4 5 := by
  constructor
  · intro j lo hi
    have eq : j = 3 := by omega
    subst j
    decide
  · right
    intro j lo hi
    have choices : j = 3 ∨ j = 4 := by omega
    rcases choices with rfl | rfl <;> decide

theorem sixTwo : Floors 5 2 6 6 := by
  refine ⟨?_,.inl rfl⟩
  intro j lo hi
  have eq : j = 5 := by omega
  subst j
  decide

-- With k even the absent baseline costs no threshold. At positive
-- exponent a power of two cannot be the odd number k-1.
theorem evenFloor (r f b h : Nat) (even : ∃ z, r+1 = 2*z)
    (start : 2*f+2 ≤ b) (ordered : b ≤ h)
    (wide : ∀ j, 2*f+1 ≤ j → j < b → 2^j < 2*ball j (f+1) + (r+1))
    (early : ∀ j, 2*f+2 ≤ j → j < h → 2^(j-(f+1)) < r+1) :
    Floors r f b h := by
  obtain ⟨z,eq⟩ := even
  constructor
  · intro j lo hi
    have k := wide j lo hi
    have e : 2^j = 2^(j-1)*2 := by
      conv => lhs; rw [show j = j-1+1 by omega,Nat.pow_succ]
    omega
  · by_cases same : h = b
    · exact .inl same
    right
    intro j _ hi
    let a := max j b
    have small := early a (by unfold a; omega) (by unfold a; omega)
    have odd : 2^(a-(f+1)) = 2^(a-(f+1)-1)*2 := by
      have pos : 0 < a-(f+1) := by unfold a; omega
      conv => lhs; rw [show a-(f+1) = a-(f+1)-1+1 by omega,Nat.pow_succ]
    have le := Nat.pow_le_pow_right (n := 2) (by decide)
      (show j-(f+1) ≤ a-(f+1) by unfold a; omega)
    omega

-- Local inventory in a private branch. The owner is at distance
-- d and a different target's word is at least f+1 from the owner.
theorem earlyFinish (f d : Nat) (pos : 0 < d) (close : d ≤ f) :
    2*((d-1)+(f-d))+2 ≤ 2*f+1 := by omega

#print axioms keep
#print axioms ordinary
#print axioms bound
#print axioms initial
#print axioms reserve
#print axioms chase
#print axioms breakCycle
#print axioms blockedBy
#print axioms narrow
#print axioms axisPrice
#print axioms total
#print axioms lower
#print axioms sixClean
#print axioms sixFault
#print axioms sixTwo
#print axioms evenFloor
#print axioms earlyFinish
end Grid
