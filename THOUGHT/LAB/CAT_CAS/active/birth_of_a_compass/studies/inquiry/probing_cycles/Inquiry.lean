/-
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B proof.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 choose reliable questions from observed comparisons to recover a wiring-independent controller
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synthetic binary hierarchies with local frequency lists and reliable calibration
OFF-FRAME: resolves the addressed private setting

proof.py loads the four pinned prior sources first. All graph and
sensor hypotheses are explicit. No probability law enters these claims.
-/
set_option autoImplicit false
namespace Inquiry
open Action Wiring Inventory Cycles

variable {W I : Type} [DecidableEq I]
variable {s : Sensor W I} {a r : List I} {q : I → I} {c : Stock I}
variable {g h : I → I → Prop} {D T : I → Prop} {ask : I → Nat → Bool}

-- A sink in h might have paid positive answers for every other
-- survivor. In that case every other survivor has a definite no on it.
omit [DecidableEq I] in
theorem usable (orient : NoDigon g D)
    (sub : ∀ i j, h i j → g i j) (dag : Acyclic h D)
    (inside : ∀ i, T i → D i) (many : Plural T) :
    ∃ i, T i ∧ (∀ j, T j → ¬ h i j) ∧ ∃ j, T j ∧ i ≠ j ∧ ¬ g i j := by
  classical
  obtain ⟨u,hu,v,hv,ne⟩ := many
  obtain ⟨x,hx,sink⟩ := dag T inside ⟨u,hu⟩
  by_cases win : ∃ j, T j ∧ x ≠ j ∧ ¬ g x j
  · exact ⟨x,hx,sink,win⟩
  have all (j : I) (hj : T j) (diff : j ≠ x) : ¬ g j x := by
    apply orient x (inside x hx) j (inside j hj) (Ne.symm diff)
    exact Classical.byContradiction fun e => win ⟨j,hj,Ne.symm diff,e⟩
  have more : ∃ j, T j ∧ j ≠ x := by
    by_cases eq : u = x
    · subst u
      exact ⟨v,hv,Ne.symm ne⟩
    · exact ⟨u,hu,eq⟩
  obtain ⟨y,⟨hy,diff⟩,sink2⟩ :=
    dag (fun j => T j ∧ j ≠ x) (fun j hj => inside j hj.1) more
  have no := all y hy diff
  refine ⟨y,hy,?_,x,hx,diff,no⟩
  intro j hj edge
  by_cases eq : j = x
  · subst j
    exact no (sub _ _ edge)
  · exact sink2 j ⟨hj,eq⟩ edge

-- After calibrating, a known positive answer may route MORE than the
-- diagonal family to yes. Only unresolved cells are edges of h.
structure Readings (s : Sensor W I) (a : List I) (q : I → I) (g h : I → I → Prop)
    (ask : I → Nat → Bool) : Prop extends Side a q g where
  orient : NoDigon g (fun i => i ∈ a)
  sub : ∀ i j, h i j → g i j
  positive : ∀ i ∈ a, ∀ w x, ask i (s w i x (q i)) = true
  negative : ∀ i ∈ a, ∀ j ∈ a, i ≠ j → ¬ g i j → ∀ w x, ask i (s w j x (q i)) = false
  resolved : ∀ i ∈ a, ∀ j ∈ a, ¬ h i j → ∀ w x v y,
    ask i (s w j x (q i)) = ask i (s v j y (q i))

theorem reduce (base : W) (localFacts : Local s)
    (facts : Readings s a q g h ask) (dag : Acyclic h (fun i => i ∈ a))
    (fuel : Nat) (roster : List I) (budget : roster.length ≤ fuel)
    (live : ∃ i, T i) (within : ∀ i, T i → i ∈ roster)
    (inside : ∀ i, T i → i ∈ a) (own : ∀ i, T i → 0 < c i)
    (free : ∀ i, T i → ∀ j, T j → i ≠ j → ¬ g i j → 0 < c (q i)) :
    Solves s true T c := by
  classical
  induction fuel generalizing T roster c with
  | zero =>
    obtain ⟨i,hi⟩ := live
    have pos := List.length_pos_of_mem (within i hi)
    omega
  | succ k ih =>
    by_cases many : Plural T
    · obtain ⟨i,hi,sink,j,hj,ne,no⟩ := usable facts.orient facts.sub dag inside many
      have im := inside i hi
      let answer := fun l => ask i (s base l false (q i))
      have stable (l : I) (hl : T l) (x : Bool) (w : W) :
          answer l = ask i (s w l x (q i)) :=
        facts.resolved i im l (inside l hl) (sink l hl) base false w x
      have yes : answer i = true := facts.positive i im base false
      have neg : answer j = false := facts.negative i im j (inside j hj) ne no base false
      apply branch (q i) (ask i) (fun b l => T l ∧ answer l = b) (free i hi j hj ne no)
      · exact fun l hl x w => ⟨hl,stable l hl x w⟩
      · exact fun _ l hl x v w => (stable l hl x v).symm.trans (stable l hl x w)
      · intro b
        let lost := if b then j else i
        have lm : lost ∈ roster := by
          cases b
          · exact within i hi
          · exact within j hj
        have smaller : (roster.erase lost).length ≤ k := by
          rw [List.length_erase_of_mem lm]
          omega
        apply ih (roster.erase lost) smaller
        · cases b
          · exact ⟨j,hj,neg⟩
          · exact ⟨i,hi,yes⟩
        · intro u hu
          have diff : u ≠ lost := by
            intro e
            have eq := hu.2
            rw [e] at eq
            cases b <;> simp [lost, yes, neg] at eq
          exact (List.mem_erase_of_ne diff).mpr (within u hu.1)
        · exact fun l hl => inside l hl.1
        · intro l hl
          have diff := Ne.symm (facts.different i im l (inside l hl.1))
          simpa [spend, diff] using own l hl.1
        · intro u hu v hv diff miss
          have unused : q u ≠ q i := by
            intro e
            have eq := facts.separate u (inside u hu.1) i im e
            subst u
            have out : answer v = false :=
              facts.negative i im v (inside v hv.1) diff miss base false
            have collision := hu.2.trans hv.2.symm
            simp [yes, out] at collision
          simpa [spend, unused] using free u hu.1 v hv.1 diff miss
    · obtain ⟨i,hi⟩ := live
      apply single localFacts i _ (own i hi)
      intro j hj
      exact Classical.byContradiction fun ne => many ⟨j,hj,i,hi,ne⟩

theorem deploy (base : W) (localFacts : Local s) (facts : Readings s a q g h ask)
    (dag : Acyclic h (fun i => i ∈ a)) (live : ∃ i, i ∈ a)
    (unique : r.Nodup) (full : ∀ i, i ∈ r) (f : Nat) :
    ∃ t, Fits t (fun i => price a i + 2*f) ∧ Goal s t f true := by
  classical
  let extras := r.filter (fun i => decide (i ∉ a))
  have distinct : extras.Nodup := List.filter_sublist.nodup unique
  have rest (i : I) : i ∈ extras ↔ i ∉ a := by simp [extras, full i]
  have paid (i : I) : 0 < price a i := by unfold price; split <;> decide
  have spare (i : I) (hi : i ∈ extras) : 1 < price a i := by simp [price,(rest i).mp hi]
  have fallback (d : Stock I) (positive : ∀ i, 0 < d i) :
      Solves s true (fun i => i ∈ a) d :=
    reduce base localFacts facts dag a.length a (Nat.le_refl _)
      live (fun _ m => m) (fun _ m => m) (fun i _ => positive i)
      (fun i _ _ _ _ _ => positive (q i))
  obtain ⟨t,fits,ok⟩ := screen localFacts extras distinct
    (fun i => (rest i).mp) paid spare fallback
  have all (i : I) : i ∈ a ∨ i ∈ extras := by rw [rest]; exact Classical.em (i ∈ a)
  have zero : Goal s t 0 true :=
    exactZero ⟨fun i _ => ok.1 i (all i), fun e i _ => ok.2 e i (all i)⟩
  exact protect localFacts unique full fits zero f

-- Every question is one predicate on the three categories 2, 8 and
-- pooled other. The path records the actual ordered cells purchased.
abbrev Cell (a : List I) := { e : I × I // e.1 ∈ a ∧ e.2 ∈ a }

inductive Policy (a : List I)
  | stop (t : Plan I)
  | query (e : Cell a) (test : Nat → Bool) (next : Bool → Policy a)

def trace (value : Cell a → Nat) : Policy a → List Bool × Plan I
  | .stop t => ([], t)
  | .query e test next =>
    let b := test (value e)
    let tail := trace value (next b)
    (b :: tail.1, tail.2)

def path (value : Cell a → Nat) : Policy a → List (Cell a)
  | .stop _ => []
  | .query e test next => e :: path value (next (test (value e)))

omit [DecidableEq I] in
theorem follows (u : Policy a) (x y : Cell a → Nat)
    (same : ∀ e ∈ path x u, y e = x e) : trace y u = trace x u := by
  induction u with
  | stop _ => rfl
  | query e test next ih =>
    have current := same e (by simp [path])
    have rest := ih (test (x e)) (fun z m => same z (List.mem_cons_of_mem e m))
    simp only [trace, current, rest]

omit [DecidableEq I] in
theorem charges (u : Policy a) (x : Cell a → Nat) :
    (path x u).length = (trace x u).1.length := by
  induction u with
  | stop _ => rfl
  | query e test next ih => simp [path,trace,ih]

def symbol (v : Nat) := if v = 2 then 2 else if v = 4 then 4 else 0
def observation (s : Sensor W I) (q : I → I) (w : W) (e : Cell a) :=
  symbol (s w e.val.2 false (q e.val.1))
def hard (e : Cell a) : Nat := if e.val.1 = e.val.2 then 4 else 0

def residual (g : I → I → Prop) (log : List (Cell a)) (i j : I) :=
  g i j ∧ (i,j) ∉ log.map Subtype.val ∧
  ((i,i) ∉ log.map Subtype.val ∨ (j,j) ∉ log.map Subtype.val)

def possible (s : Sensor W I) (q : I → I) (log : List (Cell a)) (w : W) :=
  ∀ e ∈ log, observation s q w e = hard e

def restrict (s : Sensor W I) (P : W → Prop) : Sensor {w // P w} I := fun w => s w.val

-- Nonemptiness and overlap are physical input obligations. Only a
-- cyclic residual needs an overlap certificate.
structure Realizes (s : Sensor W I) (a : List I) (q : I → I) (g : I → I → Prop) : Prop where
  existsWorld : ∀ log : List (Cell a), ∃ w, possible s q log w
  witnesses : ∀ log : List (Cell a),
    ¬ Acyclic (residual g log) (fun i => i ∈ a) →
    Witness (restrict s (possible s q log)) a q (residual g log)

-- A successful controller must work on every nonempty collection
-- of wirings that reach the same calibration transcript and endpoint.
def Certified (s : Sensor W I) (q : I → I) (f : Nat) (u : Policy a) :=
  ∀ (P : W → Prop) (out : List Bool × Plan I), (∃ w, P w) →
    (∀ w, P w → trace (observation s q w) u = out) →
    Fits out.2 (fun i => price a i + 2*f) ∧ Goal (restrict s P) out.2 f true

theorem adversary (priv : Private s) (real : Realizes s a q g)
    {f : Nat} (u : Policy a) (good : Certified s q f u) :
    Acyclic (residual g (path hard u)) (fun i => i ∈ a) := by
  classical
  let log := path hard u
  let P := possible s q log
  obtain ⟨w,hw⟩ := real.existsWorld log
  obtain ⟨fits,ok⟩ := good P (trace hard u) ⟨w,hw⟩ (fun z hz => follows u _ _ hz)
  apply Classical.byContradiction
  intro bad
  have cert := real.witnesses log bad
  have privateRows : Private (restrict s P) := fun z => priv z.val
  have keep := necessary ⟨w,hw⟩ privateRows cert fits ok
  apply bad
  apply (hidden cert.irreflexive).mp
  intro T inside many
  apply keep T _ many
  intro i hi
  have mem := inside i hi
  exact List.mem_filter.mpr ⟨mem,by simp [Thin,price,mem,Nat.add_comm]⟩

theorem paidPath (priv : Private s) (real : Realizes s a q g)
    {f b : Nat} (u : Policy a) (good : Certified s q f u)
    (budget : ∀ w, (trace (observation s q w) u).1.length ≤ b) :
    ∃ log : List (Cell a), log.length ≤ b ∧ Acyclic (residual g log) (fun i => i ∈ a) := by
  refine ⟨path hard u, ?_, adversary priv real u good⟩
  obtain ⟨w,hw⟩ := real.existsWorld (path hard u)
  rw [charges, ← follows u hard (observation s q w) hw]
  exact budget w

def entry (s : Sensor W I) (q : I → I) (i j : I) (w : W) :=
  symbol (s w j false (q i))

-- Frequency 2 has a unique sibling. Two pairs across opposite halves
-- of an octet cannot also point in parallel without a reciprocal edge.
structure Tree (s : Sensor W I) (a : List I) (q : I → I) (g : I → I → Prop)
    : Prop extends Side a q g where
  orient : NoDigon g (fun i => i ∈ a)
  positive : ∀ i ∈ a, ∀ w, entry s q i i w = 2 ∨ entry s q i i w = 4
  absent : ∀ i ∈ a, ∀ j ∈ a, i ≠ j → ¬ g i j → ∀ w, entry s q i j w = 0
  sibling : ∀ i ∈ a, ∀ j ∈ a, i ≠ j → ∀ w, entry s q i i w = 2 → entry s q i j w ≠ 2
  opposite : ∀ i ∈ a, ∀ j ∈ a, i ≠ j → ∀ w,
    entry s q i i w = 4 → entry s q j j w = 4 → entry s q i j w ≠ 4

def marked (log : List (Cell a)) (i : I) := decide ((i,i) ∈ log.map Subtype.val)

def buy (log : List (Cell a)) (e : Cell a) (v : Nat) :=
  if marked log e.val.1 then v == 4 else Y v

def selector (s : Sensor W I) (base : W) (q : I → I) (log : List (Cell a)) (i : I) (v : Nat) :=
  if marked log i then symbol v == entry s q i i base else Y (symbol v)

def Agreed (s : Sensor W I) (q : I → I) (log : List (Cell a)) :=
  ∀ e ∈ log, ∀ v w,
    buy log e (observation s q v e) = buy log e (observation s q w e)

theorem paid {log : List (Cell a)} (agree : Agreed s q log) {i j : I}
    (mem : (i,j) ∈ log.map Subtype.val) (v w : W) :
    (if marked log i then entry s q i j v == 4 else Y (entry s q i j v)) =
    (if marked log i then entry s q i j w == 4 else Y (entry s q i j w)) := by
  obtain ⟨e,he,eq⟩ := List.mem_map.mp mem
  have ok := agree e he v w
  simp only [buy,observation,eq]
    at ok
  exact ok

theorem diagonal (facts : Tree s a q g) {log : List (Cell a)} (agree : Agreed s q log)
    (i : I) (hi : i ∈ a) (yes : marked log i = true) (v w : W) :
    entry s q i i v = entry s q i i w := by
  have bit := paid agree (i := i) (j := i) (of_decide_eq_true yes) v w
  rw [yes] at bit
  rcases facts.positive i hi v with e | e <;>
    rcases facts.positive i hi w with f | f <;> simp [e,f] at bit ⊢

omit [DecidableEq I] in
theorem unchanged (priv : Private s) (shape : Side a q g)
    (i : I) (hi : i ∈ a) (j : I) (hj : j ∈ a) (w : W) (x : Bool) :
    symbol (s w j x (q i)) = entry s q i j w := by
  cases x
  · rfl
  · rw [← priv w j (q i) (Ne.symm (shape.different i hi j hj))]
    rfl

def short (s : Sensor W I) (q : I → I) (log : List (Cell a)) (base : W) (i : I) :=
  marked log i = true ∧ entry s q i i base = 2

def after (g : I → I → Prop) (log : List (Cell a)) (z : I → Prop) (i j : I) :=
  g i j ∧ ¬ z i ∧ (z j ∨ residual g log i j)

omit [DecidableEq I] in
theorem stillAcyclic {log : List (Cell a)}
    (dag : Acyclic (residual g log) D) (z : I → Prop) :
    Acyclic (after g log z) D := by
  classical
  intro T inside live
  by_cases quick : ∃ i, T i ∧ z i
  · obtain ⟨i,hi,yes⟩ := quick
    exact ⟨i,hi,fun _ _ edge => edge.2.1 yes⟩
  · obtain ⟨i,hi,sink⟩ := dag T inside live
    exact ⟨i,hi,fun j hj edge =>
      Or.elim edge.2.2 (fun yes => quick ⟨j,hj,yes⟩) (sink j hj)⟩

theorem infer (base : W) (priv : Private s) (facts : Tree s a q g)
    {log : List (Cell a)} (agree : Agreed s q log) :
    Readings s a q g (after g log (short s q log base)) (selector s base q log) := by
  refine ⟨facts.toSide, facts.orient, fun _ _ e => e.1, ?_, ?_, ?_⟩
  · intro i hi w x
    unfold selector
    rw [unchanged priv facts.toSide i hi i hi]
    split
    · rename_i yes
      simp [diagonal facts agree i hi yes w base]
    · rcases facts.positive i hi w with e | e <;> simp [Y,e]
  · intro i hi j hj ne edge w x
    unfold selector
    rw [unchanged priv facts.toSide i hi j hj, facts.absent i hi j hj ne edge]
    rcases facts.positive i hi base with e | e <;> simp [Y,e]
  · intro i hi j hj absent w x v y
    unfold selector
    rw [unchanged priv facts.toSide i hi j hj, unchanged priv facts.toSide i hi j hj]
    by_cases eq : i = j
    · subst j
      by_cases mark : marked log i = true
      · rw [diagonal facts agree i hi mark w v]
      · rcases facts.positive i hi w with e | e <;>
          rcases facts.positive i hi v with f | f <;> simp [Y,e,f,mark]
    by_cases edge : g i j
    · by_cases mark : marked log i = true
      · have dw := diagonal facts agree i hi mark w base
        have dv := diagonal facts agree i hi mark v base
        rcases facts.positive i hi base with e | e
        · apply Bool.eq_iff_iff.mpr
          simp [mark,e,facts.sibling i hi j hj eq w (dw.trans e),
                facts.sibling i hi j hj eq v (dv.trans e)]
        · have notShort : ¬ short s q log base i := by simp [short,e]
          have missing : ¬residual g log i j := fun h => absent ⟨edge,notShort,Or.inr h⟩
          by_cases asked : (i,j) ∈ log.map Subtype.val
          · simpa [mark,e] using paid agree asked w v
          · have other : marked log j = true := by
              apply decide_eq_true
              exact Classical.byContradiction fun unpaid =>
                missing ⟨edge,asked,Or.inr unpaid⟩
            have jw := diagonal facts agree j hj other w base
            have jv := diagonal facts agree j hj other v base
            rcases facts.positive j hj base with z | z
            · exact False.elim (absent ⟨edge,notShort,Or.inl ⟨other,z⟩⟩)
            · apply Bool.eq_iff_iff.mpr
              simp [mark,e,facts.opposite i hi j hj eq w (dw.trans e) (jw.trans z),
                    facts.opposite i hi j hj eq v (dv.trans e) (jv.trans z)]
      · have asked : (i,j) ∈ log.map Subtype.val := by
          have unpaid : (i,i) ∉ log.map Subtype.val := fun hi => mark (decide_eq_true hi)
          have notShort : ¬ short s q log base i := fun e => mark e.1
          exact Classical.byContradiction fun m =>
            absent ⟨edge,notShort,Or.inr ⟨edge,m,Or.inl unpaid⟩⟩
        simpa [mark] using paid agree asked w v
    · rw [facts.absent i hi j hj eq edge w, facts.absent i hi j hj eq edge v]

-- Run a fixed list, preserving every reply. The continuation depends
-- on the answers, while the purchased questions do not.
def issue (log : List (Cell a)) : List (Cell a) → (List Bool → Plan I) → Policy a
  | [], finish => .stop (finish [])
  | e :: es, finish => .query e (buy log e)
    (fun b => issue log es (fun tail => finish (b :: tail)))

def answers (log : List (Cell a)) (z : Cell a → Nat) (e : Cell a) := buy log e (z e)

theorem delivered (log es : List (Cell a)) (finish : List Bool → Plan I) (z : Cell a → Nat) :
    trace z (issue log es finish) =
      (es.map (answers log z), finish (es.map (answers log z))) := by
  induction es generalizing finish with
  | nil => rfl
  | cons e es ih =>
    simp only [issue,trace,ih,List.map_cons]
    rfl

def record (s : Sensor W I) (q : I → I) (log : List (Cell a)) (w : W) :=
  log.map (answers log (observation s q w))

theorem displayed {P : W → Prop} {log : List (Cell a)} {bs : List Bool}
    (same : ∀ w, P w → record s q log w = bs) :
    Agreed (restrict s P) q log := by
  intro e he v w
  have eq : log.map (answers log (observation s q v.val)) =
      log.map (answers log (observation s q w.val)) :=
    (same _ v.property).trans (same _ w.property).symm
  exact List.map_eq_map_iff.mp eq e he

omit [DecidableEq I] in
theorem smaller {P Q : W → Prop} {f : Nat} {t : Plan I} (sub : ∀ w, P w → Q w)
    (ok : Goal (restrict s Q) t f true) : Goal (restrict s P) t f true := by
  let extend := fun v : {w // P w} => (⟨v.val,sub _ v.property⟩ : {w // Q w})
  exact ⟨fun z i x noise hn => ok.1 (fun k p => extend (z k p)) i x noise hn,
    fun quiet i x noise hn v w => ok.2 quiet i x noise hn (extend v) (extend w)⟩

omit [DecidableEq I] in
theorem limitTree (facts : Tree s a q g) (P : W → Prop) :
    Tree (restrict s P) a q g := by
  exact ⟨facts.toSide, facts.orient, fun i hi w => facts.positive i hi w.val,
    fun i hi j hj ne miss w => facts.absent i hi j hj ne miss w.val,
    fun i hi j hj ne w => facts.sibling i hi j hj ne w.val,
    fun i hi j hj ne w => facts.opposite i hi j hj ne w.val⟩

theorem purchase (priv : Private s) (localFacts : Local s) (facts : Tree s a q g)
    (live : ∃ i, i ∈ a) (unique : r.Nodup) (full : ∀ i, i ∈ r) (f : Nat)
    (log : List (Cell a)) (dag : Acyclic (residual g log) (fun i => i ∈ a)) :
    ∃ finish, Certified s q f (issue log log finish) := by
  classical
  let bucket := fun bs w => record s q log w = bs
  have each (bs : List Bool) : ∃ t : Plan I, (∃ w, bucket bs w) →
      Fits t (fun i => price a i + 2*f) ∧ Goal (restrict s (bucket bs)) t f true := by
    by_cases ok : ∃ w, bucket bs w
    · obtain ⟨w,hw⟩ := ok
      let z : {w // bucket bs w} := ⟨w,hw⟩
      have agree : Agreed (restrict s (bucket bs)) q log :=
        displayed (bs := bs) (fun _ eq => eq)
      have hp : Private (restrict s (bucket bs)) := fun v => priv v.val
      have loc : Local (restrict s (bucket bs)) :=
        ⟨fun v => localFacts.member v.val, fun v => localFacts.secret v.val⟩
      have info := infer z hp (limitTree facts _) agree
      obtain ⟨t,out⟩ := deploy z loc info (stillAcyclic dag _) live unique full f
      exact ⟨t,fun _ => out⟩
    · obtain ⟨i,_⟩ := live
      exact ⟨.done i false,fun e => False.elim (ok e)⟩
  let finish := fun bs => Classical.choose (each bs)
  refine ⟨finish,?_⟩
  intro P out present all
  have whole (w : W) (hw : P w) : (record s q log w, finish (record s q log w)) = out :=
    (delivered log log finish (observation s q w)).symm.trans (all w hw)
  have sub (w : W) (hw : P w) : bucket out.1 w := congrArg Prod.fst (whole w hw)
  obtain ⟨w,hw⟩ := present
  have eq : finish out.1 = out.2 := by
    have outw : finish (record s q log w) = out.2 := congrArg Prod.snd (whole w hw)
    have he : record s q log w = out.1 := sub w hw
    rwa [he] at outw
  obtain ⟨bank,ok⟩ := Classical.choose_spec (each out.1) ⟨w,sub w hw⟩
  rw [← eq]
  exact ⟨bank,smaller sub ok⟩

theorem minimax (priv : Private s) (localFacts : Local s) (facts : Tree s a q g)
    (real : Realizes s a q g) (live : ∃ i, i ∈ a)
    (unique : r.Nodup) (full : ∀ i, i ∈ r) (f b : Nat) :
    (∃ u : Policy a, Certified s q f u ∧ ∀ w, (trace (observation s q w) u).1.length ≤ b) ↔
    (∃ log : List (Cell a), log.length ≤ b ∧ Acyclic (residual g log) (fun i => i ∈ a)) := by
  constructor
  · rintro ⟨u,good,budget⟩
    exact paidPath priv real u good budget
  · rintro ⟨log,small,dag⟩
    obtain ⟨finish,valid⟩ := purchase priv localFacts facts live unique full f log dag
    refine ⟨issue log log finish, valid, ?_⟩
    intro w
    simpa only [delivered,List.length_map] using small

#print axioms usable
#print axioms reduce
#print axioms deploy
#print axioms follows
#print axioms charges
#print axioms adversary
#print axioms paidPath
#print axioms paid
#print axioms diagonal
#print axioms unchanged
#print axioms stillAcyclic
#print axioms infer
#print axioms delivered
#print axioms displayed
#print axioms smaller
#print axioms limitTree
#print axioms purchase
#print axioms minimax
end Inquiry
