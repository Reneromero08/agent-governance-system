/-
A lag filter K rejects a rule when a past mismatch has age in K.
The very same masks encode possible future rejections and the filters
whose predictive states can be reconstructed from K.
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_memory.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 infer transferable memory from local evidence
BRANCH_STATUS: OPEN
OFF_MOONSHOT: anonymous finite observers on reversible sign panels
-/
import Std
set_option autoImplicit false
namespace Transport

abbrev Mask := Nat → Prop

def blocked (K X : Mask) : Mask := fun t => ∃ i, X i ∧ K (i+t)

def push (X : Mask) (b : Prop) : Mask
  | 0 => b
  | i+1 => X i

def advance (X : Mask) : List Prop → Mask
  | [] => X
  | b :: bs => advance (push X b) bs

def equivalent (K X Y : Mask) : Prop :=
  ∀ bs, blocked K (advance X bs) 0 ↔ blocked K (advance Y bs) 0

def transfers (A B : Mask) : Prop :=
  ∀ X Y, equivalent A X Y → equivalent B X Y

variable (K X Y : Mask)

theorem step (b : Prop) (t : Nat) :
    blocked K (push X b) t ↔ (b ∧ K t) ∨ blocked K X (t+1) := by
  constructor
  · rintro ⟨i, hx, hk⟩
    cases i with
    | zero => exact Or.inl ⟨hx, by simpa using hk⟩
    | succ i =>
      rw [show i+1+t = i+(t+1) by omega] at hk
      exact Or.inr ⟨i, hx, hk⟩
  · rintro (⟨hb,hk⟩ | ⟨i,hx,hk⟩)
    · exact ⟨0,hb,by simpa using hk⟩
    · exact ⟨i+1,hx,by rw [show i+1+t = i+(t+1) by omega]; exact hk⟩

theorem clean_run (n t : Nat) :
    blocked K (advance X (List.replicate n False)) t ↔ blocked K X (n+t) := by
  induction n generalizing X t with
  | zero => simp [advance]
  | succ n ih =>
    rw [List.replicate_succ, advance, ih, step, show n+1+t = n+t+1 by omega]
    simp

theorem propagate (bs : List Prop) (h : blocked K X = blocked K Y) :
    blocked K (advance X bs) = blocked K (advance Y bs) := by
  induction bs generalizing X Y with
  | nil => exact h
  | cons b bs ih =>
    apply ih (push X b) (push Y b)
    funext t
    exact propext (by rw [step, step, h])

theorem predictive : equivalent K X Y ↔ blocked K X = blocked K Y := by
  constructor
  · intro h
    funext n
    have e := h (List.replicate n False)
    rw [clean_run, clean_run, Nat.add_zero] at e
    exact propext e
  · intro h bs
    exact iff_of_eq (congrFun (propagate K X Y bs h) 0)

-- The same operation, with the inputs exchanged, decodes an emulated filter.
theorem exchange (H : Mask) : blocked (blocked K H) X = blocked (blocked K X) H := by
  funext n
  apply propext
  constructor
  · rintro ⟨i,hi,j,hj,h⟩
    exact ⟨j,hj,i,hi,by rw [show i+(j+n) = j+(i+n) by omega]; exact h⟩
  · rintro ⟨j,hj,i,hi,h⟩
    exact ⟨i,hi,j,hj,by rw [show j+(i+n) = i+(j+n) by omega]; exact h⟩

def outside (B : Mask) : Mask := fun i => ¬ B i
def safe (A B : Mask) : Mask := outside (blocked A (outside B))

variable (A B : Mask)

theorem contained (i : Nat) (h : blocked A (safe A B) i) : B i := by
  obtain ⟨t,ht,ha⟩ := h
  exact Classical.byContradiction fun hn => ht ⟨i,hn,by rw [Nat.add_comm]; exact ha⟩

-- A missing age gives explicit histories that no source-only decoder can separate.
theorem obstruction (i : Nat) (hb : B i) (hm : ¬ blocked A (safe A B) i) :
    ∃ U V, equivalent A U V ∧ ¬ blocked B U 0 ∧ blocked B V 0 := by
  refine ⟨outside B, fun j => outside B j ∨ j = i, ?_, ?_, ⟨i,Or.inr rfl,hb⟩⟩
  · apply (predictive _ _ _).mpr
    funext t
    apply propext
    constructor
    · rintro ⟨j,hj,ha⟩
      exact ⟨j,Or.inl hj,ha⟩
    · rintro ⟨j,hj,ha⟩
      rcases hj with h | rfl
      · exact ⟨j,h,ha⟩
      · exact Classical.byContradiction fun hn =>
          hm ⟨t,hn,by rw [Nat.add_comm]; exact ha⟩
  · rintro ⟨j,hj,h⟩
    exact hj h

theorem reconstruction (h : transfers A B) : blocked A (safe A B) = B := by
  funext i
  apply propext
  refine ⟨contained A B i, fun hb => ?_⟩
  apply Classical.byContradiction
  intro hm
  obtain ⟨U,V,same,hu,hv⟩ := obstruction A B i hb hm
  exact hu ((h U V same []).mpr hv)

theorem image_iff : transfers A B ↔ ∃ H, blocked A H = B := by
  constructor
  · exact fun h => ⟨safe A B, reconstruction A B h⟩
  · rintro ⟨H,rfl⟩ U V same
    apply (predictive _ _ _).mpr
    rw [exchange, exchange A V, (predictive _ _ _).mp same]

theorem exact_decoder : transfers A B ↔ ∃ decode : Mask → Mask,
    ∀ X, decode (blocked A X) = blocked B X := by
  constructor
  · intro h
    obtain ⟨H,rfl⟩ := (image_iff A B).mp h
    exact ⟨fun z => blocked z H, fun X => (exchange A X H).symm⟩
  · rintro ⟨decode,he⟩ U V same
    apply (predictive _ _ _).mpr
    rw [← he U, ← he V, (predictive _ _ _).mp same]

-- Independent of filters. Unused source codes may decode to none.
theorem factor {Hist S T : Type} (f : Hist → S) (g : Hist → T) :
    (∀ x y, f x = f y → g x = g y) ↔
      ∃ d : S → Option T, ∀ x, d (f x) = some (g x) := by
  classical
  constructor
  · intro h
    refine ⟨fun s => if hx : ∃ x, f x = s then some (g (Classical.choose hx)) else none, ?_⟩
    intro x
    have hx : ∃ y, f y = f x := ⟨x,rfl⟩
    simpa only [dite_eq_left hx] using congrArg some (h _ x (Classical.choose_spec hx))
  · rintro ⟨d,hd⟩ x y he
    exact Option.some.inj ((hd x).symm.trans ((congrArg d he).trans (hd y)))

theorem no_decoder {Hist S T : Type} (f : Hist → S) (g : Hist → T) (x y : Hist)
    (same : f x = f y) (diff : g x ≠ g y) :
    ¬ ∃ d : S → Option T, ∀ z, d (f z) = some (g z) :=
  fun d => diff ((factor f g).mpr d x y same)

#print axioms step
#print axioms clean_run
#print axioms propagate
#print axioms predictive
#print axioms exchange
#print axioms contained
#print axioms obstruction
#print axioms reconstruction
#print axioms image_iff
#print axioms exact_decoder
#print axioms factor
#print axioms no_decoder

end Transport
