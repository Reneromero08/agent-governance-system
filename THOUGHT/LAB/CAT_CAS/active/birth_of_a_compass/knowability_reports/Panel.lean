/-
FRAME: readout
OFF-FRAME: target-blind Boolean calibration and a withheld response
CARRIER: catalytic_tape
REPRO: python3 -B panel_proof.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, necessity of feedback before the next job
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software service, no hardware claim
-/
import Std
set_option autoImplicit false
namespace Panel
variable {I W M : Type}

def compatible (p job : I → Prop) := ∃ i, p i ∧ job i

-- The alternative completion of the separating job has a singleton support.
theorem probe (p : I → Prop) (i : I) :
    compatible p (fun j => j = i) ↔ p i := by
-- BEGIN_PROOF:probe
  constructor
  · rintro ⟨j,h,rfl⟩
    exact h
  · exact fun h => ⟨i,h,rfl⟩
-- END_PROOF:probe

theorem sufficient (p q : I → Prop) :
    (∀ job, compatible p job ↔ compatible q job) ↔ (∀ i, p i ↔ q i) := by
-- BEGIN_PROOF:sufficient
  constructor
  · intro all i
    exact (probe p i).symm.trans ((all (fun j => j = i)).trans (probe q i))
  · intro same job
    constructor
    · rintro ⟨i,h,g⟩
      exact ⟨i,(same i).mp h,g⟩
    · rintro ⟨i,h,g⟩
      exact ⟨i,(same i).mpr h,g⟩
-- END_PROOF:sufficient

theorem memory (valid : W → I → Prop) (send : W → M) (answer : M → I → Prop)
    (exactJob : ∀ w i, answer (send w) i ↔ compatible (valid w) (fun j => j = i))
    (u v : W) (same : send u = send v) : ∀ i, valid u i ↔ valid v i := by
-- BEGIN_PROOF:memory
  intro i
  have a := (exactJob u i).trans (probe (valid u) i)
  rw [same] at a
  exact a.symm.trans ((exactJob v i).trans (probe (valid v) i))
-- END_PROOF:memory

-- A pair is dispensable only after its status agrees across all completions.
theorem stop (possible : W → Prop) (valid : W → I → Prop) :
    (∀ u v, possible u → possible v → ∀ i, valid u i ↔ valid v i) ↔
      ¬ ∃ i u v, possible u ∧ possible v ∧ valid u i ∧ ¬ valid v i := by
-- BEGIN_PROOF:stop
  constructor
  · rintro all ⟨i,u,v,hu,hv,yes,no⟩
    exact no ((all u v hu hv i).mp yes)
  · intro none u v hu hv i
    constructor
    · intro h
      exact Classical.byContradiction (fun missing => none ⟨i,u,v,hu,hv,h,missing⟩)
    · intro h
      exact Classical.byContradiction (fun missing => none ⟨i,v,u,hv,hu,h,missing⟩)
-- END_PROOF:stop

-- Zero pairs: a distance-two diagonal can only have its own label.
-- Its two side vertices have distance one and must remain outside.
theorem isolated (zero : W → Prop) (cut : I → Prop)
    (face : I → W → W → W → W → Prop)
    (anchor : ∀ i, cut i → ∃ x y a b, face i x y a b ∧ zero x ∧ zero y)
    (apart : ∀ i x y a b, face i x y a b → zero x → zero y → cut i)
    (clear : ∀ i x y a b, face i x y a b → zero x → ¬ zero a ∧ ¬ zero b)
    (i : I) :
    (∃ x y a b, face i x y a b ∧ zero x ∧ zero y ∧ ¬ zero a ∧ ¬ zero b) ↔ cut i := by
-- BEGIN_PROOF:isolated
  constructor
  · rintro ⟨x,y,a,b,f,h,k,_⟩
    exact apart i x y a b f h k
  · intro c
    obtain ⟨x,y,a,b,f,h,k⟩ := anchor i c
    exact ⟨x,y,a,b,f,h,k,clear i x y a b f h⟩
-- END_PROOF:isolated

end Panel
#print axioms Panel.probe
#print axioms Panel.sufficient
#print axioms Panel.memory
#print axioms Panel.stop
#print axioms Panel.isolated
