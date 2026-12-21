/-
FRAME: readout
OFF-FRAME: terminal predictions from anonymous one-step processes
CARRIER: catalytic_tape
REPRO: python3 -B briar_proof.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, synthesizing a recurring challenge from surviving models
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software services, no hardware claim
-/
import Std
set_option autoImplicit false
namespace Briar
abbrev State (I : Type) := I → Prop
variable {I : Type}
def sub (a b : State I) := ∀ i, a i → b i
def mono (f : State I → State I) := ∀ x y, sub x y → sub (f x) (f y)
def grows (f : State I → State I) := ∀ x, sub x (f x)
def fits (r : State I → State I → Prop) (f : State I → State I) :=
  ∀ a b, r a b → f a = b
def low (r : State I → State I → Prop) (x : State I) : State I :=
  fun i => x i ∨ ∃ a b, r a b ∧ sub a x ∧ b i
def high (r : State I → State I → Prop) (x : State I) : State I :=
  fun i => ∀ a b, r a b → sub x a → b i
def stop (f : State I → State I) (s t : State I) :=
  sub s t ∧ sub (f t) t ∧ ∀ z, sub s z → sub (f z) z → sub t z

variable (r : State I → State I → Prop) (f g : State I → State I)

theorem sandwich (m : mono f) (e : grows f) (a : fits r f) (x : State I) :
    sub (low r x) (f x) ∧ sub (f x) (high r x) := by
-- BEGIN_PROOF:sandwich
  constructor
  · intro i h
    rcases h with h | ⟨u,v,p,q,b⟩
    · exact e x i h
    · exact m u x q i (by rw [a u v p]; exact b)
  · intro i h u v p q
    rw [← a u v p]
    exact m x u q i h
-- END_PROOF:sandwich

theorem attain (m : mono f) (e : grows f) (a : fits r f) :
    fits r (low r) ∧ fits r (high r) := by
-- BEGIN_PROOF:attain
  constructor
  · intro x y h
    have left := (sandwich r f m e a x).1
    rw [a x y h] at left
    funext i
    exact propext ⟨left i,fun p => Or.inr ⟨x,y,h,fun _ v => v,p⟩⟩
  · intro x y h
    have right := (sandwich r f m e a x).2
    rw [a x y h] at right
    funext i
    exact propext ⟨fun p => p x y h (fun _ v => v),right i⟩
-- END_PROOF:attain

theorem admissible (e : grows f) (a : fits r f) :
    mono (low r) ∧ grows (low r) ∧ mono (high r) ∧ grows (high r) := by
-- BEGIN_PROOF:admissible
  refine ⟨?_,fun _ _ v => Or.inl v,?_,?_⟩
  · intro x y p i h
    rcases h with h | ⟨u,v,b,c,d⟩
    · exact Or.inl (p i h)
    · exact Or.inr ⟨u,v,b,fun j t => p j (c j t),d⟩
  · intro x y p i h u v b c
    exact h u v b (fun j t => c j (p j t))
  · intro x i p u v h q
    rw [← a u v h]
    exact e u i (q i p)
-- END_PROOF:admissible

theorem ordered (s l h : State I) (p : stop f s l) (q : stop g s h)
    (bound : ∀ x, sub (f x) (g x)) : sub l h := by
-- BEGIN_PROOF:ordered
  exact p.2.2 h q.1 (fun i v => q.2.1 i (bound h i v))
-- END_PROOF:ordered

-- The challenge either settles the forecast or pushes its lower endpoint.
theorem challenge (s l x y : State I) (m : mono f) (e : grows f)
    (contains : sub l x) (seed : sub s l) (terminal : stop f s x)
    (reply : f l = y) : (y = l ∧ sub x l) ∨ (sub y x ∧ ¬ sub y l) := by
-- BEGIN_PROOF:challenge
  subst y
  by_cases h : sub (f l) l
  · refine Or.inl ⟨?_,terminal.2.2 l seed h⟩
    funext i
    exact propext ⟨h i,e l i⟩
  · exact Or.inr ⟨fun i v => terminal.2.1 i (m l x contains i v),h⟩
-- END_PROOF:challenge

-- At each fork an adversary keeps the less populated side.
theorem discarded (k kept lost earlier : Nat) (nonempty : 2^k ≤ kept)
    (minority : kept ≤ lost) (ind : 2^k ≤ earlier+1) :
    2^(k+1) ≤ lost+earlier+1 := by
-- BEGIN_PROOF:discarded
  rw [Nat.pow_succ]
  omega
-- END_PROOF:discarded

-- An alternative that traps all trajectories from inside t.
def clip (p : State I → State I) (t x : State I) : State I :=
  fun i => p x i ∧ (sub x t → t i)

def escapes (p : State I → State I) (t x : State I) :=
  sub x t ∧ ¬ sub (p x) t

theorem trap (t : State I) (m : mono f) (e : grows f) :
    mono (clip f t) ∧ grows (clip f t) ∧ sub (clip f t t) t ∧
      ∀ x, ¬ escapes f t x → clip f t x = f x := by
-- BEGIN_PROOF:trap
  refine ⟨?_,?_,?_,?_⟩
  · intro x y p i h
    exact ⟨m x y p i h.1,fun hy => h.2 (fun j v => hy j (p j v))⟩
  · intro x i h
    exact ⟨e x i h,fun p => p i h⟩
  · intro i h
    exact h.2 (fun _ v => v)
  · intro x same
    funext i
    apply propext
    refine ⟨fun v => v.1,fun v => ⟨v,?_⟩⟩
    intro p
    apply Classical.byContradiction
    intro h
    exact same ⟨p,fun q => h (q i v)⟩
-- END_PROOF:trap

theorem disjoint (t u : State I) (m : mono f) (jump : sub (f t) u) :
    ∀ x, escapes f t x → ¬ escapes f u x := by
-- BEGIN_PROOF:disjoint
  intro x a b
  exact b.2 (fun i v => jump i (m x t a.1 i v))
-- END_PROOF:disjoint

def liftAt (p : State I → State I) (z : State I) (j : I) (x : State I) : State I :=
  fun i => p x i ∨ (sub z x ∧ i = j)

theorem unstop (z : State I) (j : I) (absent : ¬ z j) (m : mono f) (e : grows f) :
    mono (liftAt f z j) ∧ grows (liftAt f z j) ∧ ¬ sub (liftAt f z j z) z ∧
      ∀ x, (sub z x → f x j) → liftAt f z j x = f x := by
-- BEGIN_PROOF:unstop
  refine ⟨?_,fun x i h => Or.inl (e x i h),?_,?_⟩
  · intro x y p i h
    rcases h with a | ⟨b,c⟩
    · exact Or.inl (m x y p i a)
    · exact Or.inr ⟨fun k v => p k (b k v),c⟩
  · intro h
    exact absent (h j (Or.inr ⟨fun _ v => v,rfl⟩))
  · intro x same
    funext i
    apply propext
    refine ⟨?_,Or.inl⟩
    rintro (h | ⟨p,rfl⟩)
    · exact h
    · exact same p
-- END_PROOF:unstop

theorem charge {X : Type} (groups : List (X → Prop)) (paid : List X)
    (apart : groups.Pairwise (fun a b => ∀ x, a x → ¬ b x))
    (hit : ∀ a ∈ groups, ∃ x ∈ paid, a x) :
    groups.length ≤ paid.length := by
-- BEGIN_PROOF:charge
  classical
  induction groups generalizing paid with
  | nil => simp
  | cons a rest ih =>
    obtain ⟨x,hx,ax⟩ := hit a (by simp)
    obtain ⟨left,right⟩ := List.pairwise_cons.mp apart
    have lim := ih (paid.erase x) right (by
      intro b hb
      obtain ⟨y,hy,byy⟩ := hit b (by simp [hb])
      have ne : y ≠ x := by
        intro eq
        subst y
        exact left b hb x ax byy
      exact ⟨y,(List.mem_erase_of_ne ne).mpr hy,byy⟩)
    rw [List.length_erase_of_mem hx] at lim
    have pos := List.length_pos_of_mem hx
    simp only [List.length_cons]
    omega
-- END_PROOF:charge

end Briar
#print axioms Briar.sandwich
#print axioms Briar.attain
#print axioms Briar.admissible
#print axioms Briar.ordered
#print axioms Briar.challenge
#print axioms Briar.discarded
#print axioms Briar.trap
#print axioms Briar.disjoint
#print axioms Briar.unstop
#print axioms Briar.charge
