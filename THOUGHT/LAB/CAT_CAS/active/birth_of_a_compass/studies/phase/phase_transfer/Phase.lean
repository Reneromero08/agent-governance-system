/-
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_phase.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 test relative phase updates and transfer of uncertain evidence
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite anonymous readings on the three-action cube
A sign is +1 for a compatible endpoint and -1 otherwise.
Rays are counted in eighths of a turn. A zero amplitude is separate.
-/
import Std
set_option autoImplicit false
namespace Phase

def cap (b : Bool) : Nat := if b then 1 else 0
def sign (b : Bool) : Int := if b then 1 else -1
def gate (b : Bool) := (1 + sign b) / 2
def arity (p : Bool × Bool) := cap p.1 + cap p.2
def norm (p : Bool × Bool) := gate p.1 * gate p.1 + gate p.2 * gate p.2
def angle (p : Bool × Bool) : Option Nat :=
  match p with
  | (false, false) => none
  | (true, false) => some 0
  | (false, true) => some 2
  | (true, true) => some 1

theorem quadrature (p : Bool × Bool) :
    norm p = (arity p : Int) ∧ (angle p = none ↔ arity p = 0) := by
  rcases p with ⟨x,y⟩
  cases x <;> cases y <;> decide

def advance (old increment drift ref : Nat) :=
  (old + increment + drift + 8 - ((drift + ref) % 8)) % 8

theorem relative (old d drift ref : Nat) (anchor : ref % 2 = 0) :
    (advance old d drift ref + old) % 2 = d % 2 := by
  unfold advance
  omega

theorem tick (p : Bool × Bool) (d : Nat) (hit : angle p = some d) :
    arity p = 2 ^ (d % 2) := by
  rcases p with ⟨x,y⟩
  cases x <;> cases y <;> simp [angle] at hit <;> subst d <;> decide

theorem closure (old d : Nat) : (old + 8*d) % 8 = old % 8 := by omega

def tally (xs : List (Nat × Nat)) := (xs.map fun p => (p.1+p.2)%2).sum

theorem generate (xs : List ((Bool × Bool) × Nat × Nat))
    (valid : ∀ p ∈ xs, ∃ d drift ref,
       angle p.1 = some d ∧ ref%2 = 0 ∧ p.2.2 = advance p.2.1 d drift ref) :
    (xs.map fun p => arity p.1).prod = 2 ^ tally (xs.map Prod.snd) := by
  induction xs with
  | nil => simp [tally]
  | cons p xs ih =>
    obtain ⟨d, drift, ref, hit, anchor, next⟩ := valid p (by simp)
    have tail := ih (fun x hx => valid x (by simp [hx]))
    have h : (p.2.1+p.2.2)%2 = d%2 := by
      rw [next, Nat.add_comm]
      exact relative _ _ _ _ anchor
    simp only [tally, List.map_cons, List.sum_cons, List.prod_cons] at *
    rw [tail, tick _ _ hit, h, Nat.pow_add]

-- If two dictionaries match every update on the generators,
-- they transport the entire continuation, for arbitrary state types.
theorem continuation {X Y E F : Type} (map : X → Y) (rename : E → F)
    (a : X → E → X) (b : Y → F → Y)
    (step : ∀ x e, map (a x e) = b (map x) (rename e))
    (xs : List E) (x : X) :
    map (xs.foldl a x) = (xs.map rename).foldl b (map x) := by
  induction xs generalizing x with
  | nil => rfl
  | cons e xs ih => simp only [List.foldl_cons, List.map_cons, ih, step]

theorem oneForecast :
    30257170108044456 > 30009410180931688 ∧
    19494325864557804 < 26702843472505833 := by decide

theorem identicalRays :
    37609645983350 > 34825507073913 ∧ 19873374631850 < 21033093065650 := by decide

theorem width : 2 ^ 23 < 13756791 ∧ 13756791 ≤ 2 ^ 24 := by decide

end Phase
#print axioms Phase.quadrature
#print axioms Phase.relative
#print axioms Phase.tick
#print axioms Phase.closure
#print axioms Phase.generate
#print axioms Phase.continuation
#print axioms Phase.oneForecast
#print axioms Phase.identicalRays
#print axioms Phase.width
