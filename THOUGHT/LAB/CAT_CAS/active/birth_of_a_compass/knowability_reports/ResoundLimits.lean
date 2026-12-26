-- Post-registration arithmetic counterexample. Q is nearest integer off ties.
-- The idealized coefficients have denominator 2^33. No empirical gate scores.
set_option autoImplicit false
namespace ResoundLimits

def q (z : Int) : Int := (z + 4294967296) / 8589934592
def a (x : Int) := q (2147483647*x) + q (2147483647*x)
def b (x : Int) := q (2147483649*x) + q (2147483645*x)

theorem sameLinearSum (x : Int) :
    2147483647*x + 2147483647*x = 2147483649*x + 2147483645*x := by omega

theorem atCalibration (x : Int)
    (h : x = -8589934592 ∨ x = 0 ∨ x = 8589934592) : a x = b x := by
  rcases h with h | h | h <;> subst x <;> decide

theorem near (z k : Int) (lo : k*8589934592 ≤ z+4294967296)
    (hi : z+4294967296 < (k+1)*8589934592) : q z = k := by
  unfold q
  omega

theorem lattice (n : Int) (lo : 0 ≤ n) (hi : n ≤ 524287) :
    a (4*n) = b (4*n) ∧
    a (4*n+1) = b (4*n+1) ∧
    a (4*n+2) + 1 = b (4*n+2) ∧
    a (4*n+3) = b (4*n+3) := by
  unfold a b
  rw [near (2147483647*(4*n)) n (by omega) (by omega)]
  rw [near (2147483649*(4*n)) n (by omega) (by omega)]
  rw [near (2147483645*(4*n)) n (by omega) (by omega)]
  rw [near (2147483647*(4*n+1)) n (by omega) (by omega)]
  rw [near (2147483649*(4*n+1)) n (by omega) (by omega)]
  rw [near (2147483645*(4*n+1)) n (by omega) (by omega)]
  rw [near (2147483647*(4*n+2)) n (by omega) (by omega)]
  rw [near (2147483649*(4*n+2)) (n+1) (by omega) (by omega)]
  rw [near (2147483645*(4*n+2)) n (by omega) (by omega)]
  rw [near (2147483647*(4*n+3)) (n+1) (by omega) (by omega)]
  rw [near (2147483649*(4*n+3)) (n+1) (by omega) (by omega)]
  rw [near (2147483645*(4*n+3)) (n+1) (by omega) (by omega)]
  omega

theorem noFixedReply (predict : Int → Int)
    (onA : predict 2 = a 2) (onB : predict 2 = b 2) : False := by
  have h := (lattice 0 (by decide) (by decide)).2.2.1
  change a 2 + 1 = b 2 at h
  omega

theorem repeated (n : Int) (lo : 0 ≤ n) (hi : n ≤ 524287) :
    12 * a (4*n+2) + 12 = 12 * b (4*n+2) := by
  have h := (lattice n lo hi).2.2.1
  omega

-- The observation must separate every pair that the requested output
-- separates. The reverse direction is existence, without an efficiency bound.
theorem sufficient {X O Y : Type} (read : X → O) (want : X → Y) (fallback : Y) :
    (∃ f : O → Y, ∀ x, f (read x) = want x) ↔
    (∀ x z, read x = read z → want x = want z) := by
  constructor
  · rintro ⟨f, hf⟩ x z h
    exact (hf x).symm.trans ((congrArg f h).trans (hf z))
  · intro h
    classical
    let f := fun o : O =>
      if e : ∃ x, read x = o then want (Classical.choose e) else fallback
    refine ⟨f, ?_⟩
    intro x
    have ex : ∃ z, read z = read x := ⟨x, rfl⟩
    unfold f
    rw [dite_eq_left ex]
    exact h _ _ (Classical.choose_spec ex)

-- Use a fresh input chosen from past replies at every step. Restrict
-- the allowed inputs, never the number or computation of decisions.
def history (ask : List Int → Int) (reply : Int → Int) : Nat → List Int
  | 0 => []
  | n+1 =>
    let prev := history ask reply n
    reply (ask prev) :: prev

theorem noAdaptiveReadout (ask : List Int → Int)
    (allowed : ∀ t, ask t = -8589934592 ∨ ask t = 0 ∨ ask t = 8589934592)
    (n : Nat) (predict : List Int → Int)
    (onA : predict (history ask (fun z => 12 * a z) n) = 12 * a 2)
    (onB : predict (history ask (fun z => 12 * b z) n) = 12 * b 2) : False := by
  have eq : ∀ m, history ask (fun z => 12 * a z) m =
      history ask (fun z => 12 * b z) m := by
    intro m
    induction m with
    | zero => rfl
    | succ m ih =>
      simp only [history, ih]
      rw [atCalibration _ (allowed _)]
  rw [eq n] at onA
  have h := repeated 0 (by decide) (by decide)
  change 12 * a 2 + 12 = 12 * b 2 at h
  omega

end ResoundLimits
