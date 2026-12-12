/-
Finite properties of the retention table selected on training observations.
FRAME: calibration
CARRIER: catalytic_tape
REPRO: lean Retention.lean
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 learning when to retire evidence about exception locations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
-/
import Std
set_option autoImplicit false

namespace Retention

-- Both evidence coordinates use this recurrence, with rate k/16.
-- The numerator represents old/z before the update.
def step (old z k fresh : Int) := k * old + 16*z*fresh

theorem scale_step (old z k fresh : Int) :
    step old z k fresh - 16*z*fresh = k * old := by
  unfold step
  omega

-- a is the positive common loss scale. The selected top two bins coincide.
def rate (a g : Int) : Int := if 4*g < -a then 0 else if g < 0 then 12 else 16

theorem severe (a g : Int) (h : 4*g < -a) : rate a g = 0 := by
  simp [rate, h]

theorem small_loss (a g : Int) (lo : -a <= 4*g) (hi : g < 0) :
    rate a g = 12 := by
  simp [rate, Int.not_lt.mpr lo, hi]

theorem keep (a g : Int) (ha : 0 < a) (h : 0 <= g) : rate a g = 16 := by
  have h1 : Not (4*g < -a) := by omega
  simp [rate, h1, Int.not_lt.mpr h]

-- Cross multiplication removes the two histories' possibly different scales.
theorem reset (a g x y z t fresh : Int) (h : 4*g < -a) :
    step x z (rate a g) fresh * t = step y t (rate a g) fresh * z := by
-- BEGIN_PROOF:reset
  rw [severe a g h]
  unfold step
  grind
-- END_PROOF:reset

-- After reset the unrounded weight is (g + v + ridge)/(2*(v + ridge)).
theorem below_half (a g v ridge : Int) (h : 4*g < -a) (ha : 0 < a) :
    2*(g + v + ridge) < 2*(v + ridge) := by omega

theorem zero_weight (a g v ridge : Int) (hv : 4*v <= a)
    (hr : 16*ridge = a) (hg : 16*g <= -5*a) : g + v + ridge <= 0 := by omega

-- While the observed gains stay nonnegative, all old evidence is retained.
def addGains (a initial : Int) (xs : List Int) : Int :=
  xs.foldl (fun old g => (rate a g * old) / 16 + g) initial

theorem rebuild (a debt : Int) (gains : List Int) (ha : 0 < a)
    (valid : forall g, Membership.mem gains g -> 0 <= g) :
    0 < addGains a (-debt) gains <-> debt < gains.sum := by
-- BEGIN_PROOF:rebuild
  have formula : forall (xs : List Int) (init : Int),
      (forall g, Membership.mem xs g -> 0 <= g) -> addGains a init xs = init + xs.sum := by
    intro xs
    induction xs with
    | nil => intro init _; simp [addGains]
    | cons x xs ih =>
      intro init good
      have nonneg : 0 <= x := good x (by simp)
      have tail : forall g, Membership.mem xs g -> 0 <= g := fun g h => good g (by simp [h])
      change addGains a ((rate a x * init) / 16 + x) xs = init + (x::xs).sum
      rw [ih _ tail, keep a x ha nonneg, List.sum_cons]
      omega
  rw [formula _ _ valid]
  omega
-- END_PROOF:rebuild

-- The observation at the boundary cannot affect the already issued forecast.
def state {S E : Type} (f : S -> E -> S) (init : S) (obs : Nat -> E) : Nat -> S
  | 0 => init
  | n+1 => f (state f init obs n) (obs n)

theorem same_prefix {S E P Y : Type} (f : S -> E -> S) (forecast : S -> P -> Y)
    (init : S) (a b : Nat -> E) (n : Nat) (panel : P)
    (h : forall i, i < n -> a i = b i) :
    forecast (state f init a n) panel = forecast (state f init b n) panel := by
  have eq : state f init a n = state f init b n := by
    induction n with
    | zero => rfl
    | succ n ih =>
      simp only [state]
      rw [ih (fun i hi => h i (by omega)), h n (by omega)]
  rw [eq]

theorem decomposition (ll lp pl pp : Int) :
    ((ll-pl)+(lp-pp)) + ((ll-lp)+(pl-pp)) = 2*(ll-pp) := by omega

end Retention

#print axioms Retention.scale_step
#print axioms Retention.severe
#print axioms Retention.small_loss
#print axioms Retention.keep
#print axioms Retention.reset
#print axioms Retention.below_half
#print axioms Retention.zero_weight
#print axioms Retention.rebuild
#print axioms Retention.same_prefix
#print axioms Retention.decomposition
