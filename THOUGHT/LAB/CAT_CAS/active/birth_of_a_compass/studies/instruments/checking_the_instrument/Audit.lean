/-
An independent task perturbation can falsify a no-link claim.
A shared misrouting admits observational twins with opposite claims.
FRAME: calibration
CARRIER: catalytic_tape
REPRO: lean Audit.lean
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 testing the assumptions behind a refusal
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
-/
import Std
set_option autoImplicit false
set_option maxHeartbeats 5000000

namespace Audit

structure Word where
  v0 : Bool
  v1 : Bool
  v2 : Bool
  v3 : Bool
  v4 : Bool
  v5 : Bool
  v6 : Bool
  v7 : Bool

-- Base sign s, incidence of the two addressed channels u and v.
def code (s u v : Bool) : Word :=
  let both := (s ^^ u) ^^ v
  Word.mk s (s ^^ u) (s ^^ v) both s (s ^^ u) (s ^^ v) both

def bit (a b : Bool) : Nat := if a = b then 0 else 1

def dist (a b : Word) : Nat :=
  bit a.v0 b.v0 +
  bit a.v1 b.v1 +
  bit a.v2 b.v2 +
  bit a.v3 b.v3 +
  bit a.v4 b.v4 +
  bit a.v5 b.v5 +
  bit a.v6 b.v6 +
  bit a.v7 b.v7

theorem bit_triangle : forall a b c : Bool, bit a c <= bit a b + bit b c := by
  decide +kernel

theorem triangle (a b c : Word) : dist a c <= dist a b + dist b c := by
  have hv0 := bit_triangle a.v0 b.v0 c.v0
  have hv1 := bit_triangle a.v1 b.v1 c.v1
  have hv2 := bit_triangle a.v2 b.v2 c.v2
  have hv3 := bit_triangle a.v3 b.v3 c.v3
  have hv4 := bit_triangle a.v4 b.v4 c.v4
  have hv5 := bit_triangle a.v5 b.v5 c.v5
  have hv6 := bit_triangle a.v6 b.v6 c.v6
  have hv7 := bit_triangle a.v7 b.v7 c.v7
  unfold dist
  omega

theorem separated : forall a b u v x y : Bool,
    Ne (u, v) (x, y) -> 4 <= dist (code a u v) (code b x y) := by
  decide +kernel

theorem unique_response (raw : Word) (a b u v x y : Bool)
    (left : dist (code a u v) raw <= 1) (right : dist raw (code b x y) <= 1) :
    (u, v) = (x, y) := by
-- BEGIN_PROOF:unique_response
  by_cases h : (u, v) = (x, y)
  . exact h
  have gap := separated a b u v x y h
  have bound := triangle (code a u v) raw (code b x y)
  omega
-- END_PROOF:unique_response

variable {X G H : Type}

def incidence [DecidableEq G] (g : X -> G) (x y : X) : Bool :=
  decide (g x = g y)

def useful (g : X -> G) (role : X -> Bool) :=
  exists r q, role r = false /\ role q = true /\ g r = g q

def fits [DecidableEq G] (g : X -> G) (p q : X) (raw : X -> Word) :=
  forall r, exists s : Bool, dist (code s (incidence g r p) (incidence g r q)) (raw r) <= 1

theorem bit_symm : forall a b : Bool, bit a b = bit b a := by decide +kernel

theorem symm (a b : Word) : dist a b = dist b a := by
  unfold dist
  rw [bit_symm a.v0 b.v0,
      bit_symm a.v1 b.v1,
      bit_symm a.v2 b.v2,
      bit_symm a.v3 b.v3,
      bit_symm a.v4 b.v4,
      bit_symm a.v5 b.v5,
      bit_symm a.v6 b.v6,
      bit_symm a.v7 b.v7]

theorem unique_links [DecidableEq G] [DecidableEq H]
    (g : X -> G) (h : X -> H) (p q : X) (raw : X -> Word)
    (one : fits g p q raw) (two : fits h p q raw) (r : X) :
    (incidence g r p, incidence g r q) = (incidence h r p, incidence h r q) := by
  apply Exists.elim (one r)
  intro a ha
  apply Exists.elim (two r)
  intro b hb
  rw [symm] at hb
  exact unique_response _ a b _ _ _ _ ha hb

-- An adaptive observer only pays for the bits in its final mask.
-- Unobserved bits contribute zero. The mask may differ by handle.
def charged (m a b : Bool) : Nat := if m then bit a b else 0

def partialDist (m a b : Word) : Nat :=
  charged m.v0 a.v0 b.v0 +
  charged m.v1 a.v1 b.v1 +
  charged m.v2 a.v2 b.v2 +
  charged m.v3 a.v3 b.v3 +
  charged m.v4 a.v4 b.v4 +
  charged m.v5 a.v5 b.v5 +
  charged m.v6 a.v6 b.v6 +
  charged m.v7 a.v7 b.v7

theorem subset (m a b : Word) : partialDist m a b <= dist a b := by
  have each : forall x y z : Bool, charged x y z <= bit y z := by decide +kernel
  have hv0 := each m.v0 a.v0 b.v0
  have hv1 := each m.v1 a.v1 b.v1
  have hv2 := each m.v2 a.v2 b.v2
  have hv3 := each m.v3 a.v3 b.v3
  have hv4 := each m.v4 a.v4 b.v4
  have hv5 := each m.v5 a.v5 b.v5
  have hv6 := each m.v6 a.v6 b.v6
  have hv7 := each m.v7 a.v7 b.v7
  unfold partialDist dist
  omega

def retained [DecidableEq G] (g : X -> G) (p q : X) (raw mask : X -> Word) :=
  forall r, exists s : Bool,
    partialDist (mask r) (code s (incidence g r p) (incidence g r q)) (raw r) <= 1

theorem prefix_safe [DecidableEq G] (g : X -> G) (p q : X) (raw mask : X -> Word)
    (truth : fits g p q raw) (claim : (X -> G) -> Prop)
    (all_maps : forall h, retained h p q raw mask -> claim h) : claim g := by
  apply all_maps g
  intro r
  apply Exists.elim (truth r)
  intro s hs
  exact Exists.intro s (Nat.le_trans (subset _ _ _) hs)

-- A candidate no-link judgment transfers to the real wiring within the bound.
theorem exclusion [DecidableEq G] [DecidableEq H]
    (g : X -> G) (h : X -> H) (p q : X) (raw : X -> Word) (role : X -> Bool)
    (questions : forall x, role x = true -> x = p \/ x = q)
    (truth : fits g p q raw) (candidate : fits h p q raw)
    (negative : Not (useful h role)) : Not (useful g role) := by
-- BEGIN_PROOF:exclusion
  intro yes
  apply Exists.elim yes
  intro r hr
  apply Exists.elim hr
  intro x hx
  apply negative
  refine Exists.intro r (Exists.intro x (And.intro hx.1 (And.intro hx.2.1 ?_)))
  have same := unique_links g h p q raw truth candidate r
  have eq := hx.2.2
  rcases questions x hx.2.1 with e | e
  . subst x
    have a := congrArg Prod.fst same
    change incidence g r p = incidence h r p at a
    simpa [incidence, eq] using a.symm
  . subst x
    have a := congrArg Prod.snd same
    change incidence g r q = incidence h r q at a
    simpa [incidence, eq] using a.symm
-- END_PROOF:exclusion

def split (g : X -> G) (role : X -> Bool) (x : X) := (g x, role x)

theorem split_pure (g : X -> G) (role : X -> Bool) : Not (useful (split g role) role) := by
  intro yes
  apply Exists.elim yes
  intro r hr
  apply Exists.elim hr
  intro q hq
  have eq : role r = role q := congrArg Prod.snd hq.2.2
  rw [hq.1, hq.2.1] at eq
  contradiction

-- The passive pulses and intervention responses can be any function
-- of the apparent wiring. The task bits depend on the true reversals.
variable {Y : Type}

def observe (task : X -> G) (flip : G -> Bool) (event : X -> Bool)
    (meter : (X -> H) -> Y) (apparent : X -> H) :=
  ((fun x => event x ^^ flip (task x)), meter apparent)

theorem same_observation (g : X -> G) (role : X -> Bool) (flip : G -> Bool)
    (event : X -> Bool) (meter : (X -> Prod G Bool) -> Y) :
    observe g flip event meter (split g role) =
    observe (split g role) (fun z => flip z.1) event meter (split g role) := by
  rfl

theorem limit (g : X -> G) (role : X -> Bool) (flip : G -> Bool)
    (event : X -> Bool) (meter : (X -> Prod G Bool) -> Y) (yes : useful g role)
    (judge : Prod (X -> Bool) Y -> Prop) :
    Not ((judge (observe g flip event meter (split g role)) <-> useful g role) /\
         (judge (observe (split g role) (fun z => flip z.1) event meter (split g role)) <->
            useful (split g role) role)) := by
  intro both
  have accepted := both.1.mpr yes
  rw [same_observation] at accepted
  exact split_pure g role (both.2.mp accepted)

end Audit

#print axioms Audit.bit_triangle
#print axioms Audit.triangle
#print axioms Audit.separated
#print axioms Audit.unique_response
#print axioms Audit.bit_symm
#print axioms Audit.symm
#print axioms Audit.unique_links
#print axioms Audit.subset
#print axioms Audit.prefix_safe
#print axioms Audit.exclusion
#print axioms Audit.split_pure
#print axioms Audit.same_observation
#print axioms Audit.limit
