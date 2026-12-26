-- Each list element maps a true previous state to an endpoint,
-- together with the operation the recipient will really execute.
set_option autoImplicit false
namespace Recoup
universe u
variable {X : Type u}
abbrev Stage (Y : Type u) := Prod (Y -> Y) (Y -> Y)

def forward (xs : List (Stage X)) (w : X) : X :=
  match xs with
  | [] => w
  | h :: t => forward t (h.1 w)

def backward (xs : List (Stage X)) (w : X) : X :=
  match xs with
  | [] => w
  | h :: t => h.2 (backward t w)

theorem localCorrection (u v : Int) : v + (u - v) = u := by omega

theorem chain (xs : List (Stage X))
    (h : forall s, List.Mem s xs -> forall w, s.2 (s.1 w) = w) (w : X) :
    backward xs (forward xs w) = w := by
  induction xs generalizing w with
  | nil => rfl
  | cons a l ih =>
    simp only [forward, backward]
    have ht : forall s, List.Mem s l -> forall y, s.2 (s.1 y) = y := by
      intro s hs
      exact h s (List.mem_cons_of_mem a hs)
    rw [ih ht]
    exact h a (List.Mem.head _) w

theorem distinctMessages {M : Type u} (decode : M -> X)
    (i j : M) (a b : X) (di : decode i = a) (dj : decode j = b)
    (diff : Not (a = b)) : Not (i = j) := by
  intro same
  exact diff (di.symm.trans ((congrArg decode same).trans dj))

end Recoup
