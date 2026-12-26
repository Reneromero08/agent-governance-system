-- The observer can use the entire visible record. No continuity,
-- parameter count or independence assumption enters this obstruction.
set_option autoImplicit false
namespace Afterimage
universe u v w

theorem wrongOnOne {World : Type u} {View : Type v} {Tape : Type w}
    (see : World -> View) (origin : World -> Tape) (recover : View -> Tape)
    (a b : World) (same : see a = see b) (different : origin a ≠ origin b) :
    ¬ (recover (see a) = origin a ∧ recover (see b) = origin b) := by
  intro correct
  exact different (correct.1.symm.trans ((congrArg recover same).trans correct.2))

theorem messagesSeparate {World : Type u} {View : Type v} {Tape : Type w}
    {Msg : Type} (see : World -> View) (origin : World -> Tape)
    (send : World -> Msg) (recover : View -> Msg -> Tape)
    (exactReturn : ∀ x, recover (see x) (send x) = origin x)
    (a b : World) (same : see a = see b) (different : origin a ≠ origin b) :
    send a ≠ send b := by
  intro h
  apply different
  calc
    origin a = recover (see a) (send a) := (exactReturn a).symm
    _ = recover (see b) (send b) := by rw [same,h]
    _ = origin b := exactReturn b

theorem jointDifference {I : Type u} {T : Type v} (w v : I -> T)
    (i : I) (sep : w i ≠ v i) : w ≠ v := by
  intro e
  exact sep (congrFun e i)

end Afterimage
