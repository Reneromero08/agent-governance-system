-- Post-trial direction lemma. Centers, pre-round readings and
-- half-width are rescaled into common integer units (binary doubles).
set_option autoImplicit false
namespace RecoupDirection

theorem towardBelow (a b u v h : Int)
    (cellA : a ≤ u+h) (close : b-a < h)
    (oneCell : 2*h ≤ v-u) : b < v := by omega

theorem towardAbove (a b u v h : Int)
    (cellA : u-h ≤ a) (close : a-b < h)
    (oneCell : 2*h ≤ u-v) : v < b := by omega

theorem atMostOne (a b u v h : Int)
    (cellA : u-h ≤ a ∧ a ≤ u+h) (cellB : v-h ≤ b ∧ b ≤ v+h)
    (close : a-b < h ∧ b-a < h) :
    v-u < 4*h ∧ u-v < 4*h := by omega

theorem canReverseAtLargeDrift :
    let a : Int := -6
    let b : Int := 1
    let u : Int := -10
    let v : Int := 0
    let h : Int := 5
    u-h ≤ a ∧ a ≤ u+h ∧ v-h ≤ b ∧ b ≤ v+h ∧ v > u ∧ b > v := by decide

end RecoupDirection
