set_option autoImplicit false

theorem aligned (x z a c : Int)
    (h : (x+z)%12 = (a+c)%12) (g : z%12 = c%12) : x%12 = a%12 := by
  omega

theorem residual (x y z a b c : Int)
    (h : (x+z)%12 = (a+c)%12) (g : (z+6*y)%12 = (c+6*b)%12) :
    x%6 = a%6 := by
  omega

theorem loss : ∃ x y z a b c : Int, (x+z)%12 = (a+c)%12 ∧
    (z+6*y)%12 = (c+6*b)%12 ∧ x%12 ≠ a%12 := by
  exact ⟨0,0,0,6,1,6,by decide⟩

theorem repair (x y z a b c : Int)
    (h : (x+z)%12 = (a+c)%12) (g : (z+6*y)%12 = (c+6*b)%12)
    (bit : y%2 = b%2) : x%12 = a%12 := by
  omega

theorem indistinguishable (y : Int) : (6*y)%2 = 0 ∧ (6*y)%3 = 0 := by
  omega

#print axioms aligned
#print axioms residual
#print axioms loss
#print axioms repair
#print axioms indistinguishable
