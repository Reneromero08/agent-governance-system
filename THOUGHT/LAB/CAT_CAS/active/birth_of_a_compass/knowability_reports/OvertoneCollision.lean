-- Post-trial check. Start at power two with a common denominator.
set_option autoImplicit false
namespace OvertoneCollision

structure State where
  d : Int
  m : Int  -- pair mean times d
  v : Int  -- pair variance times d squared
  u : Int  -- first and second readings of the triple times d
  w : Int  -- third reading of the triple times d

def step (s : State) : State :=
  let a := (s.m - 2*s.d)^2
  { d := s.d^2, m := a + s.v, v := 4*a*s.v,
    u := (s.u - 2*s.d)^2, w := (s.w - 2*s.d)^2 }

def t1 : State := { d := 35, m := 66, v := 512, u := 50, w := 98 }
def t2 := step t1
def t3 := step t2
def t4 := step t3

def gap (s : State) : Int := 3*s.m - 2*s.u - s.w

theorem indistinguishable :
    gap t1 = 0 /\ gap t2 = 0 /\ gap t3 = 0 /\
    0 < t4.d /\ 3*t4.d < 100*gap t4 := by decide

variable {R : Type} [Lean.Grind.CommRing R]

def cubeRead (x : R) : R := x*(x-3)^2

theorem oddDifference (m h k : R) (variance : k*k = 2*h*h) :
    3*(cubeRead (m+k)+cubeRead (m-k)) -
    2*(2*cubeRead (m+h)+cubeRead (m-2*h)) = 12*h^3 := by
  unfold cubeRead
  grind

end OvertoneCollision
