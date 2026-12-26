-- Polynomial certificates for the sensor. No floating point assumptions.
set_option autoImplicit false
namespace Overtone

variable {R : Type} [Lean.Grind.CommRing R]

def f (x : R) : R := (x-2)*(x-2)

theorem traceStep (a b c d : R) (h : a*d-b*c=1) :
    (a*a+b*c+c*b+d*d)^2 = f ((a+d)^2) := by
  unfold f
  have he : a*a+b*c+c*b+d*d = (a+d)^2 - 2 := by grind
  rw [he]
  grind

theorem centerStep (m h : R) :
    f (m+h) + f (m-h) = 2*(f m + h*h) := by
  unfold f
  grind

theorem contrastStep (m h : R) :
    f (m+h) - f (m-h) = 2*(2*(m-2)*h) := by
  unfold f
  grind

theorem errorStep (m h : R) :
    (2*(m-2)*h)^2 = 4*f m*(h*h) := by
  unfold f
  grind

end Overtone
