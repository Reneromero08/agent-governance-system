/-
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, generate register maps from parity obstructions on C-Wall 3
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite five-call binary linear shifts and arbitrary binary readouts
-/
import Std
set_option autoImplicit false
set_option maxHeartbeats 4000000
namespace Ten

def f0 (r0 r1 r2 r3 r4 r5 r6 r7 r8 r9 : Bool) : Bool :=
    (r1 && r2 && r4 && r6) ^^
    (r0 && r2 && r5 && r6) ^^
    (r3 && r4 && r5 && r6) ^^
    (r1 && r2 && r4 && r7) ^^
    (r1 && r3 && r4 && r7) ^^
    (r0 && r2 && r5 && r7) ^^
    (r0 && r3 && r5 && r7) ^^
    (r2 && r4 && r5 && r7) ^^
    (r0 && r1 && r6 && r7) ^^
    (r3 && r5 && r6 && r8) ^^
    (r2 && r5 && r7 && r8) ^^
    (r1 && r6 && r7 && r8) ^^
    (r3 && r4 && r6 && r9) ^^
    (r2 && r4 && r7 && r9) ^^
    (r0 && r6 && r7 && r9)

def f1 (r0 r1 r2 r3 r4 r5 r6 r7 r8 r9 : Bool) : Bool :=
    (r1 && r2 && r4 && r6) ^^
    (r0 && r2 && r5 && r6) ^^
    (r4 && r5 && r6) ^^
    (r3 && r4 && r5 && r6) ^^
    (r1 && r2 && r4 && r7) ^^
    (r1 && r3 && r4 && r7) ^^
    (r0 && r2 && r5 && r7) ^^
    (r0 && r3 && r5 && r7) ^^
    (r2 && r4 && r5 && r7) ^^
    (r0 && r1 && r6 && r7) ^^
    (r1 && r4 && r6 && r7) ^^
    (r0 && r5 && r6 && r7) ^^
    (r2 && r5 && r6 && r8) ^^
    (r3 && r5 && r6 && r8) ^^
    (r3 && r5 && r7 && r8) ^^
    (r5 && r6 && r7 && r8) ^^
    (r2 && r4 && r6 && r9) ^^
    (r3 && r4 && r6 && r9) ^^
    (r3 && r4 && r7 && r9) ^^
    (r4 && r6 && r7 && r9)

def f2 (r0 r1 r2 r3 r4 r5 r6 r7 r8 r9 : Bool) : Bool :=
    (r0 && r1 && r6) ^^
    (r1 && r3 && r4 && r6) ^^
    (r0 && r3 && r5 && r6) ^^
    (r2 && r4 && r5 && r6) ^^
    (r0 && r1 && r7) ^^
    (r1 && r2 && r4 && r7) ^^
    (r0 && r2 && r5 && r7) ^^
    (r2 && r4 && r5 && r7) ^^
    (r3 && r4 && r5 && r7) ^^
    (r0 && r1 && r6 && r7) ^^
    (r1 && r4 && r6 && r7) ^^
    (r0 && r5 && r6 && r7) ^^
    (r1 && r3 && r6 && r8) ^^
    (r1 && r2 && r7 && r8) ^^
    (r0 && r3 && r6 && r9) ^^
    (r0 && r2 && r7 && r9)

def f3 (r0 r1 r2 r3 r4 r5 r6 r7 r8 r9 : Bool) : Bool :=
    (r0 && r1 && r6) ^^
    (r1 && r4 && r6) ^^
    (r1 && r3 && r4 && r6) ^^
    (r0 && r5 && r6) ^^
    (r0 && r3 && r5 && r6) ^^
    (r4 && r5 && r6) ^^
    (r2 && r4 && r5 && r6) ^^
    (r0 && r1 && r7) ^^
    (r1 && r2 && r4 && r7) ^^
    (r0 && r2 && r5 && r7) ^^
    (r4 && r5 && r7) ^^
    (r2 && r4 && r5 && r7) ^^
    (r3 && r4 && r5 && r7) ^^
    (r0 && r1 && r6 && r7) ^^
    (r1 && r3 && r6 && r8) ^^
    (r3 && r5 && r6 && r8) ^^
    (r1 && r7 && r8) ^^
    (r1 && r2 && r7 && r8) ^^
    (r5 && r7 && r8) ^^
    (r2 && r5 && r7 && r8) ^^
    (r0 && r3 && r6 && r9) ^^
    (r3 && r4 && r6 && r9) ^^
    (r0 && r7 && r9) ^^
    (r0 && r2 && r7 && r9) ^^
    (r4 && r7 && r9) ^^
    (r2 && r4 && r7 && r9)

def f4 (r0 r1 r2 r3 r4 r5 r6 r7 r8 r9 : Bool) : Bool :=
    (r1 && r4 && r6) ^^
    (r0 && r5 && r6) ^^
    (r4 && r5 && r7) ^^
    (r2 && r5 && r6 && r8) ^^
    (r3 && r5 && r6 && r8) ^^
    (r1 && r7 && r8) ^^
    (r5 && r7 && r8) ^^
    (r3 && r5 && r7 && r8) ^^
    (r1 && r6 && r7 && r8) ^^
    (r5 && r6 && r7 && r8) ^^
    (r2 && r4 && r6 && r9) ^^
    (r3 && r4 && r6 && r9) ^^
    (r0 && r7 && r9) ^^
    (r4 && r7 && r9) ^^
    (r3 && r4 && r7 && r9) ^^
    (r0 && r6 && r7 && r9) ^^
    (r4 && r6 && r7 && r9)

theorem ten : ∀ r0 r1 r2 r3 r4 r5 r6 r7 r8 r9 x0 x1 x2 x3 : Bool,
    (f0 r0 r1 r2 r3 r4 r5 r6 r7 r8 r9 ^^
     f1 (r0 ^^ x0) (r1 ^^ x1) (r2 ^^ x2) (r3 ^^ x3) r4 r5 r6 r7 r8 r9 ^^
     f2 r0 r1 r2 r3 (r4 ^^ x0) (r5 ^^ x1) (r6 ^^ x2) (r7 ^^ x3) r8 r9 ^^
     f3 (r0 ^^ x0) (r1 ^^ x1) (r2 ^^ x3) (r3 ^^ x2 ^^ x3) (r4 ^^ x0) (r5 ^^ x1) (r6 ^^ x2) (r7 ^^ x3) r8 r9 ^^
     f4 r0 r1 (r2 ^^ x2) (r3 ^^ x3) r4 r5 (r6 ^^ x3) (r7 ^^ x2 ^^ x3) (r8 ^^ x0) (r9 ^^ x1)) =
    (x0 && x1 && x2 && x3) := by
-- BEGIN_PROOF:ten
  decide +kernel
-- END_PROOF:ten

end Ten

#print axioms Ten.ten
