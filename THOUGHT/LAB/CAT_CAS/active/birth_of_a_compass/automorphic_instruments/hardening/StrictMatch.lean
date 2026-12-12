/-
Exact fixed-margin replay and malformed signature checks.
FRAME: calibration
CARRIER: catalytic_tape
REPRO: lean StrictMatch.lean
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 fresh Maass state identification and numerical error audit
BRANCH_STATUS: OPEN
OFF_MOONSHOT: numerical comparison on a finite set of published odd Maass forms
-/
import Std
set_option autoImplicit false

namespace StrictMatch

abbrev Signature := List Int

def wellFormed (width : Nat) (xs : Signature) : Bool :=
  decide (0 < width) && (xs.length == width) &&
    xs.all (fun x => decide (0 < x)) &&
    (xs.zip xs.tail).all (fun (a,b) => decide (a < b))

def accepts (width : Nat) (xs ys : Signature) : Bool :=
  wellFormed width xs && wellFormed width ys &&
    (xs.zip ys).all (fun (a,b) => decide (-30000000 <= a-b /\ a-b <= 30000000))

theorem rejectsEmpty (width : Nat) : accepts width [] [] = false := by
  cases width <;> simp [accepts, wellFormed]

theorem rejectsWrongWidth (width : Nat) (xs ys : Signature)
    (h : xs.length != width) : accepts width xs ys = false := by
  simp [accepts, wellFormed, show xs.length ≠ width from by simpa using h]

theorem edgeCases :
    accepts 3 [1,2,2] [1,2,2] = false /\
    accepts 3 [0,1,2] [0,1,2] = false /\
    accepts 1 [1000000000] [1030000000] = true /\
    accepts 1 [1000000000] [1030000001] = false := by
  decide +kernel

def counts (width : Nat) (xs ys : List Signature) : Nat × Nat :=
  let diagonal := (xs.zip ys).countP (fun (a,b) => accepts width a b)
  let whole := xs.flatMap (fun a => ys.map (accepts width a))
  (diagonal, whole.countP id - diagonal)

-- The test suite binds these literal nine-place ordinates to audit.json.
def wave : List Signature := [
  [3308575142, 4997108906, 8140662001, 11901510910],
  [2225584333, 5243655113, 8257330459, 10096440799],
  [3244346844, 5052507530, 6515496784, 11299266629],
  [2859840807, 4283709427, 7829084792, 9336077315],
  [1349114082, 5323810703, 7503192922, 10006969520],
  [2641195247, 5026870389, 6144916058, 9720682564],
  [1850596735, 4406030641, 7769266783, 8837625761],
  [3101701805, 4018187201, 6348918932, 8815994329],
  [1517515468, 4896025847, 6361178699, 9230078108],
  [2032885208, 3693052792, 7525213166, 8664864722],
  [2481585837, 4522193139, 5773573616, 8442438243],
  [1041322268, 4351841885, 6673791822, 8414987317],
  [2173327635, 3940891392, 6151662115, 8747713093],
  [2857348144, 4186951653, 5612513975, 7507236325]]
def prime : List Signature := [
  [3308574609, 4997111950, 8140663045, 11901511852],
  [2225582957, 5243648407, 8257324277, 10096439679],
  [3244336573, 5052521933, 6515510996, 11299258710],
  [2859829632, 4283703433, 7829082712, 9336080662],
  [1349109604, 5323801338, 7503202864, 10006954666],
  [2641184804, 5026886912, 6144923713, 9720686410],
  [1850622045, 4406018558, 7769244550, 8837605530],
  [3101697650, 4018169558, 6348930159, 8815987480],
  [1517546779, 4896026928, 6361204166, 9230048898],
  [2032858557, 3693048712, 7525209265, 8664847288],
  [2481578613, 4522228394, 5773606759, 8442424064],
  [1041342078, 4351853478, 6673779706, 8414967141],
  [2173313125, 3940904828, 6151661264, 8747727409],
  [2857329364, 4186928648, 5612509495, 7507240084]]

def firstThree (xs : List Signature) := xs.map (·.take 3)
def fourth (xs : List Signature) := xs.map (fun row => (row.drop 3).take 1)

theorem census :
    counts 3 (firstThree wave) (firstThree prime) = (14,0) /\
    counts 1 (fourth wave) (fourth prime) = (14,4) := by
  decide +kernel

end StrictMatch

#print axioms StrictMatch.rejectsEmpty
#print axioms StrictMatch.rejectsWrongWidth
#print axioms StrictMatch.edgeCases
#print axioms StrictMatch.census
