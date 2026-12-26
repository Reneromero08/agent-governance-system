/-
Exact finite search at the measured training losses. The score table is an
input to this proof. Generalization to new streams is an empirical question.
FRAME: calibration
CARRIER: catalytic_tape
REPRO: lean Distance.lean
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 transfer of query timing to unseen activation thresholds
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
-/
import Std
set_option autoImplicit false
set_option maxHeartbeats 8000000
set_option maxRecDepth 12000

namespace Distance

def loss4 : List Nat :=
  [8002317655429907564053898672435868,
   7999620719847395312868010802314936,
   8061793178497771714093791937815322,
   8101643798683532209548697402399584,
   8287166222800582778144460047350810,
   8403759047879858573167966952184959,
   8392719736593551078314710582519548,
   8420564739356569587056076277179834,
   8422406862027643314988485224602261,
   8414076707574614267426331995471255,
   8394121672075681367946694643289203,
   8409093262278198467267737752941054]

def loss5 : List Nat :=
  [7732013557799470624248829225450380,
   7703313253305674811989332789618309,
   7766293569396955495089328429028533,
   7744756974047681884552845207208279,
   7758955008144116986971140018078267,
   7840971697702864655667633355752063,
   7849477136587972123875831516203888,
   7878310161961942794262300643183168,
   7883492956283196202902243515078760,
   7881116005459989987985891832500154,
   7863045052800529044103166219446998,
   7878015210240295276006703363002214]

def loss6 : List Nat :=
  [7576427337092195067151996062281762,
   7543689502507535702359651032619940,
   7562142779475682354576864682442137,
   7556949838629336136424726598554293,
   7503377262168982851296256233163817,
   7483070775246166475048015735148066,
   7498248556877792937191175271771949,
   7521035170104578988078629048403444,
   7525404633493443745619301729525848,
   7523039636746286593643126808176792,
   7504579009153064908416312751801268,
   7519526117178160657476832242512107]

def loss8 : List Nat :=
  [7506013768236142591723485207873452,
   7468682224769877208601672547574254,
   7498856823850963215244058863244446,
   7466289420966698777041108157655439,
   7458771391929257916871799816158146,
   7426343298977721312108799471395726,
   7446379661922790071479229579509449,
   7446605003608657492849952294317219,
   7447051665296450444163209057597104,
   7444686661320346189257687158390512,
   7427764099361248669542285437903628,
   7442711207386344418602804928614467]

-- s = a+8 encodes a slope numerator ranging from -8 to 8.
-- Natural subtraction implements clipping at zero after adding the half step.
def cutoff (s b t : Nat) : Nat :=
  min 10 ((b+2+s*t+40-(5*s+8*t))/4)

def cost (s b : Nat) : Nat :=
  loss4.getD (cutoff s b 4) 0 + loss5.getD (cutoff s b 5) 0 +
  loss6.getD (cutoff s b 6) 0 + loss8.getD (cutoff s b 8) 0

def never : Nat :=
  loss4.getD 11 0 + loss5.getD 11 0 + loss6.getD 11 0 + loss8.getD 11 0

def floorCost := 30672135130461589861726558903061793

def intercepts (s : Nat) :=
  (List.range 41).filter (fun b => decide (cost s b <= floorCost))

-- Exhaust the 17 x 41 coefficients and the never-challenge alternative.
theorem minimizers :
    (List.range 17).map intercepts = List.replicate 16 [] ++ [[10, 11, 12, 13]] /\
    ([10, 11, 12, 13].map (cost 16)) = List.replicate 4 floorCost /\
    floorCost < never := by
-- BEGIN_PROOF:minimizers
  decide
-- END_PROOF:minimizers

theorem constantFit :
    cost 8 5 = 30715305700430483035818667172127439 /\
    (List.range 41).all (fun b => decide (cost 8 5 <= cost 8 b)) = true /\
    cost 8 5 < never := by
  decide

def predictions (b : Nat) := [4, 5, 6, 8, 3, 7, 9].map (cutoff 16 b)

theorem tied :
    (intercepts 16).map predictions = List.replicate 4 [1, 3, 5, 9, 0, 7, 10] := by
  decide

-- Every minimizer waits until activation at seven, ruling out a
-- strictly positive common lead across all the held-out thresholds.
theorem each_fails : (intercepts 16).all (fun b =>
    decide (cutoff 16 b 7 >= 7)) = true := by decide

theorem no_distance (b lead : Nat) (winner : Membership.mem (intercepts 16) b)
    (positive : 0 < lead) : Not (cutoff 16 b 7 + lead = 7) := by
-- BEGIN_PROOF:no_distance
  have check := List.all_eq_true.mp each_fails b winner
  have bad : cutoff 16 b 7 >= 7 := of_decide_eq_true check
  omega
-- END_PROOF:no_distance

theorem supplied (t : Nat) (ht : t > 0) : t-1+1 = t := by omega

end Distance

#print axioms Distance.minimizers
#print axioms Distance.constantFit
#print axioms Distance.tied
#print axioms Distance.no_distance
#print axioms Distance.each_fails
#print axioms Distance.supplied
