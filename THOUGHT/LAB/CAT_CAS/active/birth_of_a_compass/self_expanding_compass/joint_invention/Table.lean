/-
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, construct a joint phase observation from measured ambiguities
BRANCH_STATUS: OPEN
OFF_MOONSHOT: reversible two-frame software decks with exact histograms
-/
import Std
set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 2000000
namespace Table

-- The verifier reconstructs the sorted absolute keys. One entry per mask,
-- plus zero and the response that a flat deck would give.
def keys : List Nat := [0, 514072, 516064, 516072, 516096, 518092, 518116, 518128, 520180, 520184, 520188, 520196, 522224, 522248, 524280, 524292, 524296, 524300, 524304, 524312, 526336, 528376, 530428, 530432, 530448, 532480, 534552, 538656, 1556456, 1562612, 1564628, 1564644, 1566680, 1568776, 1570828, 1574904, 1574912, 1576944, 1576956, 1576976, 1581076, 1583136, 1585168, 1587228, 1589268, 1589280, 1595456, 2619380, 2619384, 2619400, 2621436, 2621440, 2621444, 2623464, 2623472, 2625520, 2625528, 2625548, 2627584, 2627592, 2631664, 2631680, 2631688, 2631724, 2633728, 2635784, 2635816, 2637840, 2637852, 2639896, 2639912, 3672080, 3674128, 3676144, 3678200, 3678216, 3680252, 3680256, 3680260, 3682288, 3682336, 3684352, 3684364, 3684372, 3686408, 3688432, 3688488, 3688504, 3690528, 3690544, 3694640, 3696656, 4730856, 4730868, 4730888, 4734984, 4735024, 4737028, 4739120, 4739124, 4741144, 4741148, 4741164, 4743192, 4745248, 4745260, 4749348, 4755500, 5779460, 5785596, 5785604, 5785608, 5791768, 5795872, 6840360, 6842392, 6848584, 6850576, 6858812, 6862920, 7886860, 7888908, 7890968, 7897152, 7901224, 8949788, 9996304, 9996324, 11049008, 13168716]

theorem separate : keys.Nodup ∧ keys.length = 130 := by
-- BEGIN_PROOF:separate
  decide
-- END_PROOF:separate

-- Opposite orientations give opposite centered triples. If their
-- signed linear encoding agrees, the packed values must vanish.
theorem sign (p : Int) (h : p ≠ 0) : p ≠ -p := by
-- BEGIN_PROOF:sign
  omega
-- END_PROOF:sign

theorem center (positive negative : Int) :
    2*positive - (positive+negative) = positive-negative ∧
    2*negative - (positive+negative) = -(positive-negative) := by
-- BEGIN_PROOF:center
  omega
-- END_PROOF:center

-- Flip a top bit missed by the proposed mask. The true deck equation
-- is unchanged while every original parity answer reverses.
theorem invisible : ∀ hidden other bit : Bool,
    (hidden ^^ (false && !bit)) = (hidden ^^ (false && bit)) ∧
    (other ^^ (!bit)) = !(other ^^ bit) := by
-- BEGIN_PROOF:invisible
  decide
-- END_PROOF:invisible

def pass (loan meter output : Bool) :=
  let changed := loan ^^ output
  (changed ^^ output, (meter ^^ loan) ^^ changed)

theorem undo : ∀ loan output : Bool,
    let result := pass loan false output
    result = (loan, output) ∧ pass result.1 result.2 output = (loan, false) := by
-- BEGIN_PROOF:undo
  decide
-- END_PROOF:undo

#print axioms separate
#print axioms sign
#print axioms center
#print axioms invisible
#print axioms undo
end Table
