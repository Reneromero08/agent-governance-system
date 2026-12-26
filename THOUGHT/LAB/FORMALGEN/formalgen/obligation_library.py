"""Independent FormalGen extension for obligations across four Lab results."""
from .recovery_library import HERE, RecoveryLibrary

CATALOGUE = HERE / "obligation_catalogue.json"
CATALOGUE_SHA256 = "40d4ab770114bdd25ba84028f50a579d94437256e342a739a6284b24eadb7ecc"
MODULES = {
    "forget": {
        "path": "FORMALGEN/formalgen/SafeForgetting.lean",
        "sha256": "8b0178c535f2ff2306ea3f2884913a1756749096772607cc6936b598dfc5e77a",
        "named": ["safe_iff", "predictive_iff", "minimum_labels", "checked_minimum"],
    },
    "interrupt": {
        "path": "FORMALGEN/formalgen/Interruption.lean",
        "sha256": "c8eec6efd9aac61cb82cc46cbbe628da662d9da697760dc87f1469ba4b9c7ad0",
        "named": ["every_cut", "complete_table"],
    },
    "survival": {
        "path": "FORMALGEN/formalgen/CompassSurvival.lean",
        "sha256": "6d562153fba193f5cf1d68a091318fdf1f827ead3b779fdac4391f36847f7eb1",
        "named": ["survival_and_discovery", "sharp_margin", "exact_report"],
    },
    "optimal": {
        "path": "FORMALGEN/formalgen/DecoderOptimality.lean",
        "sha256": "ce124ee5202d403f4a19c5b6926042058d7f9a4b81907371f193f6ab8a271309",
        "named": ["weak_duality", "attained_optimum", "flag_matrix_optimal"],
    },
}

# The old module stores four times the joint reference/survivor state.
# For a normalized qubit Bell test the coefficient matrix is half that state.
LINK = """
namespace FormalGen.Optimal
theorem same_experiment :
    (∀ i j : Ix 3, flag8 i j = FormalGen.Flagged.survivor4 i j ∧
      (flag8 i j = 0 ∨ flag8 i j = 1)) ∧
    total decoder (quadratic coefficient) = FormalGen.Flagged.receivedScore ∧
    ∀ vs : List (Column Rat 3), TP vs →
      total vs (quadratic coefficient) ≤ FormalGen.Flagged.receivedScore := by
  have score : FormalGen.Flagged.receivedScore = 5/8 := by decide +kernel
  rw [score]
  refine ⟨?_, (flag_matrix_optimal (R := Rat)).2⟩
  simp only [Ix, Prod.forall]
  decide +kernel
end FormalGen.Optimal
"""


class ObligationLibrary(RecoveryLibrary):
    """Look up or compose the four additions, Experiment 32 and Wave 13."""

    def groups(self):
        return super().groups() + ((MODULES, CATALOGUE, CATALOGUE_SHA256),)

    def verify(self):
        result = super().verify()
        result["experiment32"] = self.certify(["flagged", "optimal"], LINK)
        return result
