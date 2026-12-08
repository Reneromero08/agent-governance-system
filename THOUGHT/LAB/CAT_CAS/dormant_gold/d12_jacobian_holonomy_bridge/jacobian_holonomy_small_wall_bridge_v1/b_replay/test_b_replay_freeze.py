"""Tests for the frozen bounded replay class (B_replay)."""

import copy
import unittest

from b_replay_freeze import (
    CLASS_REJECTED,
    CUSTODY_INVALID,
    NOT_REJECTED,
    RAW_TABLE_ONLY,
    load_spec,
    spec_digest,
    spec_self_check,
    validate_campaign,
)


def good_manifest(spec):
    """A manifest that should justify the strongest token."""
    predictors = []
    for name in spec["predictor_suite_required"]:
        predictors.append({
            "name": name,
            "state_dim": 4096,
            "lookup_entries": 4096 if name == "raw_lookup_table" else 0,
            "automaton_states": 0,
            "circuit_nodes": 1024,
            "polynomial_degree": 4,
            "heldout_pass": False,
        })
    return {
        "campaign_id": "unit-test",
        "spec_digest": spec_digest(spec),
        "custody": {
            "source_death_verified": True,
            "source_descriptors_closed": True,
            "source_visible_seed": False,
            "shared_prng_state": False,
            "transport_law_verified_pre_acquisition": True,
            "transport_law_verified_epoch": 1000,
            "acquisition_started_epoch": 1100,
            "source_authored_bits": spec["carrier"]["carrier_bits"],
        },
        "splits": {
            "training_word_lengths": [1, 2, 3, 4],
            "heldout_words": spec["bounds"]["min_heldout_words"]["value"],
            "heldout_min_length": 5,
            "disjoint": True,
            "fit_sessions": 2,
        },
        "predictors": predictors,
        "candidate_model": {
            "present": True,
            "generator_maps": 4,
            "heldout_composition_pass": True,
            "heldout_error": 0.02,
            "threshold": 0.05,
            "per_word_refit": False,
        },
        "interventions": {
            "carrier_off": {"passed": True},
            "coupling_removed": {"passed": True},
            "order_changed": {"passed": True},
            "word_only": {"passed": True},
        },
        "replicates": [{"pass": True}, {"pass": True}],
    }


class TestSpec(unittest.TestCase):
    def setUp(self):
        self.spec = load_spec()

    def test_spec_self_check_passes(self):
        self.assertEqual(spec_self_check(self.spec), [])

    def test_heldout_keeps_a_two_times_margin_over_the_lookup_bound(self):
        b = self.spec["bounds"]
        self.assertGreaterEqual(
            b["min_heldout_words"]["value"],
            2 * b["max_lookup_entries"]["value"],
        )
        self.assertGreater(
            b["min_heldout_words"]["value"],
            b["max_lookup_entries"]["value"],
        )

    def test_status_is_design_only(self):
        self.assertEqual(
            self.spec["status"],
            "DESIGN_ONLY_FROZEN_NO_LIVE_EXECUTION_AUTHORIZED",
        )

    def test_digest_is_stable(self):
        self.assertEqual(spec_digest(self.spec), spec_digest(load_spec()))


class TestValidation(unittest.TestCase):
    def setUp(self):
        self.spec = load_spec()
        self.good = good_manifest(self.spec)

    def test_good_manifest_justifies_class_rejected(self):
        out = validate_campaign(self.good, self.spec)
        self.assertEqual(out["token"], CLASS_REJECTED, out["reasons"])

    def test_post_acquisition_verification_is_custody_failure(self):
        m = copy.deepcopy(self.good)
        m["custody"]["transport_law_verified_epoch"] = 1100
        out = validate_campaign(m, self.spec)
        self.assertEqual(out["token"], CUSTODY_INVALID)

    def test_wrong_spec_digest_is_custody_failure(self):
        m = copy.deepcopy(self.good)
        m["spec_digest"] = "0" * 64
        out = validate_campaign(m, self.spec)
        self.assertEqual(out["token"], CUSTODY_INVALID)

    def test_small_heldout_cannot_reject_the_class(self):
        m = copy.deepcopy(self.good)
        m["splits"]["heldout_words"] = 1000
        out = validate_campaign(m, self.spec)
        self.assertEqual(out["token"], NOT_REJECTED)

    def test_table_passing_heldout_blocks_capacity_separation(self):
        # If the raw table itself predicts the held-out set, the class was not
        # separated by counting and nothing about relational memory can be claimed.
        m = copy.deepcopy(self.good)
        for p in m["predictors"]:
            if p["name"] == "raw_lookup_table":
                p["heldout_pass"] = True
        out = validate_campaign(m, self.spec)
        self.assertEqual(out["token"], NOT_REJECTED)

    def test_authored_bits_beyond_carrier_blocks_capacity_separation(self):
        m = copy.deepcopy(self.good)
        m["custody"]["source_authored_bits"] = self.spec["carrier"]["carrier_bits"] + 1
        out = validate_campaign(m, self.spec)
        self.assertEqual(out["token"], NOT_REJECTED)

    def test_incomplete_predictor_suite_is_not_rejected(self):
        m = copy.deepcopy(self.good)
        m["predictors"] = [p for p in m["predictors"] if p["name"] != "timing_only"]
        out = validate_campaign(m, self.spec)
        self.assertEqual(out["token"], NOT_REJECTED)

    def test_candidate_failing_composition_is_raw_table_only(self):
        m = copy.deepcopy(self.good)
        m["candidate_model"]["heldout_composition_pass"] = False
        out = validate_campaign(m, self.spec)
        self.assertEqual(out["token"], RAW_TABLE_ONLY)

    def test_per_word_refit_is_raw_table_only(self):
        m = copy.deepcopy(self.good)
        m["candidate_model"]["per_word_refit"] = True
        out = validate_campaign(m, self.spec)
        self.assertEqual(out["token"], RAW_TABLE_ONLY)

    def test_missing_intervention_is_raw_table_only(self):
        m = copy.deepcopy(self.good)
        del m["interventions"]["word_only"]
        out = validate_campaign(m, self.spec)
        self.assertEqual(out["token"], RAW_TABLE_ONLY)

    def test_failed_replicate_cannot_be_rescued(self):
        m = copy.deepcopy(self.good)
        m["replicates"] = [{"pass": True}, {"pass": False}]
        out = validate_campaign(m, self.spec)
        self.assertEqual(out["token"], RAW_TABLE_ONLY)

    def test_oversized_predictor_is_rejected_suite(self):
        m = copy.deepcopy(self.good)
        m["predictors"][0]["state_dim"] = 10 ** 6
        out = validate_campaign(m, self.spec)
        self.assertEqual(out["token"], NOT_REJECTED)


if __name__ == "__main__":
    unittest.main(verbosity=2)
