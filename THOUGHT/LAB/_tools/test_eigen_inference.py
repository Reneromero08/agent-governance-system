from unittest.mock import patch

import pytest

from _lib import eigen_inference as shared
from _tools import eigen_parity as replay


def test_all_reviewed_kernels_match_including_isolated_nodes_and_returned_tapes():
    assert replay.check() == {"scorers": 7, "extractors": 4, "vectors": 48, "scores": 160}


def test_changed_parameters_and_result_are_rejected():
    with patch.object(shared, "_B2", 0.0), pytest.raises(ValueError, match="Coefficient drift"):
        replay.check()
    with patch.object(shared, "distilled_score_v3", return_value=0.0), pytest.raises(ValueError, match="score"):
        replay.check()


def test_feature_order_and_walk_policy_are_explicit():
    seen = []
    def policy(g, u, forward, rng, *, n_walks):
        seen.append((u, forward, rng, n_walks))
        return (1.0, 3.0) if forward else (2.0, 4.0)
    row = shared.local_features_v3(replay.Probe(), 5, None, flux=policy, n_walks=7)
    assert row == [0.0] * 10 + [1.0, 2.0, 3.0, 4.0]
    assert seen == [(5, True, None, 7), (5, False, None, 7)]
    with pytest.raises(TypeError):
        shared.local_features_v3(replay.Probe(), 0, None)
    for size in (13, 15):
        with pytest.raises(ValueError, match="14 features"):
            shared.distilled_score_v3([0.0] * size)
