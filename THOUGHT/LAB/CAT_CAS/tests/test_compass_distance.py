"""FRAME: calibration. Independent search, paid-only replay and scoring checks."""
from hashlib import sha256
import json

import pytest

from CAT_CAS._lib import compass_distance as distance, compass_distance_scores as scores
from CAT_CAS.tools import audit_compass_distance as audit


def test_grid_keeps_all_ties_including_never_and_uses_exact_rounding():
    loss = {t: [1] * 12 for t in distance.TRAIN}
    for constant, count in ((False, 698), (True, 42)):
        chosen = distance.select(loss, constant)
        assert len(chosen["ties"]) == count
        assert chosen["line"] == (0, 44)
        assert chosen["test"] == [11, 11, 11]
    assert [distance.cutoff((8, 13), t) for t in distance.TEST] == [0, 7, 10]
    assert distance.cutoff((1, 0), 7) == 1


def test_distinct_purchases_preserve_policy_aliases_in_scores():
    fit = json.loads(audit.disk(audit.HOME / "fit.json"))
    menu, routes = distance.policies(fit)
    assert len(routes) == 21
    assert ("split", 0) not in routes
    assert menu[7]["learned"] == menu[7]["wait"] == 7
    positions = {label: index for label, _, _, index, _ in scores.locations(menu, routes)}
    assert len(positions) == 48
    assert positions["3/split/0"] == positions["3/random/0"]


@pytest.mark.parametrize("bad", [[[1, 1]], [[0, True]], [[False, 0]], [[0, 2]], [], [[0, 0], [1, 1]]])
def test_invalid_purchases(bad):
    with pytest.raises(ValueError):
        distance.validate(bad, [0])


def test_future_outcomes_stay_closed_on_a_bad_forecast(monkeypatch):
    opened = []

    def read(path):
        opened.append(path)
        return audit.disk(path)

    fit = json.loads(audit.disk(audit.HOME / "fit.json"))
    monkeypatch.setattr(distance, "fit", lambda *_: fit)
    monkeypatch.setattr(distance, "blind", lambda *_: ([], "bad", {"commitment": "bad"}))
    with pytest.raises(ValueError, match="Replay differs"):
        audit.check(read)
    assert audit.HOME / "observations.jsonl" in opened
    for name in ("records.jsonl", "audit.json", "streams.jsonl", "results.json", "tape.json"):
        assert audit.HOME / name not in opened


def test_full_distance_replay_reproduces_the_negative_result():
    receipt = audit.check()
    assert (receipt["training_queries"], receipt["test_queries"], receipt["groups"]) == (491520, 430080, 48)
    assert receipt["criteria"] == dict(distance=False, useful=False, joint=False, supplied=True)
    assert sha256(audit.encode(receipt)).hexdigest() == audit.AUDIT
