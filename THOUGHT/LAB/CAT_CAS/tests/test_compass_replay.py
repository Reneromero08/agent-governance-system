"""FRAME: calibration. Verify shared predictions against two historical journals."""
from hashlib import sha256
from itertools import product
import json
import sys

import pytest

from CAT_CAS._lib import compass_beliefs as model
from CAT_CAS._lib.compass_replay import buyer, journal, ordered_rows, public_rules
from CAT_CAS._lib.compass_store import Evidence, source_hashes
from CAT_CAS._lib.compass_paths import HOME, study
from CAT_CAS.tools import replay_partial_trust as partial


def test_vote_thresholds_and_single_purchase():
    assert [model.vote(n) for n in (0, 112, 113, 143, 144, 256)] == [0, 0, None, None, 1, 1]
    for n in (-1, 257):
        with pytest.raises(ValueError):
            model.vote(n)
    assert model.visible([128] * 48) is None
    with pytest.raises(ValueError):
        model.visible([0] * 64)
    buy = buyer([65] * 64, 2)
    assert buy(1) == 191
    with pytest.raises(ValueError):
        buy(2)


def test_integer_forecasts_and_refresh_preserve_ties():
    from CAT_CAS.active.birth_of_a_compass.studies.memory.prior_revision import beliefs as original

    rules = model.Rules(0x238176594fed)
    assert rules.words == original.translations(0x238176594fed)
    assert rules.predict(model.BASE).dispute() == 0
    weights = model.BASE
    for j in model.SITES:
        bit = j % 2
        updated = rules.update(weights, j, bit)
        assert updated == original.update(weights, rules.words, j, bit)
        weights = model.mix(updated)
        assert weights == original.mix(updated)
        for answer in (None, 0, 1):
            a = rules.predict(weights, answer)
            b = original.predict(weights, rules.words, answer)
            assert (a.numerators, a.denominator) == (b.numerators, b.denominator)
    assert model.reference(model.BASE) == 0
    for mode in ("partial", "decoy", "current"):
        prior = rules.forecast(mode, model.initialize(mode, model.BASE), 0)
        assert all(n * 2 == prior.prediction.denominator for n in prior.prediction.numerators)
    with pytest.raises(ValueError):
        rules.update(weights, 0, None)


def test_source_inheritance_checks_and_rebases_every_parent_input():
    home = partial.HOME
    parent = HOME / study("strategy_audit")
    inherited = json.loads((parent / "fit.json").read_bytes())["hashes"]
    names = ["PROTOCOL.md", "surfaces.py", "../strategy_audit/records.jsonl"]
    actual = source_hashes(home, names, inherit=(parent, inherited))
    assert actual == json.loads((home / "tape.json").read_bytes())["hashes"]
    assert len(actual) == 62
    inherited["arena.py"] = "0" * 64
    with pytest.raises(ValueError, match="drift"):
        source_hashes(home, names, inherit=(parent, inherited))


def test_reject_escaping_duplicate_and_changed_inputs(tmp_path):
    home = tmp_path / "experiment"
    home.mkdir()
    f = home / "data"
    f.write_bytes(b"first")
    for name in ("../../outside", str(f), "./data", "../experiment/data", "missing"):
        with pytest.raises(ValueError):
            source_hashes(home, [name])
    with pytest.raises(ValueError, match="Duplicate"):
        source_hashes(home, ["data", "data"])
    e = Evidence(home)
    e.sources(source_hashes(home, ["data"]))
    with pytest.raises(ValueError, match="differs"):
        e.compare("data", b"different")
    f.write_bytes(b"second")
    with pytest.raises(ValueError, match="drift"):
        e.verify()


def test_journal_rejects_missing_extra_and_reordered_sensors():
    rows = [dict(s=2, i=i) for i in range(2)]
    for bad in (rows[1:], rows + rows, rows[::-1]):
        with pytest.raises(ValueError):
            list(ordered_rows(journal(bad), [(2, 0), (2, 1)]))


def test_recompute_prior_revision_decisions():
    """Use recorded inputs and truths. Recompute every paid call and posterior summary."""
    home = partial.HOME.parent / "prior_revision"
    e = Evidence(home)
    report = json.loads(e.read("results.json", "3a970585f2be7fdb9d3b745b10a76f2661dbf90c42d458e4c23e3bb7f060d963"))
    e.sources(report["sha256"])
    raw = e.read("records.jsonl", report["records_sha256"])
    states, plans, rows = {}, {}, []
    calls = 0

    def summary(w, plan):
        mass = sum(w)
        return [w.index(max(w)), *((10**9 * w[j] + mass // 2) // mass for j in (plan["a"], plan["b"], -1))]

    # This older journal groups all sixteen streams under each sensor.
    order = ((s, i) for i, s in product(range(96), range(16)))
    for row in ordered_rows(raw, order):
        i, s = row["i"], row["s"]
        if i == 0:
            plans[s] = partial.schedule(s)
            states[s] = model.BASE
        rules = public_rules(row["zero"], int(row["public"], 16))
        if i < 16:
            truth = row["train"][0]
            n = buyer(row["zero"], truth)(row["q"])
            states[s] = rules.update(states[s], row["q"], model.vote(n))
            row["train"] = [truth, n, *summary(states[s], plans[s])]
        else:
            for arm, run in row["arms"].items():
                run["calls"] = {}
                for mode in ("frozen", "cumulative", "adaptive", "random"):
                    key = s, arm, mode
                    w = states.get(key, states[s])
                    prior = model.mix(w) if mode in ("adaptive", "random") else w
                    j = row["q"] if mode == "random" else rules.predict(prior).dispute()
                    n = buyer(row["zero"], run["truth"])(j)
                    post = rules.update(prior, j, model.vote(n))
                    states[key] = w if mode == "frozen" else post
                    run["calls"][mode] = [j, n, *summary(post, plans[s])]
                    calls += 1
        rows.append(row)
    assert calls == 20480
    assert journal(rows) == raw
    e.verify()


def test_partial_replay_without_generator_imports():
    path = list(sys.path)
    loaded = set(sys.modules)
    forecasts, report = partial.check()
    assert sys.path == path
    new = set(sys.modules) - loaded
    assert not new.intersection({"arena", "surfaces", "tracker", "beliefs", "trust", "shift_world"})
    assert not any(n.endswith((".surfaces", ".arena", ".trust", ".shift_world")) for n in new)
    assert sha256(report).hexdigest() == partial.REPORT
    assert len(forecasts.splitlines()) == 2560
    assert json.loads(report)["counts"]["purchases"] == 23040
