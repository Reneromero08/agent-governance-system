"""The Wall's grouped records must have live sources and matching passages."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import record_health as health  # noqa: E402


def test_grouped_report_requires_the_passage(tmp_path, monkeypatch):
    monkeypatch.setattr(health, "REP", tmp_path)
    name, marker = health.GROUPED[217]
    report = tmp_path / name
    report.write_text("Unrelated experiment")
    assert 217 not in health.report_routes({215})[0]
    report.write_text(marker)
    assert health.report_routes({215})[0][217] == name
    assert 217 not in health.report_routes({215, 217})[0]


def test_native_report_needs_both_sources(tmp_path, monkeypatch):
    monkeypatch.setattr(health, "REP", tmp_path)
    monkeypatch.setattr(health, "EXP", tmp_path)
    (tmp_path / "REPORT_E231_WMUL.md").write_text("e231_traj.c and e231_wmul.c")
    (tmp_path / "hw").mkdir()
    (tmp_path / "hw/e231_wmul.c").touch()
    assert not health.report_routes({231})[1]
    (tmp_path / "hw/e231_traj.c").touch()
    assert 231 in health.report_routes({231})[1]


def test_report_hash_tracks_content_not_checkout_time(tmp_path, monkeypatch):
    monkeypatch.setattr(health, "REP", tmp_path)
    report = tmp_path / "REPORT_E235_CNOT.md"
    report.write_text("one")
    original = health.report_digest()
    report.touch()
    assert original == health.report_digest()
    report.write_text("two")
    assert original != health.report_digest()
