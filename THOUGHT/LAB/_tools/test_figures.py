from hashlib import sha256

import pytest

from _lib.figures import Figure
from _tools import figure_replay


def test_replay_complete_archived_image():
    assert figure_replay.replay() == figure_replay.PINS["MODES.png"]


def test_compass_profiles_reproduce_both_complete_pngs():
    from _tools import compass_figure_replay as replay
    assert replay.angles() == replay.ANGLES["ANGLES.png"]
    assert replay.bridge() == replay.BRIDGE["BRIDGE290.png"]


def test_color_bold_and_anchor_order_cannot_be_swapped():
    from _lib.compass_figures import AngleFigure, InstrumentFigure
    common = Figure(96, 48, "white")
    angles = AngleFigure(96, 48, "white")
    study = InstrumentFigure(96, 48, "white")
    common.txt(48, 24, "Test", 12, "red", True, "mm")
    angles.txt(48, 24, "Test", 12, "red", True, "mm")
    study.txt(48, 24, "Test", 12, True, "red", "mm")
    common.stroke(0, 40, 80, 40, "green", 1)
    angles.axis(0, 40, 80, 40, "green")
    study.line(0, 40, 80, 40, "green")
    assert common.png() == angles.png() == study.png()


def test_replay_rejects_changed_inputs_before_layout(monkeypatch):
    from _tools import compass_figure_replay as replay
    monkeypatch.setitem(replay.ANGLES, "plot.py", "0" * 64)
    monkeypatch.setattr(replay, "_draw", lambda *_: pytest.fail("layout ran"))
    with pytest.raises(ValueError, match="Changed input"):
        replay.angles()


def test_six_historical_panels_share_the_same_primitives():
    root = figure_replay.ROOT.parent
    for lane in ("blind_period", "hidden_euler", "local_global", "outside_inventory",
                 "picard_compass", "uniform_picard"):
        src = (root / lane / "plot.py").read_bytes()
        start = src.index(b"def font(")
        end = src.index(b"\n", src.index(b"    pen.ellipse", start))
        assert sha256(src[start:end+1]).hexdigest() == (
            "c9364eacb83564df0ec1f511a8c307e946e4487e95797dc3218e63242db1a966")


def test_figure_capture_is_exclusive_and_byte_exact(tmp_path):
    fig = Figure(48, 32)
    fig.rect(0, 0, 20, 20, "white")
    fig.dot(5, 5, 2, "red")
    fig.circle(24, 16, 10, "green")
    fig.stroke(10, 5, 20, 10, "blue")
    fig.txt(22, 18, 3, 9)
    assert fig.image.size == (96, 64)
    path = tmp_path / "test.png"
    with pytest.raises(ValueError):
        fig.record(path)
    assert not path.exists()
    fig.record(path, check=False)
    expected = path.read_bytes()
    fig.record(path)
    with pytest.raises(FileExistsError):
        fig.record(path, check=False)
    fig.dot(40, 27, 3, "blue")
    with pytest.raises(ValueError, match="PNG drift"):
        fig.record(path)
    assert path.read_bytes() == expected
    link = tmp_path / "alias.png"
    link.symlink_to(path)
    with pytest.raises(ValueError, match="direct PNG"):
        fig.record(link)
