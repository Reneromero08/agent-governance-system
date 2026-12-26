"""Exercise the starter using synthetic inputs in the isolated test directory."""
from hashlib import sha256
from pathlib import Path
import subprocess
import sys

import pytest

from _lib import lean_replay
from _lib.experiments import decode
from _refactor.evidence_links import coordinates
from _tools.templates import measurement, proof, run


@pytest.fixture
def examples(tmp_path, monkeypatch):
    for name in [*measurement.SOURCES, proof.SOURCE, "example_plan.json"]:
        (tmp_path / name).write_bytes(Path(run.__file__).with_name(name).read_bytes())
    monkeypatch.setattr(lean_replay, "compiler", lambda v: "lean")
    output = "'fixtureIdentity' does not depend on any axioms\n"
    monkeypatch.setattr(lean_replay, "compile_source",
                        lambda *args: subprocess.CompletedProcess([], 0, output, ""))
    return tmp_path


def test_preview_digests_match_first_capture(examples, capsys):
    run.main(["preview"])
    rows = [line.split() for line in capsys.readouterr().out.splitlines()]
    assert [row[2] for row in rows] == list(run.OUTPUT)
    for _, _, kind, size, _, expected in rows:
        data = run.run(examples, kind, check=False).read_bytes()
        assert (len(data), sha256(data).hexdigest()) == (int(size), expected)
    assert decode((examples / "measurements.json").read_bytes())["measurements"] == {"count": 4, "above": 2}
    assert coordinates((examples / "readings.holo").read_bytes())["sources"] == measurement.SOURCES


@pytest.mark.parametrize("kind", list(run.OUTPUT))
def test_check_never_creates_or_overwrites_and_refuses_drift(examples, kind):
    with pytest.raises(ValueError, match="Missing"):
        run.run(examples, kind)
    path = run.run(examples, kind, check=False)
    data = path.read_bytes()
    assert run.run(examples, kind) == path
    with pytest.raises(FileExistsError):
        run.run(examples, kind, check=False)
    assert path.read_bytes() == data
    path.write_bytes(b"{}")
    with pytest.raises(ValueError):
        run.run(examples, kind)
    assert path.read_bytes() == b"{}"
    (examples / (proof.SOURCE if kind == "proof" else "readings.json")).write_bytes(b"changed")
    with pytest.raises(ValueError, match="Changed input"):
        run.run(examples, kind)


def test_template_directory_never_accepts_capture_or_optimized_verification(tmp_path):
    with pytest.raises(SystemExit) as exc:
        run.main(["measurement", "--capture"])
    assert exc.value.code == 2
    (tmp_path / "measurements.json").symlink_to(tmp_path / "missing")
    with pytest.raises(ValueError, match="redirected"):
        run.run(tmp_path, "measurement", check=False)
    proc = subprocess.run([sys.executable, "-B", "-O", "-m", "_tools.templates.run", "preview"],
                          cwd=Path(run.__file__).resolve().parents[2], capture_output=True)
    assert proc.returncode and b"requires assertions" in proc.stderr and not proc.stdout
