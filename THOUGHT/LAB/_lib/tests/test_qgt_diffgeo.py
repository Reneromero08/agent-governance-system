"""Tiny offline checks against the actual C bridge, without model imports."""

from pathlib import Path
import runpy
import shutil
import subprocess

import numpy as np
import pytest

LAB = Path(__file__).resolve().parents[2]


@pytest.fixture
def geometry(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(LAB))
    monkeypatch.delenv("THOUGHT_QGT_DIFFGEO", raising=False)
    monkeypatch.setenv("THOUGHT_OUTPUT_DIR", str(tmp_path))
    from _lib import qgt_diffgeo
    return qgt_diffgeo


def test_geometry_native_roundtrip(geometry, tmp_path, monkeypatch):
    if not shutil.which("cc"):
        pytest.skip("needs a C compiler")
    monkeypatch.chdir(tmp_path)
    path = geometry.build_library()
    assert path == tmp_path / "qgt/libdiffgeo.so"
    with pytest.raises(FileExistsError):
        geometry.build_library()
    # Three dimensions and two parameters expose an accidental transpose.
    state = [1, 0, 0]
    derivatives = np.array([[3j, 2], [1, 1j], [0, 0]], dtype=np.complex64)
    np.testing.assert_allclose(geometry.fs_metric(state, derivatives), np.eye(2))
    np.testing.assert_allclose(geometry.berry_curvature(state, derivatives), [[0, -2], [2, 0]])
    phase = geometry.berry_phase([[1, 0], [1, 1], [1, 1j]])
    assert phase == pytest.approx((1 + 1j) / np.sqrt(2))
    assert geometry.berry_phase([[1, 0], [1, 0]]) == pytest.approx(1 + 0j)
    assert geometry.berry_phase([[1, 0], [0, 1]]) == 0j


def test_native_readers_import_without_models(geometry, tmp_path, monkeypatch):
    base = LAB / "FORMULA/baselines/v2_2"
    monkeypatch.chdir(tmp_path)
    readers = {
        "q48_riemann/verify_q48_berry.py": ("compute_berry_curvature_c", geometry.berry_curvature),
        "q48_riemann/verify_q48_battery.py": ("berry_curvature_c", geometry.berry_curvature),
        "q48_riemann/verify_q48_fs.py": ("fs_metric_c", geometry.fs_metric),
        "q51_complex_plane/verify_q51.py": ("berry_phase_c", geometry.berry_phase),
    }
    for script, (alias, function) in readers.items():
        reader = runpy.run_path(str(base / script))
        assert reader[alias] is function
        with pytest.raises(FileNotFoundError, match="Missing QGT bridge"):
            reader["main"]()
        if "phase_angle" in reader:
            assert np.isnan(reader["phase_angle"](0j))
            assert reader["phase_angle"](1j) == pytest.approx(np.pi / 2)


def test_override_missing_and_incompatible(geometry, tmp_path, monkeypatch):
    path = tmp_path / "alternate.so"
    monkeypatch.setenv("THOUGHT_QGT_DIFFGEO", str(path))
    with pytest.raises(FileNotFoundError, match="alternate.so"):
        geometry.berry_phase([[1], [1]])
    if not shutil.which("cc"):
        pytest.skip("needs a C compiler")
    subprocess.run(
        ["cc", "-shared", "-fPIC", "-x", "c", "-", "-o", path], check=True,
        input=b"#include <stddef.h>\nsize_t bridge_complex_size(void) { return 8; }\n",
    )
    with pytest.raises(RuntimeError, match="ComplexDouble ABI"):
        geometry.berry_phase([[1], [1]])


def test_reject_bad_buffers_before_loading(geometry):
    with pytest.raises(ValueError):
        geometry.berry_phase([[1]])
    with pytest.raises(ValueError):
        geometry.berry_curvature([1, 2], [[1]])
    with pytest.raises(ValueError):
        geometry.fs_metric([], [])
