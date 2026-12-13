"""Offline PCA image round trips without opening a viewer."""
from pathlib import Path
import sys

import pytest


@pytest.mark.parametrize("override", [None, "explicit.holo", "legacy.holo.npz"])
def test_compress_exact_path(tmp_path, monkeypatch, override):
    np = pytest.importorskip("numpy")
    image = pytest.importorskip("PIL.Image")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3]))
    from EIGEN_HOLO.holo.compression.image import holo

    source = tmp_path / "small image.png"
    pixels = np.arange(16 * 16 * 3, dtype=np.uint8).reshape(16, 16, 3)
    image.fromarray(pixels).save(source)
    expected = tmp_path / override if override else source.with_suffix(".holo")
    args = ["holo.py", "compress", str(source), "-k", "4"]
    if override:
        args.extend(["-o", str(expected)])
    monkeypatch.setattr(sys, "argv", args)
    holo.main()
    assert set(tmp_path.iterdir()) == {source, expected}
    restored = holo.HolographicImage.load(expected)
    np.testing.assert_allclose(restored.render_full(), pixels, atol=1)
    with pytest.raises(FileExistsError):
        holo.main()
