"""Synthetic CPU checks for the RAVQ image benchmark and individual archives."""
from importlib import import_module
from pathlib import Path

import pytest


@pytest.fixture
def sample(tmp_path, monkeypatch):
    np = pytest.importorskip("numpy")
    image = pytest.importorskip("PIL.Image")
    pytest.importorskip("sklearn")
    from threadpoolctl import threadpool_limits

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3]))
    codec = import_module("EIGEN_HOLO.holo.compression.extensions.01_ravq_holonet.ravq_holonet")
    source = tmp_path / "input photo.png"
    pixels = np.random.default_rng(7).integers(0, 256, (128, 256, 3), dtype=np.uint8)
    image.fromarray(pixels).save(source)
    # Keep the small synthetic fits single-threaded and isolate legacy NumPy seeding.
    state = np.random.get_state()
    try:
        with threadpool_limits(limits=1):
            yield codec, source, tmp_path / "test results"
    finally:
        np.random.set_state(state)


def test_benchmark_archives_are_distinct_and_readable(sample):
    codec, source, directory = sample
    original = source.read_bytes()
    results = codec.main(["--image", str(source), "--output-dir", str(directory)])
    expected = {f"{mode}_ck{coarse}_fk{fine}.holo"
                for mode in ("hvq", "ravq") for coarse in (16, 32, 64) for fine in (4, 8)}
    expected.update(f"flat_{n}.holo" for n in (64, 128, 256, 512))
    assert len(results) == 16
    assert {entry["config"] + ".holo" for entry in results} == expected
    assert {path.name for path in directory.iterdir()} == expected
    assert set(source.parent.iterdir()) == {source, directory}
    assert source.read_bytes() == original
    reader = codec.RAVQCompressor()
    assert reader._load_native(directory / "hvq_ck16_fk4.holo")["use_fine"].all()
    assert not reader._load_native(directory / "ravq_ck16_fk4.holo")["use_fine"].all()
    assert reader.render_flat(directory / "flat_512.holo").shape == (128, 256, 3)
    with pytest.raises(FileExistsError):
        codec.run_benchmark(source, directory)


def test_preflight_refuses_late_collisions_and_input_directory(sample):
    codec, source, directory = sample
    with pytest.raises(ValueError, match="separate"):
        codec.run_benchmark(source, source.parent)
    directory.mkdir()
    last = directory / "flat_512.holo"
    last.write_bytes(b"retain")
    with pytest.raises(FileExistsError, match="flat_512"):
        codec.run_benchmark(source, directory)
    assert list(directory.iterdir()) == [last]
    assert last.read_bytes() == b"retain"


def test_individual_codec_paths_and_no_overwrite(sample):
    codec, source, directory = sample
    rc = codec.RAVQCompressor()
    for method, args, suffix in (
        (rc.compress, (2, 1, 2), ".ravq.holo"),
        (rc.compress_flat_vq, (2, 2), ".flatvq2.holo"),
    ):
        default_path = source.with_suffix(suffix)
        assert method(source, *args) == str(default_path)
        explicit = directory / ("custom" + suffix)
        assert method(source, *args, output_path=explicit) == str(explicit)
        original = explicit.read_bytes()
        with pytest.raises(FileExistsError):
            method(source, *args, output_path=explicit)
        assert explicit.read_bytes() == original
    assert all(path.suffix == ".holo" for path in directory.iterdir())
