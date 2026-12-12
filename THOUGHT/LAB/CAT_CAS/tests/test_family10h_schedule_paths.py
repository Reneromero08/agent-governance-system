"""Offline regression checks for D07 schedule readers and package-local writers."""
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import pytest

CC = Path(__file__).resolve().parents[1]
D07 = CC / "dormant_gold/d07_pmu_carrier_tomography"
SEGMENTED = "family10h_relation_spatial_pair_readout_v1_1_segmented"
OFFICIAL = D07 / "official" / SEGMENTED
TSV = "RELATION_SPATIAL_PUBLIC_SCHEDULE.tsv"
DATA = CC / "data/family10h_dumps"
STORED = DATA / "official" / SEGMENTED / TSV
PACKAGES = [
    ("family10h_primary_minus_sham_differential_v1", "primary_minus_sham_differential_public"),
    ("family10h_primary_minus_sham_local_paired_differential_v1", "local_paired_differential_public"),
]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path, monkeypatch):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, path.stem, mod)
    spec.loader.exec_module(mod)
    return mod


def test_manifest_inputs(monkeypatch):
    monkeypatch.syspath_prepend(str(CC.parent))
    from CAT_CAS._lib.paths import resolve_path

    originals = json.loads((CC / "control/path_aliases.json").read_text())
    redirects = json.loads((CC / "_lib/family10h_schedule_aliases.json").read_text())
    shared = {CC / name for name in redirects.values()}
    assert len(shared) == 6
    checked = 0
    for old, moved in originals.items():
        if CC / moved not in shared and moved not in redirects:
            continue
        logical = CC / old
        if logical.name == TSV:
            expected = logical.with_suffix(".sha256").read_text().strip()
            manifest = json.loads(logical.with_suffix(".json").read_text())
            assert expected == manifest["expanded_schedule_file_sha256"]
        else:
            manifest, = logical.parent.parent.glob("*SCHEDULE_MANIFEST.json")
            variant = json.loads(manifest.read_text())["variants"][logical.stem]
            assert logical == manifest.parent / variant["path"]
            expected = variant["sha256"]
        for path in (logical, CC / moved):
            assert digest(resolve_path(path)) == expected
        checked += 1
    assert checked == 36


def test_readers_and_standalone_packages(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(CC.parent))
    targets = [OFFICIAL / "relation_spatial_target.py"]
    targets.extend(sorted((D07 / "screens").glob("*/generated_source/relation_spatial_target.py")))
    assert len(targets) == 16
    local = tmp_path / TSV
    local.write_bytes(b"independent local input")
    for script in targets:
        load(script.with_name("relation_spatial_public.py"), monkeypatch)
        reader = load(script, monkeypatch)
        schedule = reader._resolve_d07_tsv(script.parent / TSV)
        assert digest(schedule) == (script.parent / TSV).with_suffix(".sha256").read_text().strip()
        assert reader._resolve_d07_tsv(local) == local
        absent = tmp_path / "missing" / TSV
        assert reader._resolve_d07_tsv(absent) == absent


@pytest.mark.parametrize("directory,module", PACKAGES)
def test_differential_roundtrip(directory, module, tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(CC.parent))
    package = D07 / "screens" / directory
    reader = load(package / (module + ".py"), monkeypatch)
    assert reader.segmented_package_root() == OFFICIAL
    before = digest(STORED)
    expected = json.loads((package / reader.SCHEDULE_MANIFEST_FILENAME).read_text())
    monkeypatch.setattr(reader, "carrier_state_root", lambda: package.parent)
    monkeypatch.setattr(reader, "package_root", lambda: tmp_path)
    generated = reader.freeze_schedules()
    assert generated["variants"] == expected["variants"]
    assert len(generated["variants"]) == 10
    for item in generated["variants"].values():
        path = tmp_path / item["path"]
        assert path.resolve().is_relative_to(tmp_path.resolve())
        assert digest(path) == item["sha256"]
    assert len({(tmp_path / v["path"]).stat().st_ino for v in generated["variants"].values()}) == 10
    assert digest(STORED) == before


def test_official_writer_uses_local_destination(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(CC.parent))
    monkeypatch.syspath_prepend(str(OFFICIAL))
    for name in ("relation_spatial_public", "relation_spatial_adjudication",
                 "relation_spatial_physical_adjudication"):
        load(OFFICIAL / (name + ".py"), monkeypatch)
    runner = load(OFFICIAL / "run_relation_spatial_pair_readout.py", monkeypatch)
    assert runner.SCHEDULE_TSV == OFFICIAL / TSV
    assert runner.SCHEDULE_TSV.resolve() != STORED
    assert runner._resolve_d07_tsv(runner.SCHEDULE_TSV) == STORED
    grammar = json.loads((OFFICIAL / "RELATION_GRAMMAR.json").read_text())
    schedule = runner.pub.build_schedule(grammar)
    output = tmp_path / TSV
    runner.pub.write_schedule_tsv(schedule, output)
    assert runner.pub.validate_tsv(output, schedule)["passed"]
    assert digest(output) == digest(STORED)
