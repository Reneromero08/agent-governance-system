import pytest

from _lib.experiments import measurements as m
from _tools import measurement_replay as replay


def test_all_original_bytes():
    assert replay.replay() == ({"observer": 16, "picard": 14}, {"observer": 46, "picard": 23})


@pytest.mark.parametrize("style", ["observer", "picard"])
def test_record_is_exclusive_and_ordered(tmp_path, style):
    data = {"b": True, "a": 1.0}
    def save(value, check=True):
        return m.record(tmp_path, "out.json", value, style=style, check=check)
    with pytest.raises(ValueError):
        save(data)
    assert save(data, False) == save(data)
    with pytest.raises(FileExistsError):
        save(data, False)
    for changed in [{"a": 1.0, "b": True}, {"b": 1, "a": 1.0}, {"b": True, "a": 1}]:
        with pytest.raises(ValueError):
            save(changed)
    for malformed in [b'{"a":1,"a":2}', b'{"a":NaN}']:
        with pytest.raises(ValueError):
            m.verify(malformed, data, style=style)
    with pytest.raises(ValueError):
        m.record(tmp_path, "../out.json", data, style=style, check=False)
    assert (tmp_path / "out.json").read_bytes() == m.encode(data, style=style)


def test_index_never_labels_a_changed_measurement_as_matching():
    files = {replay.INDEX: replay.PIN}
    for p, row in replay.registry().items():
        files[p] = row["sha256"]
        files.update(row["outputs"])
    edges = list(replay.links(files))
    assert len(edges) == 69 and all(e["kind"] == "pinned measurement" for e in edges)
    files[edges[0]["target"]] = "0" * 64
    assert sum(e["kind"] == "measurement drift" for e in replay.links(files)) == 1
