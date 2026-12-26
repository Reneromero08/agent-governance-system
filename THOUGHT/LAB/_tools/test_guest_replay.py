from copy import deepcopy
from pathlib import PurePosixPath

import pytest

from _lib.experiments import guest, decode, inputs
from _tools import guest_replay as cli


def sample(layout):
    driver, meta = next((d, m) for d, m in cli.registry().items() if m["layout"] == layout)
    path = str(PurePosixPath(driver).with_name(meta["capture"]))
    return decode(inputs(cli.lab_root(), {path: meta["sha256"]})[path])["boots"][0]


def test_all_pinned_captures_and_launcher(monkeypatch):
    assert cli.verify() == (29, 132, 318)
    indexed = {cli.INDEX: cli.PIN, cli.LAUNCH: cli.LAUNCH_PIN}
    indexed.update((d, v["driver"]) for d, v in cli.registry().items())
    edges = list(cli.links(indexed))
    assert len(edges) == 58
    assert sum(x["kind"] == "pinned launcher" for x in edges) == 29
    monkeypatch.setattr(cli, "LAUNCH_PIN", "f" * 64)
    assert not any(x["kind"] == "pinned launcher" for x in cli.links(indexed))
    with pytest.raises(ValueError):
        cli.verify()


def test_budget_and_permissions():
    split = sample("fuse")
    assert guest.check_boot(split, split=True) == split["serial"]
    with pytest.raises(ValueError):
        guest.check_boot(split)
    row = sample("direct")
    for change in ({"seconds": float("nan")}, {"seconds": True}, {"serial": "FAIL"},
                   {"ro": 1}, {"stack": {"f": 16384}}, {"elf": "missing"}):
        with pytest.raises(ValueError):
            guest.replay({"boots": [row | change]}, [row["seed"]], layout="direct")
    for index, bad in ((2, "0x00100000"), (5, "0x200000"), (6, "RWE")):
        build = deepcopy(row)
        build["loads"][-1][index] = bad
        with pytest.raises(ValueError):
            guest.check_boot(build)


def test_nested_controls():
    row = sample("flags")
    seed = row["seed"]
    for seeds in ([seed, seed], [seed + 1], []):
        with pytest.raises(ValueError):
            guest.replay({"boots": [row]}, seeds, layout="flags")
    row["loop"][1]["counted"] = row["loop"][0]["counted"]
    with pytest.raises(ValueError, match="counted"):
        guest.replay({"boots": [row]}, [seed], layout="flags")
    with pytest.raises(ValueError):
        cli._source(PurePosixPath("driver.py"), "../other/entry.S")
