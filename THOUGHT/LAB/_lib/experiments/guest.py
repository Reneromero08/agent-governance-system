"""Replay C-Wall observer boot envelopes offline. Driver-specific checks still apply."""
import math
import re


def read_only_bytes(loads, *, split=False):
    """Check the observer ELF layout and return the mapped read-only size."""
    flags = [["R", "E"], ["RW"]]
    if split is True:
        flags.insert(1, ["R"])
    if type(split) is not bool or [row[6:-1] for row in loads] != flags:
        raise ValueError("Unexpected LOAD permissions")
    end = base = 0x100000
    for row in loads:
        if row[0] != "LOAD" or not all(re.fullmatch(r"0x[0-9a-fA-F]+", x)
                                       for x in [*row[1:6], row[-1]]):
            raise ValueError("Invalid program header")
        offset, start, physical, size, mem = (int(x, 16) for x in row[1:6])
        if (start != physical or start < end or (end == base and start != base)
                or int(row[-1], 16) != 4096 or offset % 4096 or start % 4096
                or not 0 < size <= mem or start + mem > 0x200000):
            raise ValueError("Invalid segment bounds")
        ro = end - base
        end = (start + mem + 4095) & ~4095
    if ro > 61568:
        raise ValueError("Read-only size exceeded")
    return ro


def check_boot(build, *, split=False):
    """Check a recorded build and return its raw serial text for the study parser."""
    if not re.fullmatch("[0-9a-f]{64}", build["elf"]):
        raise ValueError("Invalid ELF digest")
    if type(build["ro"]) is not int or build["ro"] != read_only_bytes(build["loads"], split=split):
        raise ValueError("Wrong read-only size")
    t = build["seconds"]
    if type(t) not in (int, float) or not math.isfinite(t) or t <= 0:
        raise ValueError("Invalid boot time")
    serial = build["serial"]
    if not isinstance(serial, str) or serial.splitlines()[-1:] != ["PASS"]:
        raise ValueError("Incomplete guest serial")
    return serial


def _budget(row):
    stack = row["stack"]
    if (not stack or any(type(x) is not int or x < 0 for x in stack.values())
            or sum(stack.values()) >= 16384):
        raise ValueError("Invalid stack usage")
    if "clean" in row and (type(row["clean"]) is not int or not 0 < row["clean"] <= 256):
        raise ValueError("Invalid clean bound")


def _paired(row, seed, reverse=False):
    if row["seed"] != seed or type(row["seed"]) is not int:
        raise ValueError("Mismatched nested seed")
    _budget(row)
    if not row["paths"] or any(type(x) is not int or not 0 <= x <= 224 for x in row["paths"].values()):
        raise ValueError("Invalid guest path budget")
    if ("counted" in row) == reverse:
        raise ValueError("Wrong counted build coverage")
    yield row["ordinary"]
    if not reverse:
        yield row["counted"]


_FAMILIES = {"vector": ("vector", "scalar"), "tight": ("loop", "compiled"),
             "flags": ("oldloop", "oldcompiled", "loop", "compiled")}


def _builds(row, seed, layout):
    if layout in ("direct", "fuse"):
        _budget(row)
        yield row
    elif layout == "builds":
        if len(row["builds"]) != 2:
            raise ValueError("Expected timing and trace builds")
        for build in row["builds"]:
            _budget(build)
            yield build
    elif layout == "pair":
        yield from _paired(row, seed)
    elif layout in _FAMILIES:
        if set(row) != {"seed", *_FAMILIES[layout]}:
            raise ValueError("Missing or unexpected guest family")
        for key in _FAMILIES[layout]:
            if layout == "vector":
                yield from _paired(row[key], seed)
            else:
                normal, reverse = row[key]
                yield from _paired(normal, seed)
                yield from _paired(reverse, seed, True)
    else:
        raise ValueError("Unknown boot layout")


def replay(data, seeds, *, layout):
    seeds = tuple(seeds)
    rows = data["batches" if layout == "builds" else "boots"]
    if (not seeds or len(set(seeds)) != len(seeds) or len(rows) != len(seeds)
            or not all(type(seed) is int for seed in seeds)):
        raise ValueError("Invalid boot coverage")
    count = 0
    for seed, row in zip(seeds, rows, strict=True):
        if row["seed"] != seed or type(row["seed"]) is not int:
            raise ValueError("Unexpected seed order")
        for build in _builds(row, seed, layout):
            check_boot(build, split=layout == "fuse")
            count += 1
    return count
