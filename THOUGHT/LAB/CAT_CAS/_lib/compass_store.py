"""Relocated study I/O for the original, digest-pinned measurement codecs.

FRAME: calibration. Use the existing read callback. Original names remain
the keys of signed source maps and of the transitive verification graph.
"""
from . import compass_measurements as codec
from hashlib import sha256
from pathlib import Path
import os
from . import compass_replay as replay
from .compass_measurements import (ADAPTIVE, COMPASS, LIB, ONLINE, RECALL,
                                   parse, relative)
from .compass_paths import physical, recorded


def disk(path):
    return codec.disk(physical(path))


class Measurements(codec.Measurements):
    def __init__(self, read=disk):
        super().__init__(read)


def generate(streams, seed, build, *, read=disk, used_keys=None):
    from . import compass_generation as acquisition
    return acquisition.generate(streams, seed, build, read=read, used_keys=used_keys)


def source(home, name):
    """Resolve a local or sibling name in the journal's original coordinate system."""
    folder = recorded(Path(home).resolve())
    path = Path(os.path.normpath(folder / name))
    if not name or not path.is_relative_to(folder.parent) or os.path.relpath(path, folder) != name:
        raise ValueError(f"Invalid source path: {name}")
    actual = physical(path)
    if actual.resolve() != actual or not actual.is_file():
        raise ValueError(f"Invalid or missing source: {name}")
    return actual


def source_hashes(home, names, *, inherit=None):
    folder = recorded(Path(home).resolve())
    expected = {}
    if inherit is not None:
        parent, hashes = inherit
        previous = recorded(Path(parent).resolve())
        if previous.parent != folder.parent or previous == folder:
            raise ValueError("Expected a sibling experiment")
        for name, digest in hashes.items():
            if not isinstance(digest, str):
                raise ValueError(f"Invalid inherited digest: {name}")
            expected[os.path.relpath(recorded(source(parent, name)), folder)] = digest
    for name in names:
        if name in expected:
            raise ValueError(f"Duplicate source: {name}")
        expected[name] = None
    for name, digest in expected.items():
        value = sha256(source(home, name).read_bytes()).hexdigest()
        if digest is not None and value != digest:
            raise ValueError(f"Inherited source drift: {name}")
        expected[name] = value
    return expected


class Evidence(replay.Evidence):
    def read(self, name, sha):
        raw = source(self.home, name).read_bytes()
        if sha256(raw).hexdigest() != sha or self.pins.setdefault(name, sha) != sha:
            raise ValueError(f"Evidence drift: {name}")
        return raw
