"""Compass file protocol for new drivers, compatible with peel227 and bound235."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess

from _lib.experiments import decode, _validate_keys
from _lib.experiments.outputs import create_once
from _refactor.local_paths import local_path


def need(condition, message):
    if not condition:
        raise ValueError(message)


def digest(raw):
    return sha256(raw).hexdigest()


def encoded(data):
    """Match the sorted, indented ASCII result format including its final LF."""
    _validate_keys(data)
    return (json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("ascii")


def mode(argv=None):
    parser = argparse.ArgumentParser(allow_abbrev=False)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--write", action="store_true")
    group.add_argument("--check", action="store_true")
    return parser.parse_args(argv).write


class Files:
    """Bind paths to one directory. Use one immutable Git revision for all locked reads."""

    def __init__(self, root):
        self.root = Path(root).absolute()
        need(self.root.resolve(strict=True) == self.root and self.root.is_dir(), "Redirected root")
        self.revision = self._git("rev-parse", "--verify", "HEAD^{commit}").decode().strip()
        self.prefix = self._git("rev-parse", "--show-prefix").decode().removesuffix("\n")

    def _git(self, *args):
        return subprocess.check_output(["git", "--no-optional-locks", *args], cwd=self.root)

    def lock(self, name):
        path = local_path(self.root, name)
        key = path.relative_to(self.root).as_posix()
        data = path.read_bytes()
        original = self._git("cat-file", "blob", f"{self.revision}:{self.prefix}{key}")
        need(data == original, f"Changed input {name} at {self.revision}")
        return data

    def load(self, name):
        return decode(self.lock(name))

    def pins(self, *names):
        need(names and len(set(names)) == len(names), "Expected distinct input names")
        return {name: digest(self.lock(name)) for name in names}

    def verify(self, pins):
        need(self.pins(*pins) == pins, "Changed source pins")

    def save(self, name, data, write=False):
        need(type(write) is bool and isinstance(data, bytes), "Expected bytes and a boolean capture flag")
        path = local_path(self.root, name, require_file=not write)
        if write:
            create_once(path, data)
        need(local_path(self.root, name).read_bytes() == data, f"Replay mismatch for {name}")
