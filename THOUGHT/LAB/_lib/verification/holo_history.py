"""Open one audited HFS5 snapshot by generation or commit without changing a cartridge."""
from contextlib import contextmanager
from pathlib import Path
import re
import sys
from types import ModuleType

from _lib.env_paths import lab_root
from _lib.experiments import checked_bytes, inputs
from _lib.verification import require_checks
from _refactor.local_paths import local_path


@contextmanager
def reader(pins):
    """Use only pinned HFS5 Python sources. No plugin build or package initializer."""
    require_checks()
    root = lab_root()
    names = ("spec_v5", "phase_v5", "records_v5", "holo_v5")
    modules = {n: "EIGEN_HOLO/holo/container/" + n + ".py" for n in names}
    sources = {path: pins[path] for path in modules.values()}
    data = inputs(root, sources)
    package = ModuleType("_ags_history_" + str(id(data)))
    prefix = package.__name__
    if any(key == prefix or key.startswith(prefix + ".") for key in sys.modules):
        raise RuntimeError("Reader namespace occupied")
    package.__path__ = []
    loaded = {prefix: package}
    sys.modules[prefix] = package
    try:
        for name, path in modules.items():
            key = prefix + "." + name
            mod = ModuleType(key)
            mod.__package__, mod.__file__ = prefix, str(root / path)
            sys.modules[key] = loaded[key] = mod
            exec(compile(data[path], mod.__file__, "exec"), vars(mod))
        yield loaded[prefix + ".holo_v5"].HoloDriveV5
    finally:
        for key, mod in loaded.items():
            if sys.modules.get(key) is mod:
                sys.modules.pop(key)
        inputs(root, sources)


@contextmanager
def snapshot(root, name, digest, native, *, generation=None, commit_id=None, expected_root=None):
    """Select at most one coordinate. Verify the pinned head AND the selected generation."""
    require_checks()
    if generation is not None and (type(generation) is not int or generation < 0 or commit_id is not None):
        raise ValueError("Use one nonnegative generation or one commit")
    for key in (commit_id, expected_root):
        if key is not None and (not isinstance(key, str) or not re.fullmatch("[0-9a-f]{64}", key)):
            raise ValueError("Expected a full lowercase HFS5 identifier")
    path = local_path(root, name)
    data = checked_bytes(path, digest)
    if not data.startswith(b"HFS5"):
        raise ValueError("Requires an HFS5 cartridge")
    size = len(data)
    del data

    def mount(**options):
        drive, info = native.mount(path, full_audit=True, **options)
        try:
            if (info["full_audit"] is not True or info["version"] != 5 or info["bytes"] != size
                    or info["n_pages"] != len(drive.pages) or type(info["generation"]) is not int
                    or info["generation"] != drive.generation or info["commit_id"] != drive.commit_id
                    or info["commit_id"] != info["super_root_sha256"]
                    or info["commit_id"] != drive.super_root.hex()):
                raise ValueError("Incomplete HFS5 audit")
            return drive, info
        except BaseException:
            drive.close()
            raise

    try:
        selected = generation is not None or commit_id is not None
        if selected:
            head, _ = mount()
            try:
                matches = [v for v in head.list_generations() if
                           (v["generation"] == generation if generation is not None else v["commit_id"] == commit_id)]
                if len(matches) != 1:
                    raise ValueError("Missing or ambiguous generation")
                match, = matches
            finally:
                head.close()
        drive, info = mount(generation=generation, commit_id=commit_id)
        try:
            if selected and any(info[k] != match[k] for k in ("generation", "commit_id", "super_root_sha256")):
                raise ValueError("Selected generation mismatch")
            if expected_root is not None and info["super_root_sha256"] != expected_root:
                raise ValueError("Selected root mismatch")
            yield drive, info
        finally:
            drive.close()
    finally:
        checked_bytes(local_path(root, name), digest)
