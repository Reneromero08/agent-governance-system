"""Read-only Compass HFS4 and HFS5 audits with the original CatOS and Eigen HOLO readers."""
from contextlib import contextmanager
from importlib.util import spec_from_file_location, module_from_spec
from pathlib import Path
import subprocess
import sys
import tempfile
from types import ModuleType

from _lib.env_paths import lab_root
from _lib.experiments import checked_bytes, inputs
from _lib.verification import require_checks
from _refactor.local_paths import local_path


def _build(parent):
    folder = Path(parent).resolve(strict=True)
    fs = subprocess.check_output(["stat", "-f", "-c", "%T", "--", str(folder)], text=True).strip()
    if (not folder.is_dir() or fs in ("tmpfs", "ramfs") or folder.is_relative_to(lab_root().parents[1])):
        raise ValueError("Use disk-backed Scratch outside the repository")
    return Path(tempfile.mkdtemp(prefix="native-holo-", dir=folder))


@contextmanager
def readers(pins, scratch):
    """Load only the pinned container modules. Compile the C reader in an empty directory."""
    require_checks()
    root = lab_root()
    inputs(root, pins)
    build = _build(scratch)
    package = "_ags_" + build.name.replace("-", "_")
    if any(n == package or n.startswith(package + ".") for n in sys.modules):
        raise RuntimeError("Reader namespace is busy")
    namespace = ModuleType(package)
    namespace.__path__ = []
    sys.modules[package] = namespace
    loaded = {}
    try:
        for relative, pin in pins.items():
            if not relative.endswith(".py"):
                continue
            path = local_path(root, relative)
            checked_bytes(path, pin)
            name = package + "." + path.stem
            spec = spec_from_file_location(name, path)
            module = module_from_spec(spec)
            sys.modules[name] = loaded[path.stem] = module
            spec.loader.exec_module(module)
        v4 = loaded["holo_drive_v4"]
        plugin = v4.TorusV4Plugin(v4.build_torus_v4_plugin(build))
        inputs(root, pins)
        yield {"HFS4": (v4.HoloDriveV4, {"plugin": plugin}),
               "HFS5": (loaded["holo_v5"].HoloDriveV5, {})}
        inputs(root, pins)
    finally:
        for name in loaded:
            sys.modules.pop(package + "." + name, None)
        sys.modules.pop(package, None)


def audit(root, name, magic, digest, native):
    path = local_path(root, name)
    data = checked_bytes(path, digest)
    if magic not in ("HFS4", "HFS5") or data[:4] != magic.encode("ascii"):
        raise ValueError("Unexpected HOLO format")
    reader, kwargs = native[magic]
    drive, info = reader.mount(path, full_audit=True, **kwargs)
    try:
        if (info["full_audit"] is not True or info["bytes"] != len(data)
                or info["n_pages"] != len(drive.pages)):
            raise ValueError("Incomplete native audit")
        if magic == "HFS5" and info["version"] != 5:
            raise ValueError("Wrong reader version")
        key = "merkle_root" if magic == "HFS4" else "super_root_sha256"
        result = dict(format=magic, sha256=digest, root=info[key], pages=info["n_pages"])
    finally:
        drive.close()
    checked_bytes(local_path(root, name), digest)
    return result
