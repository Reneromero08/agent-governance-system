"""Provenance for one standalone study invocation. No model or network dependencies."""
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
import platform
import subprocess


def _git(directory, *args):
    try:
        return subprocess.check_output(
            ["git", "--no-optional-locks", *args], cwd=directory, stderr=subprocess.DEVNULL, timeout=5
        ).decode().strip()
    except (OSError, subprocess.SubprocessError, UnicodeError):
        return None


def _digest(value):
    # Preserve mapping order too. Several studies iterate in insertion order.
    return sha256(json.dumps(value, ensure_ascii=False, separators=(",", ":"),
                             allow_nan=False).encode("utf-8")).hexdigest()


class RunRecord:
    def __init__(self, script):
        self.script = Path(script).resolve()
        self.commit = _git(self.script.parent, "rev-parse", "HEAD")
        self.source_hash = sha256(self.script.read_bytes()).hexdigest()
        self.models = {}
        self.inputs = {}
        self.parameters = {}
        self.seeds = {}

    def load(self, factory, name):
        model = factory(name)
        try:
            config = model[0].auto_model.config
        except (AttributeError, IndexError, KeyError, TypeError):
            config = None
        self.models[name] = {"source": "local", "revision": getattr(config, "_commit_hash", None)}
        return model

    def service(self, name):
        self.models[name] = {"source": "service", "revision": None}
        return name

    def seed(self, value):
        key = str(int(value))
        self.seeds[key] = self.seeds.get(key, 0) + 1
        return value

    def parameter(self, name, value):
        self.parameters[name] = value
        return value

    def write(self, destination, result, **options):
        if "_provenance" in result:
            raise ValueError("Result already contains provenance")
        packages = {}
        for package in ("numpy", "scipy", "torch", "sentence-transformers", "transformers"):
            try:
                packages[package] = version(package)
            except PackageNotFoundError:
                continue
        source = self.script
        status = _git(source.parent, "status", "--porcelain", "--", source.name)
        metadata = {
            "schema": 1,
            "saved_utc": datetime.now(timezone.utc).isoformat(),
            "git_commit_at_start": self.commit,
            "script": _git(source.parent, "ls-files", "--full-name", "--", source.name) or source.name,
            "script_sha256_at_start": self.source_hash,
            "script_dirty_at_save": None if status is None else bool(status),
            "python": platform.python_version(),
            "packages": packages,
            "models": self.models,
            "parameters": self.parameters,
            "inputs": self.inputs,
            "ordered_inputs_sha256": _digest(self.inputs),
            "numpy_seed_counts": self.seeds,
        }
        # Serialize first. Even a failed conversion must not reserve the filename.
        body = json.dumps({**result, "_provenance": metadata}, indent=2, **options)
        with Path(destination).open("x", encoding="utf-8") as stream:
            stream.write(body)
