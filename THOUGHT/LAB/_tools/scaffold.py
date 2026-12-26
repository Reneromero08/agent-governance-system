"""Prepare one importable Lab starter from shared recipes. Default to a read-only plan."""
from pathlib import Path
import keyword

from _lib.env_paths import lab_root
from _lib.experiments.outputs import create_once
from _refactor.local_paths import local_path
from _tools.templates.run import OUTPUT

RECIPES = {
    "measurement": ("measure", ("measurement.py", "readings.json")),
    "proof": ("prove", ("proof.py", "Identity.lean")),
    "figure": ("render", ("figure.py", "measurement.py", "readings.json")),
    "cartridge": ("cartridge", ("cartridge.py", "measurement.py", "readings.json")),
}


def sources(kind):
    name, files = RECIPES[kind]
    root = Path(__file__).resolve().with_name("templates")
    text = (f'"""Synthetic {kind} starter. Replace example inputs and freeze a plan before research."""\n'
            f'from _lib.experiments.starter import main\nfrom .{kind} import {name}\n\n\n'
            f'if __name__ == "__main__":\n    main(__file__, "{OUTPUT[kind]}", {name})\n')
    return {**{p: local_path(root, p).read_bytes() for p in files}, "run.py": text.encode("ascii")}


def scaffold(kind, relative, *, create=False):
    root = lab_root()
    relative = Path(relative)
    if (len(relative.parts) < 2 or relative.parts[0].startswith("_")
            or any(not p.isidentifier() or keyword.iskeyword(p) for p in relative.parts)):
        raise ValueError("Choose an importable study directory inside a research lane")
    path = local_path(root, relative, require_file=False)
    if not path.parent.is_dir() or path.exists() or path.with_suffix(".py").exists():
        raise ValueError("Choose a new study package with an existing parent and no module collision")
    files = sources(kind)
    if create is True:
        path.mkdir()
        for name, data in files.items():
            create_once(path / name, data)
    elif create is not False:
        raise ValueError("Explicit creation flag required")
    print("Created" if create else "Preview only", relative, *files)
    print(f"Check imports with python -B -m _tools.lab imports {relative}/run.py")
    print(f"Replay after capture with python -E -s -B -m {'.'.join(relative.parts)}.run")
