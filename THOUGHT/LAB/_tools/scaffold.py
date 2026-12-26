"""Prepare one importable Lab starter from shared recipes. Default to a read-only plan."""
from pathlib import Path
import keyword

from _lib.env_paths import lab_root
from _lib.experiments.outputs import create_once
from _refactor.local_paths import local_path
from _tools.templates.run import OUTPUT

RECIPES = {
    "measurement": ("measure", ("measurement.py", "readings.json")),
    "paired": ("compare", ("paired.py", "measurement.py", "example_plan.json", "readings.json")),
    "blind": ("evaluate", ("blind.py", "measurement.py", "readings.json")),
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


def recommendations(kind, relative, like=None):
    from _tools import adapter_links as adapters
    from _tools import compass_profiles as profiles

    # Keep the ordinary preview independent of repository size and graph freshness.
    tips = [(adapters.HASH, "sha256_file")]
    if relative.parts[0] == "CAT_CAS":
        tips.append((adapters.CAT_INPUT, "resolve_input (readers only)"))
    if kind in ("measurement", "proof") and relative.parts[0] in ("CAT_CAS", "EIGEN_HOLO"):
        tips.append(("_lib/verification/interval.py", "certify_interval (measured residual with a proven error bound)"))
    if kind == "proof":
        tips.append((adapters.FORMAL, "kernel"))
        tips.append((adapters.LEAN_NAMES, "declarations (stripped source, navigation only)"))
        if relative.as_posix().startswith(adapters.COMPASS):
            tips.append((adapters.FORMAL, "verify_pair"))
            tips.append((adapters.FORMAL, "exact_checks (declared metrics only)"))
    if kind == "measurement":
        tips.append((adapters.MEASURE, "record (choose the evidence format)"))
        if relative.as_posix().startswith(adapters.COMPASS):
            tips.append((adapters.ACCOUNT, "usage and receipt (sorted compact JSON)"))
    if kind == "figure":
        tips.append((profiles.FIGURES, "Figure (2x DejaVu and byte-exact PNG checks)"))
        if relative.as_posix().startswith(profiles.INSTRUMENTS):
            tips.append((profiles.PANELS, "AngleFigure or InstrumentFigure (check text argument order)"))
    if kind == "paired":
        tips.append(("_lib/experiments/paired.py", "build"))
    if kind == "blind":
        tips.append(("_lib/experiments/blind.py", "grouping, grouped_heldout"))
        tips.append(("_lib/experiments/decisions.py", "evaluate (fixed regret thresholds across grouping axes)"))
    if relative.parts[:2] == ("EIGEN_HOLO", "eigen_buddy"):
        tips.append((adapters.ADAPTER, "residual_adapters (layer output only)"))
    if relative.parts[0] == "QCAT_HOLO":
        tips.append((adapters.HAAR, "check the wave convention before drawing"))
    if relative.as_posix().startswith(adapters.BRIDGE):
        tips.append((adapters.GUEST, "scratch_parent"))
        tips.append((profiles.RECORDS, "telemetry, chained_tape and tape_digest (check seed format)"))
    if relative.as_posix().startswith(profiles.NEO):
        tips.append((profiles.RECORDS, "audit_listing (explicit historical profile)"))
    if relative.as_posix().startswith(adapters.D07.split("/official/")[0] + "/"):
        tips.append((adapters.REVIEW, "check_inventory (saved verdict only)"))
    matches = adapters.for_driver(like) if like is not None else []
    return list(dict.fromkeys(matches + tips))


def scaffold(kind, relative, *, create=False, like=None):
    root = lab_root()
    relative = Path(relative)
    if (len(relative.parts) < 2 or relative.parts[0].startswith("_")
            or any(not p.isidentifier() or keyword.iskeyword(p) for p in relative.parts)):
        raise ValueError("Choose an importable study directory inside a research lane")
    path = local_path(root, relative, require_file=False)
    if not path.parent.is_dir() or path.exists() or path.with_suffix(".py").exists():
        raise ValueError("Choose a new study package with an existing parent and no module collision")
    tips = recommendations(kind, relative, like)
    files = sources(kind)
    if create is True:
        path.mkdir()
        for name, data in files.items():
            create_once(path / name, data)
    elif create is not False:
        raise ValueError("Explicit creation flag required")
    print("Created" if create else "Preview only", relative, *files)
    for module, name in tips:
        print(f"Consider {module} · {name}")
    print(f"Check imports with python -B -m _tools.lab imports {relative}/run.py")
    print(f"Replay after capture with python -E -s -B -m {'.'.join(relative.parts)}.run")
