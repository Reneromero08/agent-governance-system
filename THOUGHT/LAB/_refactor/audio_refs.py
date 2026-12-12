"""Check or verify the frozen D02 audio packages after their directory split."""
import argparse
import hashlib
import json
from pathlib import Path
import runpy
import sys
from unittest.mock import patch


LANE = Path("CAT_CAS/dormant_gold/d02_audio_phase_lane")
ROOT = Path(__file__).resolve().parents[1] / LANE
R = Path("recursive_ising_refs")
W = Path("waveform_refs")
SOURCES = {
    "tree": R / "audio_recursive_phase_tree_v1/recursive_phase_tree_reference.py",
    "operator": R / "audio_recursive_wave_operator_v1/recursive_wave_operator_reference.py",
    "loop": W / "audio_catalytic_wave_loop_v1/catalytic_wave_loop_reference.py",
    "ising": R / "audio_recursive_catalytic_ising_v1/recursive_catalytic_ising_reference.py",
    "integrated": W / "audio_integrated_catalytic_computation_v1/integrated_catalytic_computation_reference.py",
    "heldout": R / "audio_catalytic_waveform_ising_heldout_v1/heldout_generalization_reference.py",
    "batch": R / "audio_catalytic_waveform_ising_batch_v1/batch_preoracle_reference.py",
    "v2": R / "audio_catalytic_waveform_ising_v2/successor_machine.py",
}
PINS = {
    "tree": ("RECURSIVE_PHASE_TREE_REFERENCE_RESULTS.json", "source_binding.source_sha256"),
    "operator": ("RECURSIVE_WAVE_OPERATOR_REFERENCE_RESULTS.json", "source_binding.source_sha256"),
    "loop": ("CATALYTIC_WAVE_LOOP_REFERENCE_RESULTS.json", "source_binding.source_sha256"),
    "ising": ("RECURSIVE_CATALYTIC_ISING_REFERENCE_RESULTS.json", "source_binding.sha256"),
    "integrated": ("INTEGRATED_CATALYTIC_COMPUTATION_REFERENCE_RESULTS.json", "source.source_sha256"),
    "heldout": ("HELD_OUT_GENERALIZATION_RESULTS.json", "source.source_sha256"),
    "batch": ("BATCH_PREORACLE_SEAL.json", "execution_source_sha256"),
    "v2": ("SUCCESSOR_FREEZE.json", "machine.successor_source_sha256"),
}
# Module constants expose the paths the original loaders actually selected.
INPUTS = {
    "operator": {"R0_SOURCE": "tree"},
    "loop": {"R1_SOURCE": "operator", "R0_SOURCE": "tree"},
    "ising": {"R0_SOURCE": "tree", "R1_SOURCE": "operator", "R2S_SOURCE": "loop"},
    "integrated": {"R0_SOURCE": "tree", "R2_SOURCE": "loop", "R3_SOURCE": "ising"},
    "heldout": {"PREDECESSOR_SOURCE": "integrated"},
    "batch": {"HELDOUT_SOURCE": "heldout"},
    "v2": {"PREDECESSOR_SOURCE": "integrated"},
}


def bindings():
    for key, fields in INPUTS.items():
        for field, target in fields.items():
            yield SOURCES[key], field, SOURCES[target]


def routes(root):
    """Only the five missing package joins between the two exact parents."""
    result = {}
    for src, _, dst in bindings():
        if src.parent.parent == dst.parent.parent:
            continue
        parent = root / src.parent.parent
        name = dst.parent.name
        old = parent / name
        if old.exists() or old.is_symlink():
            raise ValueError(f"Ambiguous audio package: {old}")
        result[parent, name] = root / dst.parent
    return result


def package_joins(mapping):
    # The frozen scripts use pathlib before importlib sees a spec. Keep the
    # shim in the single-purpose CLI process, never in graph construction.
    original = Path.__truediv__

    def join(parent, part):
        if isinstance(part, str) and (parent, part) in mapping:
            return mapping[parent, part]
        return original(parent, part)

    return patch.object(Path, "__truediv__", join)


def require_hash(path, expected):
    if path.resolve(strict=True) != path or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Unexpected audio source or SHA-256: {path}")


def check_sources(root):
    for key, src in SOURCES.items():
        record, field = PINS[key]
        expected = json.loads((root / src.with_name(record)).read_bytes())
        for part in field.split("."):
            expected = expected[part]
        require_hash(root / src, expected)
    for key, record in (("heldout", "HELD_OUT_INSTANCE_CUSTODY.json"),
                        ("batch", "BATCH_INSTANCE_CUSTODY.json")):
        directory = root / SOURCES[key].parent
        custody = json.loads((directory / record).read_bytes())
        require_hash(directory / f"{key}_instance_freezer.py", custody["freezer_source_sha256"])


def check_inputs(root):
    for key, fields in INPUTS.items():
        module = runpy.run_path(str(root / SOURCES[key]))
        for field, target in fields.items():
            if module[field] != root / SOURCES[target]:
                raise ValueError(f"Wrong audio input: {key}.{field} = {module[field]}")
        if key == "loop":
            parents = module["parent_custody"]()
            if not (parents["r0_exact"] and parents["r1_exact"]):
                raise ValueError("Wave loop parent mismatch")
        elif key == "ising":
            module["parent_custody"]()  # Raises on any mismatch.
        elif key == "integrated":
            if not all(p["pass"] for p in module["parent_custody"]().values()):
                raise ValueError("Integrated parent mismatch")
        elif key == "heldout":
            require_hash(module["PREDECESSOR_SOURCE"], module["PREDECESSOR_SOURCE_SHA256"])
        elif key == "batch":
            require_hash(module["HELDOUT_SOURCE"], module["EXPECTED_HELDOUT_SOURCE_SHA256"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("check", help="check pinned sources and live paths without numerical replay")
    for command in ("verify", "self-test"):
        choices = set(SOURCES) - {"v2"}
        if command == "self-test":
            choices.remove("batch")
        commands.add_parser(command).add_argument("package", choices=sorted(choices))
    args = parser.parse_args()
    sys.dont_write_bytecode = True
    mapping = routes(ROOT)
    check_sources(ROOT)
    with package_joins(mapping):
        if args.command == "check":
            check_inputs(ROOT)
            print(f"{len(SOURCES)} reference sources and 2 freezers match SHA-256, "
                  f"{sum(1 for _ in bindings())} input paths checked, {len(mapping)} package redirects")
        else:
            source = str(ROOT / SOURCES[args.package])
            sys.argv = [source, args.command]
            runpy.run_path(source, run_name="__main__")


if __name__ == "__main__":
    main()
