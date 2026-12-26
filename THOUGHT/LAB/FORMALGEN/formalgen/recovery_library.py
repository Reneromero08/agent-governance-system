"""Pinned extension to FormalGen's read-only QCH library.

The historical Wave 13 manifest, catalogue, lookup and receipt remain sealed.
"""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path

from .theorem_library import TheoremLibrary, ROOT, hashed, require

HERE = Path(__file__).resolve().parent
CATALOGUE = HERE / "recovery_catalogue.json"
CATALOGUE_SHA256 = "bacf20bc4b333a133d6c9b54db1b4a9e8f122ad44520484f38dcb11013b994ad"
DIARY = ROOT / "QCAT_HOLO/q57_recovery/exp32/diary.py"
DIARY_SHA256 = "790c35d491edce7850ac1ea4664654c3efa4403be1c84fc2ecf74afb2ac136b9"

MODULES = {
    "flagged": {
        "path": "FORMALGEN/formalgen/FlaggedRecovery.lean",
        "sha256": "c7842463ebbda98c8bdfc1cb5793531476ea6559ab0786615d34ad9297f34c10",
        "named": ["fixed_marginal_gap"],
    },
    "diary": {
        "path": "FORMALGEN/formalgen/Recovery.lean",
        "sha256": "2c750dee8d18a617bb06582b266e2d9cc914dcb9ebc8e03c7fcbaead5e7885af",
        "named": ["original_ceiling", "repaired_channel"],
    },
    "stream": {
        "path": "FORMALGEN/formalgen/SequentialRecovery.lean",
        "sha256": "ffb0fcc7165970e4612d42e63015325c440f9e6adb50ac0ed678565cfdfcd03f",
        "named": ["sequential_support"],
    },
}


class RecoveryLibrary(TheoremLibrary):
    """Use the existing source loader, declaration audit and live kernel contract."""

    def __init__(self):
        super().__init__()
        require(MODULES.keys().isdisjoint(self.manifest), "recovery module name collision")
        self.manifest.update(MODULES)

    def inspect(self, module):
        if module not in MODULES:
            return super().inspect(module)
        proof = self.certify([module])
        names = proof.pop("public")
        entry = self.manifest[module]
        types = self._types(self.unit(module)[1], names)
        rows = {}
        for name, typ in types.items():
            short = name.rsplit(".", 1)[-1]
            require(short not in rows, "ambiguous result")
            rows[short] = dict(lean=name, named=short in entry["named"], **typ)
        require(set(entry["named"]) <= rows.keys(), "missing primary result")
        return dict(source=entry["sha256"], proof=proof, theorems=rows)

    def lookup(self, identifier):
        module, name = identifier.split(".", 1)
        if module not in MODULES:
            return super().lookup(identifier)
        entry = self.manifest[module]
        hashed(ROOT/entry["path"], entry["sha256"])
        catalog = json.loads(hashed(CATALOGUE, CATALOGUE_SHA256))
        require(catalog[module]["source"] == entry["sha256"], "stale recovery catalogue")
        return catalog[module]["theorems"][name]

    def verify(self):
        catalogue = json.loads(hashed(CATALOGUE, CATALOGUE_SHA256))
        require(catalogue.keys() == MODULES.keys(), "unexpected module set")
        for name in MODULES:
            require(self.inspect(name) == catalogue[name], f"{name} theorem metadata changed")
        joint = self.certify(list(MODULES))
        expected = [t["lean"] for item in catalogue.values() for t in item["theorems"].values()]
        require(sorted(joint["public"]) == sorted(expected), "joint declaration mismatch")
        return dict(lean="4.37.1", catalogue=sha256(CATALOGUE.read_bytes()).hexdigest(),
                    primary=[f"{m}.{n}" for m, e in MODULES.items() for n in e["named"]],
                    **joint)
