"""Live theorem reuse, separate from measured mechanisms and point certificates.

python3 -B -m FORMALGEN.formalgen.theorem_library --show wave11.bulk_quorum_survival_bound
A lookup shows a statement, never a new experiment or kernel verdict.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess

from . import lean_certifier as lc

ROOT = Path(__file__).resolve().parents[2]
QCH = ROOT / "QCAT_HOLO/wave13_transfer"
INDEX_HASH = "a9b37c31f7f9a53dcf2ad3fcdb97b2520491c7c69479d9a1484317ffd5f50504"
MANIFEST = "59577c031fdcc4500746d2e8ddcb67c5415f42bd06ce42c12711281affdd3495"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def hashed(path: Path, digest: str) -> str:
    raw = path.read_bytes()
    require(sha256(raw).hexdigest() == digest, f"source drift: {path}")
    return raw.decode("utf8")


def _split_type(statement):
    """Preserve Lean's entire type. Hypotheses inside an implication stay in the body."""
    depth = 0
    for i, c in enumerate(statement):
        depth += int(c in "({[⦃") - int(c in ")}]⦄")
        if c == ":" and depth == 0:
            return {"binders": statement[:i].strip(), "proposition": statement[i+1:].strip()}
    raise ValueError(f"no result type: {statement[:140]}")


class TheoremLibrary:
    """A pinned, read-only module provider. Only trusted Lab Lean programs belong here."""

    def __init__(self):
        self.manifest = json.loads(hashed(QCH / "library.json", MANIFEST))
        require(lc.pinned_lean_version() == "4.37.1", "unexpected FormalGen toolchain")

    def unit(self, module):
        entry = self.manifest[module]
        src = hashed(ROOT / entry["path"], entry["sha256"])
        # The old ten display commands do not cover supporting theorems.
        # FormalGen will query every public declaration itself.
        base = re.sub(r"(?m)^#print axioms [\w.']+[ \t]*$", "", src)
        adapted = base
        if module in {"wave1", "wave3"}:
            # Bind only the historical implicit dimension in these vector constructors.
            adapted, count = re.subn(r"(?m)^  \| cons : (?=(?:Bool|Prod Int Int) -> (?:BVec|R2Vec) d ->)",
                                     "  | cons : {d : Nat} -> ", base)
            require(count == (1 if module == "wave1" else 2), "constructor drift")
        return base, "set_option autoImplicit false\n" + adapted

    @staticmethod
    def _names(src):
        stripped = lc._strip_comments_and_strings(src)
        require(not lc._PRINT_AXIOMS_RE.search(stripped), "automatic coverage required")
        names = lc._declared_theorems(stripped)
        require(names and len(set(names)) == len(names), "missing or repeated theorem")
        return names

    def certify(self, modules, extra=""):
        """Recheck selected sources and new trusted lemmas in one FormalGen invocation."""
        require(modules and len(set(modules)) == len(modules), "select distinct modules")
        src = "\n".join(self.unit(m)[1] for m in modules) + "\n" + extra
        names = self._names(src)
        result = lc.certify_lean_source(src, timeout_seconds=240)
        require(result.passed and result.status == "lean_kernel_verified" and
                result.lean_binary_available and not result.audit_errors and
                result.certificate_sha256 == sha256(src.encode()).hexdigest(),
                (result.audit_errors, result.compiler_output[:1000]))
        seen, errors = lc._parse_axiom_output(result.compiler_output)
        require(not errors and sorted(seen) == sorted(names), "missing axiom reports")
        return dict(certificate=result.certificate_sha256, public=names,
                    kernel=result.status, source_bytes=len(src.encode()),
                    axiom_report=sha256(result.compiler_output.encode()).hexdigest())

    @staticmethod
    def _types(source, names):
        # Run only against the hash-pinned modules, never client strings.
        binary = lc.find_lean_binary()
        require(binary is not None, "live pinned Lean required")
        commands = "\n".join(f"#check {name}" for name in names)
        run = subprocess.run([binary, "-DwarningAsError=true", "--stdin"],
                             input=source + "\n" + commands + "\n", text=True,
                             capture_output=True, timeout=240)
        require(run.returncode == 0 and not run.stderr, (run.stderr + run.stdout)[:600])
        rows = {}
        for line in run.stdout.splitlines():
            if not line.strip():
                continue
            if line[0].isspace() and rows:
                rows[current] += " " + line.strip()
            else:
                current, _, rest = line.partition(" ")
                require(current in names and current not in rows, f"unexpected type: {line[:180]}")
                rows[current] = rest
        require(list(rows) == names, "type coverage")
        return {k: _split_type(v) for k, v in rows.items()}

    def inspect(self, module):
        entry = self.manifest[module]
        proof = self.certify([module])
        base, adapted = self.unit(module)
        names = proof.pop("public")
        types = self._types(base, names)
        if module in {"wave1", "wave3"}:
            require(types == self._types(adapted, names), "explicit dimension changed a public type")
        entries = {}
        for name in names:
            short = name.rsplit(".", 1)[-1]
            require(short not in entries, "ambiguous theorem")
            entries[short] = dict(lean=name, named=short in entry["named"], **types[name])
        require(sum(int(e["named"]) for e in entries.values()) == len(entry["named"]) == 10,
                "ten selected declarations required")
        return dict(source=entry["sha256"], proof=proof, theorems=entries)

    def lookup(self, identifier):
        module, name = identifier.split(".", 1)
        entry = self.manifest[module]
        hashed(ROOT / entry["path"], entry["sha256"])
        catalogue = json.loads(hashed(QCH / "catalogue.json", INDEX_HASH))
        require(catalogue[module]["source"] == entry["sha256"], "stale catalogue")
        return catalogue[module]["theorems"][name]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    opt = p.add_mutually_exclusive_group(required=True)
    opt.add_argument("--show", metavar="MODULE.THEOREM")
    opt.add_argument("--verify", metavar="MODULE_OR_all")
    opt.add_argument("--list", action="store_true")
    args = p.parse_args()
    lib = TheoremLibrary()
    if args.show:
        print(json.dumps(lib.lookup(args.show), ensure_ascii=False, indent=2))
    elif args.verify:
        modules = lib.manifest if args.verify == "all" else [args.verify]
        index = json.loads(hashed(QCH / "catalogue.json", INDEX_HASH))
        for m in modules:
            current = lib.inspect(m)
            require(current == index[m], m + " catalogue mismatch")
            print(m, len(current["theorems"]), current["proof"]["kernel"])
    else:
        for m, entry in lib.manifest.items():
            for name in entry["named"]:
                print(m + "." + name)


if __name__ == "__main__":
    main()
