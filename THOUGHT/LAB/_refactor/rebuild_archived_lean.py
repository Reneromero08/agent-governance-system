"""Rebuild B09 one module at a time and check its public theorem audits.

Run from the Lab. Pass an empty managed receipts directory. Resume only a
trusted, interrupted run in the same checkout. Fresh runs ignore all oleans.
"""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tomllib

STAGES = Path("CAT_CAS/baselines/b09_catalytic_register_records/n_stages")
RECEIPT = Path(__file__).with_name("archived_lean_437.json")
PIN = "leanprover/lean4:v4.37.1"
ALLOWED = {"propext", "Classical.choice", "Quot.sound"}
REPORT = re.compile(r"'([^'\n]+)' (?:depends on axioms:\s*\[([^\]]*)\]|does not depend on any axioms)")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inventory():
    items = subprocess.check_output(["git", "ls-files", "-z", "--", STAGES])
    paths = {Path(os.fsdecode(s)) for s in items.split(b"\0") if s}
    roots = {p.parent for p in paths if p.name == "lean-toolchain"}
    projects = {}
    for p in sorted(paths):
        if p.suffix != ".lean":
            continue
        root = next((d for d in p.parents if d in roots), p.parent)
        name = ".".join(p.relative_to(root).with_suffix("").parts)
        modules = projects.setdefault(root, {})
        if name in modules:
            raise ValueError(f"duplicate module {name} in {root}")
        modules[name] = p
    if len(roots) != 30 or len(projects) != 31 or sum(map(len, projects.values())) != 273:
        raise ValueError("archive inventory changed, review coverage before rebuilding")
    for root in roots:
        if (root / "lean-toolchain").read_text().strip() != PIN:
            raise ValueError(f"wrong toolchain in {root}")
        if "AxiomAudit" not in projects[root]:
            raise ValueError(f"missing audit in {root}")
    return projects


def flags(root):
    options = ["-j1", "-DElab.async=false"]
    lake = root / "lakefile.toml"
    if lake.exists():
        config = tomllib.loads(lake.read_text())["leanOptions"]
        for key, value in config.items():
            fields = value.items() if isinstance(value, dict) else [("", value)]
            for suffix, setting in fields:
                name = f"{key}.{suffix}" if suffix else key
                options.append(f"-D{name}={str(setting).lower()}")
    return options + ["-R", "."]


def audit(text, expected):
    results = {}
    for name, deps in REPORT.findall(text):
        names = sorted(deps.replace(",", " ").split())
        if name in results or not set(names) <= ALLOWED:
            raise ValueError(f"duplicate or unapproved dependency for {name}: {names}")
        results[name] = names
    if not expected or sorted(results) != sorted(expected):
        raise ValueError(f"incomplete audit: {set(expected) ^ results.keys()}")
    return results


def order(modules):
    pending = {m: set(re.findall(r"^import[ \t]+([\w.]+)", p.read_text(), re.M))
               for m, p in modules.items()}
    done = set()
    while pending:
        ready = [m for m, deps in pending.items() if deps <= done]
        if not ready:
            raise ValueError(f"unresolved imports: {pending}")
        name = min(ready, key=lambda m: (modules[m].stat().st_size, m))
        yield name, pending.pop(name)
        done.add(name)


def compile_project(root, modules, work, compiler, prior, workers=4):
    out = root.resolve() / ".lake/build/lib/lean"
    defaults = flags(root)
    results = {}
    changes = {}
    objects = {}
    sources = {}
    overrides = {}
    for name, deps in order(modules):
        path = modules[name]
        # The small T1 wrappers have independent theorem bodies. The
        # large individual step proofs keep their single-worker memory bound.
        options = defaults
        if name in {"CatalyticT1.FiveRegM4ParT8", "CatalyticT1.NonVacuity",
                    "CatalyticT1"} or (name == "AxiomAudit" and "CatalyticT1" in modules):
            options = [f"-j{workers}", "-DElab.async=" + str(workers > 1).lower(), *defaults[2:]]
            overrides[name] = options
        local = path.relative_to(root)
        target = out / local.with_suffix(".olean")
        target.parent.mkdir(parents=True, exist_ok=True)
        sources[str(local)] = sha(path)
        stamp = dict(path=str(path), sha256=sources[str(local)], version=compiler,
                     flags=options, deps={d: objects[d] for d in sorted(deps)})
        old = prior.get(str(path), {})
        # Always regenerate #print output, even after an interrupted run.
        if (name != "AxiomAudit" and old.get("exit") == 0
                and all(old.get(k) == v for k, v in stamp.items())
                and target.is_file() and old["olean"] == sha(target)):
            objects[name] = old["olean"]
            continue
        log = work / root.relative_to(STAGES) / (name + ".log")
        log.parent.mkdir(parents=True, exist_ok=True)
        print(path, flush=True)
        with log.open("wb") as stream:
            result = subprocess.run(["lean", *options, "-o", target, local], cwd=root,
                                    env=dict(os.environ, LEAN_PATH=str(out), LEAN_NUM_THREADS=options[0][2:]),
                                    stdout=stream, stderr=subprocess.STDOUT)
        output = log.read_text()
        if (result.returncode or not target.is_file() or sha(path) != stamp["sha256"]
                or re.search(r"sorryAx|uses .sorry.|Lean.ofReduceBool|Lean.trustCompiler", output)):
            raise RuntimeError(f"failed {path}, see {log}")
        if name == "AxiomAudit":
            expected = re.findall(r"^#print axioms (\S+)", path.read_text(), re.M)
            results = audit(output, expected)
            historical = root / "axiom_audit_output.txt"
            if historical.exists():
                baseline = audit(historical.read_text(), expected)
                for theorem, deps in results.items():
                    if deps != baseline[theorem]:
                        old, new = set(baseline[theorem]), set(deps)
                        change = ["+" + key for key in sorted(new - old)]
                        change.extend("-" + key for key in sorted(old - new))
                        changes.setdefault(" ".join(change), []).append(theorem)
                if changes:
                    print(root, sum(map(len, changes.values())), "changed axiom sets", flush=True)
        objects[name] = sha(target)
        with (work / "completions.jsonl").open("a") as journal:
            print(json.dumps(dict(stamp, exit=0, olean=objects[name])), file=journal)
    return dict(flags=defaults, module_options=overrides, sources=sources, audits=len(results),
                axiom_changes=changes, compared_history=(root / "axiom_audit_output.txt").is_file(),
                audit_sha256=hashlib.sha256(json.dumps(results, sort_keys=True).encode()).hexdigest())


def run(args):
    work = args.directory.resolve(strict=True)
    journal = work / "completions.jsonl"
    if not args.resume and any(work.iterdir()):
        raise ValueError("use an empty receipts directory or --resume for your own run")
    prior = {}
    if args.resume:
        for row in journal.read_text().splitlines():
            record = json.loads(row)
            prior[record["path"]] = record
    compiler = subprocess.check_output(["lean", "--version"], text=True).strip()
    if (not compiler.startswith("Lean (version 4.37.1,")
            or "6be762c4573d467cf3159beda61a8e74cc269a36" not in compiler):
        raise ValueError(compiler)
    projects = {str(root.relative_to(STAGES)): compile_project(root, modules, work, compiler, prior)
                for root, modules in inventory().items()}
    receipt = dict(compiler=compiler,
                   changed_axiom_sets=sum(len(names) for p in projects.values()
                                          for names in p["axiom_changes"].values()),
                   modules=sum(len(p["sources"]) for p in projects.values()),
                   audits=sum(p["audits"] for p in projects.values()), projects=projects)
    if receipt["audits"] != 2412 or sum(p["compared_history"] for p in projects.values()) != 26:
        raise ValueError("incomplete audit coverage")
    path = work / RECEIPT.name
    path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    print(f'{receipt["modules"]} modules, {receipt["audits"]} axiom reports, {path}')
    if not args.record and receipt != json.loads(RECEIPT.read_text()):
        raise ValueError("rebuild differs from the checked-in receipt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--resume", action="store_true", help="reuse verified local outputs from a trusted run")
    parser.add_argument("--record", action="store_true", help="produce a candidate without comparing to Git")
    with Path(__file__).open() as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(parser.parse_args())
