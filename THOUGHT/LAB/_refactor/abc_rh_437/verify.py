"""Run the locked statements, controls, path search and separate kernel replay."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import subprocess as sp
import sys
import shutil
import time

from rebuild import HERE, FLAGS, ROOTS, build, digest, environment, sources
from stream_audit import Audit

sys.path.insert(0, str(HERE.parents[1] / "FORMALGEN"))
from formalgen import lean_certifier as fg

TARGETS = [
    "certifiedABC", "checkedABC", "certifiedRH", "AdelicModel.nonempty",
    "certifiedDirichlet", "certifiedDedekind", "lockedRH_matches",
    "Theorems.abc", "Theorems.abc_explicit", "Theorems.abc_finite", "Theorems.abc_int",
    "Theorems.riemannHypothesis", "Theorems.generalizedRiemannHypothesis",
    "Theorems.extendedRiemannHypothesis", "Theorems.extendedRiemannHypothesis_entire",
    "Theorems.exists_continuation_dedekindZeta",
]
COMPASS = ["aligned", "residual", "loss", "repair", "indistinguishable"]


def invoke(cmd, log, bad=None):
    result = sp.run(cmd, input=bad, stdout=sp.PIPE, stderr=sp.STDOUT)
    log.write_bytes(result.stdout)
    output = result.stdout.decode()
    if (result.returncode == 0) != (bad is None):
        raise RuntimeError(log.name, result.returncode, output[-1800:])
    return output


def independent(cmd, logs, work):
    sha = hashlib.sha256()
    audit = Audit()
    size = 0
    start = time.monotonic()
    # This con-ron requires a regular file. Bind the completed export read-only.
    path = work / "proofs.ndjson"
    with path.open("wb") as out, (logs / "export.log").open("wb") as err:
        with sp.Popen(cmd + ["leanexport", "Verify", "--", *TARGETS], stdout=sp.PIPE, stderr=err) as exp:
            try:
                while chunk := exp.stdout.read(1048576):
                    if shutil.disk_usage(work).free < 1250000000:
                        raise RuntimeError("disk reserve")
                    sha.update(chunk)
                    audit.feed(chunk)
                    size += len(chunk)
                    out.write(chunk)
            finally:
                exp.stdout.close()
            if exp.wait() != 0 or (logs / "export.log").stat().st_size:
                raise RuntimeError("export diagnostic or failure")
    stream = audit.finish(TARGETS)
    print("Exported", size, "bytes", sha.hexdigest(), flush=True)
    with (logs / "kernel.log").open("wb") as log:
        sp.run(cmd + ["--ro-bind", str(path), "/proofs.ndjson", "con-ron", "--verified",
                      "--jobs=12", "--progress=30000", "/proofs.ndjson"],
               stdout=log, stderr=sp.STDOUT, check=True)
    with path.open("rb") as checked:
        if hashlib.file_digest(checked, "sha256").digest() != sha.digest():
            raise RuntimeError("export changed during replay")
    msg = (logs / "kernel.log").read_text()
    hit = re.search(r"accepted (\d+) declarations \(--verified\)", msg)
    if not hit or int(hit[1]) < len(TARGETS):
        raise RuntimeError(msg[-600:])
    print(hit.group(), flush=True)
    return dict(roots=TARGETS, stream=stream, checker="con-ron --verified", declarations=int(hit[1]),
                seconds=round(time.monotonic() - start, 2), bytes=size, sha256=sha.hexdigest())


def main(src, work, logs, jobs):
    build(src, work, logs, jobs)
    cmd, compiler = environment(src, work)
    graph, effective, edits = sources(src, work)
    tools = Path(sp.check_output(["lean", "--print-prefix"], text=True).strip()) / "bin"
    if fg.pinned_lean_version() != "4.37.1" or not fg._verify_lean_binary(str(tools / "lean"), "4.37.1"):
        raise ValueError("FormalGen version mismatch")
    lean = cmd + ["lean", "-j2", "-R", "/checks"]
    for name in ("Locked", "Verify", "Compass"):
        issues = fg.audit_lean_certificate((HERE / (name + ".lean")).read_text())
        if issues:
            raise ValueError(name, issues)
    if invoke(lean + ["-o", "/out/Locked.olean", "/checks/Locked.lean"], logs / "locked.log").strip():
        raise ValueError("unexpected target compiler diagnostics")
    reports = {}
    for name, names in (("Verify", TARGETS), ("Compass", COMPASS)):
        msg = invoke(lean + ["-o", f"/out/{name}.olean", f"/checks/{name}.lean"], logs / (name + ".log"))
        seen, errors = fg._parse_axiom_output(msg)
        if errors or seen != names:
            raise ValueError(name, seen, errors)
        reports[name] = msg.strip().splitlines()
        print(msg, flush=True)

    def negative(which):
        if which == "exponent":
            source = (HERE / "Verify.lean").read_text().split("theorem certifiedRH")[0]
            bad = source.replace("(1 + ε)", "(1 - ε)").replace(
                "fun _ h => Theorems.abc h", "fun ε h => Theorems.abc (ε := ε) h")
            expect = ("1 - ε", "1 + ε")
        else:
            source = (HERE / "Locked.lean").read_text().split("theorem lockedRH_matches")[0]
            bad = source.replace("1 / 2", "1 / 3") + "example : LockedRH := Theorems.riemannHypothesis\n"
            bad = bad.replace("import Mathlib", "import Theorems.Riemann").replace("LockedRH", "WrongRH")
            expect = ("WrongRH", "RiemannHypothesis")
        err = invoke(lean + ["--stdin"], logs / (which + ".log"), bad.encode())
        if "type mismatch" not in err.lower() or any(s not in err for s in expect) or err.count("error") != 1:
            raise ValueError(which, err[:1200])
        return dict(test=which, source_sha256=digest(bad.encode()), rejection=err.strip().splitlines())

    with ThreadPoolExecutor(3) as pool:
        controls = [pool.submit(negative, k) for k in ("exponent", "line")]
        paths = invoke(lean + ["/checks/Trace.lean"], logs / "paths.log").strip().splitlines()
        if len(paths) != 2:
            raise ValueError(paths)
        for root, path in zip(["Theorems.abc", "Theorems.riemannHypothesis"], paths):
            if not path.startswith(root + " -> ") or not path.endswith(" -> AdelicModel.nonempty"):
                raise ValueError(path)
        controls = [future.result() for future in controls]
    print(paths, flush=True)
    manifest = {m: sorted(deps) for m, deps in graph.items()}
    receipt = dict(compiler=compiler, formalgen=fg.pinned_lean_version(), roots=ROOTS,
                   files=len(graph), ported=len(edits), flags=FLAGS, axiom_reports=reports,
                   controls=controls, proof_paths=paths,
                   effective_sha256={m: effective[m] for m in sorted(edits)},
                   graph_sha256=digest(json.dumps(manifest, sort_keys=True).encode()),
                   file_sha256={f.name: digest(f.read_bytes()) for f in sorted(HERE.iterdir())
                                if f.suffix in {".lean", ".py", ".json"} and f.name != "receipt.json"},
                   binaries={f: digest((tools / f).read_bytes()) for f in ["lean", "leanexport", "con-ron"]},
                   formalgen_checker_sha256=digest(Path(fg.__file__).read_bytes()))
    (logs / "lean.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n")
    receipt["independent"] = independent(cmd, logs, work)
    (logs / "receipt.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main(*[Path(s).resolve(strict=True) for s in sys.argv[1:4]], int(sys.argv[4]))
