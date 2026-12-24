"""Rebuild the frozen abc and RH import closure with no access to older oleans."""
import concurrent.futures as cf
from functools import cache
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess as sp
import sys
import time

HERE = Path(__file__).resolve().parent
LEAN = "6be762c4573d467cf3159beda61a8e74cc269a36"
FLAGS = ["-j2", "-DautoImplicit=false", "-DmaxSynthPendingDepth=3", "-Dlinter.concreteInstances=false"]
ROOTS = ["Theorems.Abc", "Theorems.Riemann"]


def digest(data):
    return hashlib.sha256(data).hexdigest()


def rel(module):
    return Path(*module.split("."))


def environment(src, work):
    tools = Path(sp.check_output(["lean", "--print-prefix"], text=True).strip()).resolve()
    compiler = sp.check_output([tools / "bin/lean", "--version"], text=True).strip()
    if "version 4.37.1," not in compiler or LEAN not in compiler:
        raise ValueError(compiler)
    packages = json.loads((HERE / "dependencies.json").read_text())
    mathlib = work / "packages/mathlib"
    if (mathlib / "lean-toolchain").read_text().strip() != "leanprover/lean4:v4.37.1":
        raise ValueError("wrong mathlib version")
    if json.loads((mathlib / "lake-manifest.json").read_text())["packages"] != packages[1:]:
        raise ValueError("dependency lock mismatch")
    out = work / "oleans"
    out.mkdir(exist_ok=True)
    libs = ["/out"] + [f"/packages/mathlib/.lake/packages/{p['name']}/.lake/build/lib/lean" for p in packages[1:]] + [f"/packages/{p['name']}/.lake/build/lib/lean" for p in packages]
    command = ["bwrap", "--die-with-parent", "--unshare-all", "--ro-bind", "/usr", "/usr",
               "--symlink", "usr/bin", "/bin", "--symlink", "usr/lib", "/lib",
               "--symlink", "usr/lib64", "/lib64", "--dev", "/dev", "--proc", "/proc",
               "--ro-bind", str(tools), "/lean", "--ro-bind", str(work / "packages"), "/packages",
               "--ro-bind", str(src), "/src", "--ro-bind", str(HERE), "/checks",
               "--bind", str(out), "/out", "--chdir", "/", "--clearenv",
               "--setenv", "PATH", "/lean/bin:/usr/bin", "--setenv", "LEAN_PATH", ":".join(libs),
               "--setenv", "HOME", "/out", "--setenv", "TMPDIR", "/out", "--setenv", "LEAN_NUM_THREADS", "2"]
    return command, compiler


def sources(src, work):
    original = json.loads((HERE / "inputs.json").read_text())
    edits = json.loads((HERE / "ports.json").read_text())
    if len(original) != 649 or edits.keys() - original.keys():
        raise ValueError("unexpected source set")
    graph, effective = {}, {}
    for module, expected in original.items():
        name = rel(module).with_suffix(".lean")
        data = (src / name).read_bytes()
        if digest(data) != expected:
            raise ValueError(f"source drift: {name}")
        text = data.decode()
        for old, new in edits.get(module, []):
            if text.count(old) != 1:
                raise ValueError((module, old))
            text = text.replace(old, new)
        if module in edits:
            port = work / "ports" / name
            port.parent.mkdir(exist_ok=True, parents=True)
            port.write_text(text)
        effective[module] = digest(text.encode())
        graph[module] = set(re.findall(r"^import[ \t]+([\w.]+)", text, re.M))
    seen = {"Mathlib"}
    def visit(m):
        if m not in seen:
            seen.add(m)
            for d in graph[m]:
                visit(d)
    for root in ROOTS:
        visit(root)
    if seen != set(original) | {"Mathlib"}:
        raise ValueError("incomplete proof closure")
    return graph, effective, edits


def build(src, work, logs, jobs):
    cmd, compiler = environment(src, work)
    graph, effective, edits = sources(src, work)
    out = work / "oleans"
    journal = logs / "build.jsonl"
    prior = {}
    if journal.exists():
        for row in journal.read_text().splitlines():
            entry = json.loads(row)
            prior[entry["module"]] = entry
    keys = {"Mathlib": digest((HERE / "dependencies.json").read_bytes())}

    @cache
    def depth(m):
        return 1 + max((depth(k) for k, deps in graph.items() if m in deps), default=0)

    def compile_one(m):
        start = time.monotonic()
        file = rel(m).with_suffix(".lean")
        target = file.with_suffix(".olean")
        obj = out / target
        obj.parent.mkdir(parents=True, exist_ok=True)
        key = digest(json.dumps([compiler, FLAGS, effective[m], sorted(keys[k] for k in graph[m])]).encode())
        old = prior.get(m, {})
        if old.get("key") == key and obj.is_file() and digest(obj.read_bytes()) == old["olean"]:
            return old, True
        overlay = []
        if m in edits:
            overlay = ["--ro-bind", str(work / "ports" / file), str(Path("/src") / file)]
        res = sp.run(cmd + overlay + ["lean", *FLAGS, "-R", "/src", "-o", Path("/out") / target,
                                      Path("/src") / file], stdout=sp.PIPE, stderr=sp.STDOUT)
        (logs / (m + ".log")).write_bytes(res.stdout)
        if res.returncode or not obj.is_file() or re.search(rb"uses .sorry.|sorryAx|Lean.ofReduceBool", res.stdout):
            return None, False
        return dict(module=m, source=effective[m], key=key, olean=digest(obj.read_bytes()),
                    seconds=round(time.monotonic()-start, 3)), False

    pending, running, failed = set(graph), {}, []
    with cf.ThreadPoolExecutor(jobs) as pool, journal.open("a") as stream:
        while pending or running:
            if shutil.disk_usage(work).free < 1250000000:
                raise RuntimeError("disk reserve")
            available = int(Path("/proc/meminfo").read_text().split("MemAvailable:")[1].split()[0])
            ready = sorted((m for m in pending if graph[m] <= keys.keys()), key=lambda m: (-depth(m), m))
            cap = jobs if available > 7500000 else 3
            for m in ready[:max(0, cap-len(running))]:
                pending.remove(m)
                running[pool.submit(compile_one, m)] = m
            if not running:
                break
            for task in cf.wait(running, return_when=cf.FIRST_COMPLETED).done:
                m = running.pop(task)
                record, reused = task.result()
                if not record:
                    failed.append(m)
                    print("FAILED", m, flush=True)
                    continue
                keys[m] = record["key"]
                if not reused:
                    print(json.dumps(record), file=stream, flush=True)
                    print(len(keys)-1, m, record["seconds"], flush=True)
    print(len(keys)-1, "passed,", len(failed), "failed,", len(pending), "blocked")
    if failed or pending:
        raise SystemExit(1)


if __name__ == "__main__":
    build(*[Path(s).resolve(strict=True) for s in sys.argv[1:4]], int(sys.argv[4]))
