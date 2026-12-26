"""Publish predictions in git before any evaluation of the registered draw."""
import argparse
import json
import resource
import secrets
import subprocess
import sys
import time
from pathlib import Path

from .questions import (HERE, ROOT, COMPASS, PANELS, PIN, generate, public,
                        wire, key, load, save, require)
from .grading import grade, PLAN, publish

DRAW = HERE/"draw.json"
PRED = HERE/"forecasts.json"
LOG = HERE/"forecast_host.json"
TRUTH = HERE/"truth.json"
MEASURE = HERE/"target_host.json"
METHODS = ("formal", "arithmetic", "direct")


def tracked(paths):
    """Check the committed bytes. The working tree can contain unrelated peer work."""
    for path in paths:
        ref = "HEAD:THOUGHT/LAB/" + str(path.relative_to(ROOT))
        require(subprocess.check_output(["git", "show", ref], cwd=ROOT) == path.read_bytes(),
                f"commit first: {path}")


def seals(check_git=False):
    files = [HERE/name for name in (
        "PLAN.md", "library.json", "catalogue.json", "installation.json", "Transfer.lean",
        "build.py", "questions.py", "decision.py", "targets.py", "worker.py", "trial.py", "grading.py")]
    files.extend([PLAN, ROOT/"FORMALGEN/formalgen/lean_certifier.py",
                  ROOT/"FORMALGEN/formalgen/composer.py", ROOT/"FORMALGEN/formalgen/schema.py",
                  ROOT/"FORMALGEN/lean-toolchain", ROOT/"CAT_CAS/_lib/lean/lean-toolchain",
                  ROOT/"FORMALGEN/formalgen/theorem_library.py",
                  COMPASS/"compass_world.py", COMPASS.parent/"birth_of_a_distinction/world.py",
                  ROOT/"_lib/verification/holo_history.py", ROOT/"_tools/holo_history.py",
                  ROOT/"_tools/holo_native.py", ROOT/"_tools/holo_native_sources.json",
                  HERE.parent/"wave11_swarm_and_oracle/qcat_v11_swarm_memory_suite.py"])
    if check_git:
        tracked(files)
    hashes = {str(p.relative_to(ROOT)): key(p.read_bytes()) for p in files}
    for entry in load(HERE/"library.json").values():
        require(key((ROOT/entry["path"]).read_bytes()) == entry["sha256"], "QCH drift")
    install = load(HERE/"installation.json")
    require(install["sha256"] == key((HERE/"catalogue.json").read_bytes()), "installation drift")
    return dict(source=hashes, calibration=PIN)


def call(stage, panel, jobs, path="-"):
    t = time.perf_counter_ns()
    cpu = time.process_time_ns()
    data = wire(jobs)
    proc = subprocess.run([sys.executable, "-B", "-W", "error", "-m",
                           "QCAT_HOLO.wave13_transfer.worker", stage, panel, str(path)],
                          cwd=ROOT, input=data, capture_output=True, timeout=500)
    require(proc.returncode == 0, proc.stderr.decode(errors="replace")[-1600:])
    result = json.loads(proc.stdout)
    log = result["host"]
    log.update(request=len(data), response=len(proc.stdout), jobs=len(jobs),
               elapsed_ns=time.perf_counter_ns()-t, driver_ns=time.process_time_ns()-cpu)
    return result["result"], log


def make_forecasts(seed):
    panels, timing = {}, {}
    for panel in PANELS:
        start = time.perf_counter_ns()
        raw = generate(seed, panel)
        log = {"generation_ns": time.perf_counter_ns()-start}
        data, log["calibrate"] = call("calibrate", panel, raw)
        case = dict(raw=raw, **data)
        for method in METHODS:
            case[method], log[method] = call(method, panel, data["packet"]["jobs"])
        panels[panel], timing[panel] = case, log
        print(panel, "sealed", flush=True)
    return panels, timing


def check_questions():
    draw = load(DRAW)
    require(seals() == draw["seals"], "source drift")
    pred = load(PRED)
    require(set(pred) == set(PANELS), "panel mismatch")
    for panel, p in pred.items():
        jobs = generate(draw["seed"], panel)
        require(p["raw"] == jobs and public(panel, jobs) == (p["packet"], p["calibration_bytes"]),
                "changed public questions")
    return pred


def measure(pred, root):
    root.mkdir()
    truth, logs = {}, {}
    for panel in PANELS:
        q = pred[panel]
        jobs = q["raw"]
        target, log = call("target", panel, jobs, root/"all")
        trace = dict(target=log)
        target["reruns"] = {}
        for method in METHODS:
            indices = [i for i, label in enumerate(q[method]["labels"]) if label == "defer"]
            if indices:
                fallback, trace[method] = call("target", panel, [jobs[i] for i in indices], root/method)
                target["reruns"][method] = dict(indices=indices, **fallback)
        truth[panel], logs[panel] = target, trace
        print(panel, "target + fallbacks checked", flush=True)
    return truth, logs


def run(args):
    start = time.perf_counter_ns()
    if args.forecast:
        require(not any(p.exists() for p in (DRAW, PRED, LOG, TRUTH, MEASURE)), "one draw only")
        pins = seals(check_git=True)
        seed = secrets.token_hex(32)
        save(DRAW, dict(seed=seed, seals=pins, python=sys.version))
        pred, logs = make_forecasts(seed)
        save(PRED, pred, compact=True)
        save(LOG, dict(panels=logs, elapsed_ns=time.perf_counter_ns()-start))
        return
    tracked((DRAW, PRED, LOG))
    pred = check_questions()
    if args.replay:
        rebuilt, _ = make_forecasts(load(DRAW)["seed"])
        require(rebuilt == pred, "prediction drift")
    if args.open or args.replay:
        output = (args.open or args.replay).resolve()
        require(ROOT not in output.parents and not output.exists(), "use fresh managed Scratch")
        truth, logs = measure(pred, output)
        if args.open:
            save(TRUTH, truth, compact=True)
            save(MEASURE, dict(panels=logs, elapsed_ns=time.perf_counter_ns()-start))
        else:
            require(truth == load(TRUTH), "target or fallback drift")
    begin = time.perf_counter_ns()
    cpu = time.process_time_ns()
    scores, pairs = grade(pred, load(TRUTH), load(LOG)["panels"], load(MEASURE)["panels"])
    if args.open:
        save(HERE/"grading_host.json", dict(elapsed_ns=time.perf_counter_ns()-begin,
             cpu_ns=time.process_time_ns()-cpu, peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
    publish(scores, pairs, writing=bool(args.open))
    print("verified", scores["decision"], scores["reasons"])
    for p, r in scores["panels"].items():
        print(p, r["definite"], "definite,", r["wrong"], "wrong,", r["best"],
              f'{r["ratio"]:.2f}x candidate cost')


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--forecast", action="store_true")
    mode.add_argument("--open", type=Path)
    mode.add_argument("--verify", action="store_true", help="recompute grading on saved measurements")
    mode.add_argument("--replay", type=Path, help="live predictions and targets, preserve original timing")
    run(ap.parse_args())
