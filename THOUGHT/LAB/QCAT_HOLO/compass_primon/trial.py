"""One public freeze, a separate opening, then immutable replay."""

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import resource
import secrets
import subprocess
import sys
from time import perf_counter_ns, process_time_ns


HERE = Path(__file__).resolve().parent
LAB = HERE.parents[1]
GATE = LAB / "_research/gates/compass-primon-design/001.plan.json"
METHODS = ("adaptive", "fixed", "resolve", "pairs", "special")
RNG = "one public catalogue draw and one subsequent private opening"
SOURCES = ("PLAN.md", "designer.py", "catalogues.py", "judge.py", "audit.py", "trial.py")
SEALED = ("trial.json", "trees.json", "planning_host.json")


def encode(x):
    return json.dumps(x, sort_keys=True, separators=(",", ":"), allow_nan=False)


def emit(name, obj, pretty=False):
    with (HERE / name).open("x") as file:
        file.write((json.dumps(obj, sort_keys=True, indent=2, allow_nan=False)
                    if pretty else encode(obj)) + "\n")


def read(name):
    return json.loads((HERE / name).read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def git(*args):
    return subprocess.check_output(["git", *args], cwd=LAB)


def committed(paths):
    for path in paths:
        spec = "HEAD:THOUGHT/LAB/" + path.relative_to(LAB).as_posix()
        if git("show", spec) != path.read_bytes():
            raise RuntimeError(f"unfrozen changes to {path}")


def pins():
    compass = LAB / "CAT_CAS/active/birth_of_a_compass"
    files = [GATE, *(HERE / f for f in SOURCES), HERE.parent / "p0/observer.py",
             HERE.parent / "p0/geometry.py", HERE.parent / "p0/history.py",
             compass / "compass_policy.py", compass / "compass_world.py",
             compass.parent / "birth_of_a_distinction/world.py", LAB / "_lib/formula.py",
             compass / "knowability_engine/conductor/bank.py",
             LAB / "EIGEN_HOLO/holo/container/constellation_v5.py"]
    mechanisms = sorted((HERE.parent / "formalgen_mechanisms").glob("qch0[1-4]*.mechanism.json"))
    assert len(mechanisms) == 4
    return {str(p.relative_to(LAB)): digest(p) for p in files + mechanisms}


def dispatch(mode, data):
    if mode == "catalogue":
        import catalogues
        return list(catalogues.build(**data))
    if mode == "policy":
        import designer
        return [designer.design(**panel) for panel in data]
    if mode == "observe":
        import judge
        return [judge.evaluate(**panel) for panel in data]
    if mode == "audit":
        import audit
        return [audit.check(**panel) for panel in data]
    if mode == "controls":
        import audit
        return audit.controls()
    raise ValueError(mode)


def process(mode, data):
    start = perf_counter_ns()
    packet = encode(data).encode()
    raw = subprocess.check_output([sys.executable, "-B", "-W", "error", __file__, "--worker", mode],
                                  input=packet)
    result, metrics = json.loads(raw)
    metrics.update(wall_ns=perf_counter_ns()-start, input_bytes=len(packet), output_bytes=len(raw))
    return result, metrics


def perform_design(trial):
    book, costs = {}, {}
    for name in trial["holdouts"]:
        catalogue, measure = process("catalogue", dict(panel=name, seed=trial["public_seed"]))
        costs[name] = dict(catalogue=measure)
        designs = {}
        for arm in METHODS:
            payload = [dict(panel=c["public"], method=arm,
                            hints=c["hints"] if arm == "special" else None) for c in catalogue]
            designs[arm], costs[name][arm] = process("policy", payload)
        book[name] = dict(catalogue=catalogue, plans=designs)
    return book, costs


def seal():
    if (HERE / "trial.json").exists() or GATE.with_name("001.result.json").exists():
        raise SystemExit("the public draw has already been used")
    frozen = pins()
    committed([LAB / p for p in frozen])
    assert digest(GATE) == "d17547b70878bb8e61e6ce13ea64fc3a497a62aede7e0b0f88b6fed47d9023a1"
    trial = dict(trial=1, protocol=RNG, source_commit=git("rev-parse", "HEAD").decode().strip(),
                 pins=frozen, holdouts=json.loads(GATE.read_bytes())["holdouts"],
                 public_seed=secrets.token_hex(32), python=sys.version.split()[0])
    emit("trial.json", trial, True)
    book, hosts = perform_design(trial)
    assert pins() == frozen
    emit("trees.json", book)
    emit("planning_host.json", hosts, True)
    print("Frozen public predictions", digest(HERE / "trees.json"))


def acquire(book, seed):
    records, costs, audited = {}, {}, {}
    for name, panel in book.items():
        methods, catalogues = panel["plans"], panel["catalogue"]
        outcomes, costs[name] = {}, {}
        for arm in METHODS:
            # The server has only a sealed tree. It can never call the planner.
            data = [dict(domain=name.split("-")[0], catalog=c, tree=methods[arm][i]["tree"],
                         token=f"{seed}/{name}/{i}") for i, c in enumerate(catalogues)]
            outcomes[arm], costs[name][arm] = process("observe", data)
        records[name] = outcomes
        audit_data = [dict(catalog=c, plans={k: methods[k][i] for k in METHODS},
                           outcomes={k: outcomes[k][i] for k in METHODS})
                      for i, c in enumerate(catalogues)]
        audited[name], costs[name]["audit"] = process("audit", audit_data)
    controls, costs["controls"] = process("controls", None)
    return dict(logs=records, audits=audited, controls=controls), costs


def metrics(observations, design, measurements):
    summary, gates = {}, {}
    for name, rolls in observations["logs"].items():
        checks = observations["audits"][name]
        counts = {arm: [v["counts"]["paid"] for v in rolls[arm]] for arm in METHODS}
        winners = [min(METHODS[1:], key=lambda arm: counts[arm][i]) for i in range(3)]
        envelope = sum(counts[arm][i] for i, arm in enumerate(winners))
        costs = {}
        for arm in METHODS:
            rows = [design[name]["catalogue"], design[name][arm], measurements[name][arm],
                    measurements[name]["audit"]]
            costs[arm] = {
                "diagnostic reads per case": max(r["counts"]["max_reads"] for r in rolls[arm]),
                "total paid batches": sum(counts[arm]),
                "per-arm worker wall seconds": sum(r["wall_ns"] for r in rows)/1e9,
                "per-arm peak RSS MiB": max(r["rss_KiB"] for r in rows)/1024,
            }
        value, fixed = sum(counts["adaptive"]), sum(counts["fixed"])
        assert value <= envelope <= fixed
        # Conservative charge to the retrospective envelope. It gets the best
        # batch count, while all four baseline compilers and executions are priced.
        competitors = [design[name]["catalogue"], measurements[name]["audit"]]
        for arm in METHODS[1:]:
            competitors.extend((design[name][arm], measurements[name][arm]))
        baseline = {
            "diagnostic reads per case": max(costs[a]["diagnostic reads per case"] for a in METHODS[1:]),
            "total paid batches": envelope,
            "per-arm worker wall seconds": sum(r["wall_ns"] for r in competitors)/1e9,
            "per-arm peak RSS MiB": max(r["rss_KiB"] for r in competitors)/1024,
        }
        gates[name] = dict(candidate=dict(value=value, costs=costs["adaptive"]),
                           baseline=dict(value=envelope, costs=baseline),
                           signal=fixed-value, noise=0, valid=True, uncertainty=0)
        totals = {}
        for arm in METHODS:
            count = Counter()
            for item in rolls[arm]:
                count.update(item["counts"])
            count["max_reads"] = costs[arm]["diagnostic reads per case"]
            totals[arm] = dict(count)
        summary[name] = dict(costs=costs, counts=counts, winners=winners,
                             worlds=sum(r["worlds"] for r in checks),
                             abstentions=sum(r["abstentions"] for r in checks),
                             revisions=dict(sum((Counter(r["revision"]) for r in checks), Counter())),
                             totals=totals)
    evidence = dict(plan_sha256=digest(GATE), trials=["cp01-single-opening"], rows=gates)
    return summary, evidence


def open_trial():
    if (HERE / "opening.json").exists() or GATE.with_name("001.result.json").exists():
        raise SystemExit("the opening has already been used")
    trial, book = read("trial.json"), read("trees.json")
    assert pins() == trial["pins"]
    committed([HERE / path for path in SEALED] + [LAB / p for p in trial["pins"]])
    frozen = {key: digest(HERE / key) for key in SEALED}
    seed = secrets.token_hex(32)
    emit("opening.json", dict(commit=git("rev-parse", "HEAD").decode().strip(),
                              public=frozen, seed_sha256=sha256(seed.encode()).hexdigest()), True)
    try:
        data, costs = acquire(book, seed)
        summary, evidence = metrics(data, read("planning_host.json"), costs)
    except BaseException as error:
        emit("failure.json", dict(judge_seed=seed, error=repr(error)), True)
        raise
    assert pins() == trial["pins"] and frozen == {key: digest(HERE / key) for key in SEALED}
    emit("observations.json", data)
    emit("measurement_host.json", costs, True)
    emit("summary.json", summary, True)
    emit("pairs.json", evidence, True)
    release = {name: digest(HERE / name) for name in
               ("opening.json", "observations.json", "measurement_host.json", "summary.json", "pairs.json")}
    emit("release.json", dict(judge_seed=seed, files=release), True)
    report(evidence)


def report(evidence):
    for name, r in evidence["rows"].items():
        print(name, "adaptive", r["candidate"]["value"], "best", r["baseline"]["value"],
              "fixed minus adaptive", r["signal"])


def check():
    trial, release, opening = read("trial.json"), read("release.json"), read("opening.json")
    assert trial["pins"] == pins()
    for name, pinned in trial["pins"].items():
        assert sha256(git("show", trial["source_commit"] + ":THOUGHT/LAB/" + name)).hexdigest() == pinned
    git("merge-base", "--is-ancestor", trial["source_commit"], opening["commit"])
    assert trial["holdouts"] == json.loads(GATE.read_bytes())["holdouts"]
    for name, digest_value in (release["files"] | opening["public"]).items():
        assert digest(HERE / name) == digest_value
    for name in SEALED:
        assert git("show", opening["commit"] + ":THOUGHT/LAB/QCAT_HOLO/compass_primon/" + name) == (HERE / name).read_bytes()
    seed = release["judge_seed"]
    assert sha256(seed.encode()).hexdigest() == opening["seed_sha256"]
    book, _ = perform_design(trial)
    assert book == read("trees.json")
    data, _ = acquire(book, seed)
    assert data == read("observations.json")
    summary, evidence = metrics(data, read("planning_host.json"), read("measurement_host.json"))
    assert summary == read("summary.json") and evidence == read("pairs.json")
    report(evidence)
    print("All trees, measurements, counts, costs, controls and corrections agree")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("assertions required")
    if len(sys.argv) == 3 and sys.argv[1] == "--worker":
        start = process_time_ns()
        result = dispatch(sys.argv[2], json.load(sys.stdin))
        print(encode([result, dict(cpu_ns=process_time_ns()-start,
                                  rss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)]))
    elif sys.argv[1:] == ["--seal"]:
        seal()
    elif sys.argv[1:] == ["--open"]:
        open_trial()
    elif sys.argv[1:] == ["--check"]:
        check()
    else:
        raise SystemExit("use --seal once before committing predictions, --open once, or --check")
