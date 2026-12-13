"""Bind blind queues, commission real measurements and score sealed banks.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B study.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 learn a reversible change of representation and Q34 transfer that rule
BRANCH_STATUS: OPEN
OFF_MOONSHOT: anonymous finite panels with binary phase responses, software only
"""
from collections import Counter
from copy import deepcopy
import subprocess
import sys

from labio import HERE, ROOT, check, decode, digest, keep, pin, verified, verify_parent
from blind import METHODS, EDITOR
from devices import device, schedule
from editor import transform
from evaluation import tests, judge, totals
from formalgen import certify_lean_source, extract_locked_skeleton
from geometry import export_memory, import_memory, inspect_episode
from ledger import ident, pack
from loop import Gate, worker
from mixed import after_survey
from reframe import cycle

FIT = "d7bc1e603478ae3306a47ec70dd446d88452cd0c87242709d213119ad233fc7f"
LOCK = "f3606b9c1018d5ed36c127de7fd6009a1fa972b2ac6f75f74edcdfca8021c809"
SOURCES = ("trial.py", "blind.py", "devices.py", "study.py", "Coordinate.lean", "fit.json",
           "editor.holo", "editor.py", "labio.py", "../SHA256SUMS")
GROUPS = ("mixed", "ordinary", "dense")


def certificate():
    code = (ROOT/"Coordinate.lean").read_text()
    skeleton, key = extract_locked_skeleton(code)
    check(key == LOCK and skeleton.count("PROOF_SLOT:") == 4, "Changed theorem")
    result = certify_lean_source(code, original_locked_source=skeleton)
    expected = [f"'Edit.{name}' depends on axioms: [propext, Quot.sound]"
                for name in ("undo", "additive", "commute", "preserves")]
    check(result.passed and result.status == "lean_kernel_verified" and
          result.compiler_output.splitlines() == expected and result.lock_sha256 == key and
          result.certificate_sha256 == digest(code.encode()), "Coordinate proof failed")
    return dict(source=result.certificate_sha256, lock=key, status=result.status, reports=expected)


def prepare(episodes, streams):
    core = verify_parent()
    trained = verified("fit.json", FIT)
    check(core == trained["engine"] and trained["hashes"]["editor.holo"] == EDITOR,
          "Incorrect reader")
    survey = export_memory(episodes)
    payload = dict(survey=survey.decode(), pin=digest(survey), streams=streams,
                   reader=(HERE/"student.holo").read_text(), editor=(ROOT/"editor.holo").read_text())
    proc = subprocess.run([sys.executable, "-B", "-s", str(ROOT/"blind.py")],
                          input=pack(payload), capture_output=True, timeout=240, cwd=ROOT)
    check(proc.returncode == 0, proc.stderr.decode()[-1200:])
    data = decode(proc.stdout)
    check(data["reader"] == trained["reader"] and
          data["tables"]["learned"] == trained["evaluations"][trained["winner"]]["table"] and
          data["tables"]["initial"] == trained["evaluations"][0]["table"], "Lost policy")
    for ep, variants in zip(episodes, data["plans"], strict=True):
        check(set(variants) == set(METHODS), "Wrong comparison")
        obs = ep["survey"]
        for method, s in variants.items():
            if method != "full":
                check(ident(transform(obs, s["trace"])["response"]) == s["frame"], "Wrong transform")
            check(len(s["queue"]) <= 8, "Trial cap")
        check([len(a) for a in variants["conjugate"]["trace"]] ==
              [len(a) for a in variants["learned"]["trace"]], "Unmatched edit cost")
    return dict(**data, survey=digest(survey))


def commission(base, initial, plans, methods):
    devices = {m: [after_survey(d) for d in base] for m in methods}
    queues = {m: [deepcopy(v[m]["queue"]) for v in plans] for m in methods}
    packets = {m: export_memory(initial) for m in methods}
    histories = []
    gate = Gate()
    for stage in range(3):
        eps, pending = {}, []
        for m in methods:
            raw = packets[m]
            eps[m] = import_memory(raw, digest(raw))
            pending.extend(cycle(devices[m], eps[m], queues[m], None, m == "algebra"))
        # Each batch must pass both live checks before any of its words
        # can be carried into a later round. Bound Lean source size.
        for k in range(0, len(pending), 160):
            gate.install(pending[k:k+160])
        packets = {m: export_memory(eps[m]) for m in methods}
        histories.append({m: digest(packets[m]) for m in methods})
        print("Round", stage+1, "certified", len(pending), flush=True)
        if not pending:
            break
    terminal = sum(gate.complete(devices[m], eps[m]) for m in methods)
    check(all(len(ep["trials"]) <= 8 for group in eps.values() for ep in group), "Trial overflow")
    proof = gate.receipt()
    keys = {t["proof"] for ep in eps["learned"] for t in ep["trials"] if t["proof"]}
    # Store the learned arm's bindings in full. All other bindings and
    # kernel sources are regenerated and checked against their digests.
    summary = dict(compiler=proof["compiler"], auditor=proof["auditor"], digest=ident(proof),
                   all_installed=len(proof["installed"]),
                   cases=sum(b["physical"]["cases"] for b in proof["installed"].values()),
                   batches=[dict(source=b["source"], lock=b["lock"], status=b["kernel"],
                                 claims=len(b["claims"])) for b in proof["batches"]],
                   learned={k: proof["installed"][k] for k in sorted(keys)})
    tape = {m: [d.receipt() for d in devices[m]] for m in methods}
    return packets, dict(histories=histories, terminal=terminal, proof=summary, tape=tape)


def assess(cases, raw, key):
    episodes = import_memory(raw, key)
    probes = [device(c) for c in cases]
    query, labels = zip(*(tests(d, ep) for d, ep in zip(probes, episodes, strict=True)), strict=True)
    answers = worker(dict(geometry=raw.decode(), pin=key, queries=query))
    rows = []
    for args in zip(probes, episodes, labels, answers, cases, strict=True):
        d, ep, truth, predictions, case = args
        check(len(d.public) == 1, "Expected one public parity")
        row = judge(d, ep, truth, predictions, dict(case, public_bits=len(d.public)))
        if row["terminal"] == "continue":
            row["terminal"] = "queue spent"
        check(row["false_splits"] == 0 and (not row["sealed"] or row["installed"] == 0),
              "False discovery")
        rows.append(row)
    return rows, ident(answers)


def work(logs, costs, rows):
    return dict(changed=sum(bool(s["trace"]) for s in logs),
                edits=sum(len(s["trace"]) for s in logs),
                inspected=sum(s["inspected"] for s in logs),
                enumerated=sum(s["enumerated"] for s in logs),
                terminal=dict(Counter(s["reason"] for s in logs)),
                drafts=sum(s["generated"] for s in logs),
                pre=sum(s["initial"] for s in logs), post=sum(s["combined"] for s in logs),
                acquisition={k: sum(c[k] for c in costs) for k in ("shots", "pulses")},
                evaluation={k: sum(r["scored_tape"][k] for r in rows) for k in ("shots", "pulses")})


def comparison(a, b):
    gaps = [x-y for x, y in zip(a, b, strict=True)]
    return dict(gap=sum(gaps), wins=sum(x > 0 for x in gaps),
                losses=sum(x < 0 for x in gaps), ties=gaps.count(0))


def summarize(cases, data, receipt, packets, methods):
    answers, rows = {}, {}
    for m in methods:
        rows[m], answers[m] = assess(cases, packets[m], receipt["histories"][-1][m])
    report = {}
    pairs = {}
    for i, case in enumerate(cases):
        attainable = {rows[m][i]["possible"] for m in methods}
        check(len(attainable) == 1, "Methods faced different ceilings")
        if case["kind"] != "dense":
            pairs.setdefault(case["seed"], []).append(attainable.pop())
    check(all(len(v) == 2 and v[0] == v[1] for v in pairs.values()), "Unmatched pair")
    for kind in GROUPS:
        group = {}
        for seal in (False, True):
            ids = [i for i, c in enumerate(cases) if c["kind"] == kind and c["sealed"] == seal]
            ids.sort(key=lambda i: cases[i]["seed"])
            check(len(ids) == (4 if seal else 12)*(1 if kind == "dense" else 3), "Case count")
            arms = {}
            for m in methods:
                part = [rows[m][i] for i in ids]
                cost = work([data["plans"][i][m] for i in ids],
                            [receipt["tape"][m][i] for i in ids], part)
                arms[m] = dict(outcome=totals(part), cost=cost, split=[r["full"] for r in part])
            target = arms["learned"]["split"]
            versus = {m: comparison(target, a["split"]) for m, a in arms.items() if m != "learned"}
            match = sum(data["plans"][i]["learned"]["trace"] ==
                        data["plans"][i]["local"]["trace"] for i in ids)
            group["sealed" if seal else "open"] = dict(arms=arms, versus=versus, local_matches=match,
                seeds=[cases[i]["seed"] for i in ids], possible=[rows["learned"][i]["possible"] for i in ids])
        report[kind] = group
    main = report["mixed"]["open"]
    ordinary = report["ordinary"]["open"]
    useful = all(main["versus"][m]["gap"] > 0 for m in ("initial", "fixed", "conjugate"))
    selective = (main["arms"]["learned"]["cost"]["changed"] >
                 ordinary["arms"]["learned"]["cost"]["changed"] and
                 ordinary["versus"]["fixed"]["gap"] >= 0)
    return dict(groups=report, useful=useful, selective=selective,
                answers=answers, outcomes=ident(rows))


def run(write):
    deps = pin(*SOURCES)
    checked = certificate()
    cases = schedule()
    panels = [device(c) for c in cases]
    initial = [dict(survey=d.survey(), trials=[]) for d in panels]
    data = prepare(initial, [c["stream"] for c in cases])
    record = dict(**data, cases=cases, hashes=deps, change_proof=checked)
    key = keep("proposals.json", record, write)
    print("Queues fixed", key, flush=True)
    packets, receipt = commission(panels, initial, data["plans"], METHODS)
    bank = keep("carry.holo", packets["learned"], write)
    evidence = dict(**receipt, hashes={"proposals.json": key, "carry.holo": bank})
    before = keep("certificates.json", evidence, write)
    print("Banks fixed", before, flush=True)
    scores = summarize(cases, data, receipt, packets, METHODS)
    check(pin(*SOURCES) == deps, "Study changed before scoring")
    scores["hashes"] = {"certificates.json": before}
    print("Scored", keep("scores.json", scores, write), flush=True)
    for kind, group in scores["groups"].items():
        print(kind, {k: v["outcome"]["split"] for k, v in group["open"]["arms"].items()})
    print("Useful", scores["useful"], "Selective", scores["selective"], flush=True)
