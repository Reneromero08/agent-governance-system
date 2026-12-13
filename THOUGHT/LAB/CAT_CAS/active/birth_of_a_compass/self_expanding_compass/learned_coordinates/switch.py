"""Run the learned trigger, its matched control and a fresh interactive panel.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B switch.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 learn a reversible change of representation and Q34 transfer that rule
BRANCH_STATUS: OPEN
OFF_MOONSHOT: anonymous finite panels with binary phase responses, software only
"""
import argparse
from random import Random
import subprocess
import sys

from labio import HERE, ROOT, check, decode, digest, keep, pin, verified, verify_parent
from deploy import RANK_RULE
from devices import device, schedule
from editor import transform
from evaluation import judge, tests, totals
from geometry import export_memory, import_memory, inspect_episode
from ledger import ident, pack
from loop import worker
from rank_trigger import COUNT_FIT, COUNT_RULE
from trial import SOURCES, certificate, commission, comparison, work
from trigger import TRAINED

RANK_FIT = "8f6adf86dec415d2f25e3fb7de9f1409b754830b7861eb43346f3949cd3878ea"
INPUTS = SOURCES+("switch.py", "deploy.py", "newblind.py", "relative.py", "SWITCH.md", "INDEPENDENCE.md",
                  "rank_trigger.py", "trigger.py", "trigger.holo", "trigger.json", "independence.holo",
                  "independence.json", "relative_fit.json", "decorrelated.holo")
POLICIES = ("learned", "count", "alarm", "never", "always", "shuffled", "count_shuffled")


def subjects():
    cases = []
    for c in schedule():
        updated = dict(c, seed=c["seed"]+2000000, stream=c["stream"]+2000)
        cases.append(updated)
        if updated["kind"] == "ordinary":
            cases.append(dict(updated, kind="partial"))
    Random(921521).shuffle(cases)
    return cases


def apparatus(case):
    if case["kind"] != "partial":
        return device(case)
    d = device(dict(case, kind="ordinary"))
    seed = case["seed"]
    i, j, k, l = Random(7400000+seed).sample(range(d.size), 4)
    d.wires = [(a, m ^ (((m >> j) & 1) << i) ^ (((m >> l) & 1) << k)) for a, m in d.wires]
    d.dirt.seed(seed+9288000)
    return d


def prepare(episodes, streams, controls):
    engine = verify_parent()
    trained = verified("relative_fit.json", TRAINED)
    check(engine == trained["engine"], "Engine drift")
    for record, key, label, pkt in (("trigger", COUNT_FIT, "trigger", COUNT_RULE),
                                    ("independence", RANK_FIT, "independence", RANK_RULE)):
        entry = verified(record+".json", key)
        check(entry["hashes"][label+".holo"] == pkt, "Unbound switch")
    raw = export_memory(episodes)
    payload = dict(survey=raw.decode(), pin=digest(raw), streams=streams, controls=controls,
                   reader=(HERE/"student.holo").read_text(), editor=(ROOT/"decorrelated.holo").read_text(),
                   count=(ROOT/"trigger.holo").read_text(), rank=(ROOT/"independence.holo").read_text())
    p = subprocess.run([sys.executable, "-B", "-s", str(ROOT/"deploy.py")], input=pack(payload),
                       capture_output=True, cwd=ROOT, timeout=300)
    check(p.returncode == 0, p.stderr.decode()[-1200:])
    choices = decode(p.stdout)
    check(choices["table"] == trained["decorrelated"]["table"] and
          choices["reader"] == trained["reader"] and
          ident(choices["switches"]) == choices["decision"], "Bad policy")
    for ep, row, plans in zip(episodes, choices["switches"], choices["plans"], strict=True):
        for mode, info in plans.items():
            enabled = row["decisions"]["learned"] == (mode == "learned")
            check(info["invoked"] == enabled and (enabled or info["inspected"] == 0), "Bad invocation")
            check(ident(transform(ep["survey"], info["trace"])["response"]) == info["frame"],
                  "Bad representation")
    return dict(**choices, survey=digest(raw))


def evaluate(cases, raw, key):
    episodes = import_memory(raw, key)
    panels = [apparatus(c) for c in cases]
    query, truth = zip(*(tests(d, ep) for d, ep in zip(panels, episodes, strict=True)), strict=True)
    answers = worker(dict(geometry=raw.decode(), pin=key, queries=query))
    rows = []
    for d, ep, label, response, case in zip(panels, episodes, truth, answers, cases, strict=True):
        r = judge(d, ep, label, response, dict(case, public_bits=len(d.public)))
        if r["terminal"] == "continue":
            r["terminal"] = "queue spent"
        check(not r["false_splits"] and (not r["sealed"] or not r["installed"]), "False positive")
        rows.append(r)
    return rows


def score(cases, choices, receipts, packets):
    rows = {m: evaluate(cases, p, receipts["histories"][-1][m]) for m, p in packets.items()}
    variants = choices["switches"]
    possible = {}
    for i, case in enumerate(cases):
        value = rows["learned"][i]["possible"]
        check(value == rows["other"][i]["possible"] == possible.setdefault(case["seed"], value),
              "Different information limits")
    groups = {}
    for kind in ("ordinary", "partial", "mixed", "dense"):
        group = {}
        for seal in (False, True):
            ids = [i for i, c in enumerate(cases) if c["kind"] == kind and c["sealed"] == seal]
            ids.sort(key=lambda i: cases[i]["seed"])
            check(len(ids) == (4 if seal else 12)*(1 if kind == "dense" else 3), "Case count")
            arms = {}
            for policy in POLICIES:
                chosen, logs, cost = [], [], []
                for i in ids:
                    decision = variants[i]["decisions"]
                    arm = "learned" if decision[policy] == decision["learned"] else "other"
                    chosen.append(rows[arm][i])
                    logs.append(choices["plans"][i][arm])
                    cost.append(receipts["tape"][arm][i])
                arms[policy] = dict(outcome=totals(chosen), cost=work(logs, cost, chosen),
                                    calls=sum(log["invoked"] for log in logs),
                                    split=[r["full"] for r in chosen])
            diff = {p: comparison(arms["learned"]["split"], arm["split"])
                    for p, arm in arms.items() if p != "learned"}
            group["sealed" if seal else "open"] = dict(seeds=[cases[i]["seed"] for i in ids],
                                                       arms=arms, versus=diff)
        groups[kind] = group
    clean = groups["ordinary"]["open"]["arms"]
    mixed = groups["mixed"]["open"]["arms"]
    verdict = {}
    for p in ("learned", "count"):
        verdict[p] = dict(useful=mixed[p]["outcome"]["split"] > mixed["never"]["outcome"]["split"],
                          selective=clean[p]["calls"] < mixed[p]["calls"] and
                          clean[p]["outcome"]["split"] >= clean["never"]["outcome"]["split"])
    return dict(groups=groups, verdict=verdict, outcomes=ident(rows))


def run(write):
    before = pin(*INPUTS)
    proof = certificate()
    cases = subjects()
    devices = [apparatus(c) for c in cases]
    episodes = [dict(survey=d.survey(), trials=[]) for d in devices]
    data = prepare(episodes, [c["stream"] for c in cases], True)
    key = keep("switch_proposals.json", dict(**data, hashes=before, cases=cases, proof=proof), write)
    print("Switch decisions fixed", key, flush=True)
    packets, receipt = commission(devices, episodes, data["plans"], ("learned", "other"))
    bank = keep("switched.holo", packets["learned"], write)
    deps = {"switch_proposals.json": key, "switched.holo": bank}
    evidence = keep("switch_certificates.json", dict(**receipt, hashes=deps), write)
    print("Switch banks fixed", evidence, flush=True)
    result = score(cases, data, receipt, packets)
    check(before == pin(*INPUTS), "Changed sources")
    result["hashes"] = {"switch_certificates.json": evidence}
    print("Switch scores", keep("switch_scores.json", result, write))
    print(result["verdict"])
    for kind, group in result["groups"].items():
        print(kind, {n: (a["calls"], a["outcome"]["split"]) for n, a in group["open"]["arms"].items()})


def live(args):
    certificate()
    check(args.kind != "dense" or args.size == 9, "Use --size 9 for dense panels")
    case = dict(seed=args.seed, size=args.size, kind=args.kind, sealed=args.sealed, stream=args.seed)
    d = apparatus(case)
    start = [dict(survey=d.survey(), trials=[])]
    decision = prepare(start, [case["stream"]], False)
    state = decision["switches"][0]
    queue = decision["plans"][0]["learned"]
    print("Repeatable drafts", state["stable"], "of 16. Independent", state["rank"])
    print("Edit", queue["invoked"], "trace", queue["trace"], "stop", queue["reason"])
    print("Combined independent rank", queue["combined"], "of", state["capacity"])
    packets, receipt = commission([d], start, decision["plans"], ("learned",))
    raw = packets["learned"]
    packet, = import_memory(raw, receipt["histories"][-1]["learned"])
    print("Installed", inspect_episode(packet)["instruments"])
    row, = evaluate([case], raw, digest(raw))
    print("Outcome", row["terminal"], "split", row["full"], "of", row["possible"],
          "attainable. False splits", row["false_splits"])
    print("Acquisition shots", receipt["tape"]["learned"][0]["shots"],
          "evaluation shots", row["scored_tape"]["shots"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    sub.add_parser("check")
    sub.add_parser("record")
    panel = sub.add_parser("live")
    panel.add_argument("--kind", choices=("ordinary", "mixed", "partial", "dense"), default="mixed")
    panel.add_argument("--size", type=int, choices=(6, 9, 11), default=9)
    panel.add_argument("--seed", type=int, default=504716)
    panel.add_argument("--sealed", action="store_true")
    args = parser.parse_args()
    if args.mode == "live":
        live(args)
    else:
        if args.mode == "check":
            for script in ("trigger.py", "rank_trigger.py"):
                subprocess.run([sys.executable, "-B", script, "check"], cwd=ROOT, check=True)
        run(args.mode == "record")
        if args.mode == "check":
            subprocess.run([sys.executable, "-B", "-m", "unittest", "test_switch"], cwd=ROOT, check=True)
