"""Read-only cost ledger and independent decision checks. No policy or judge imports."""

from collections import Counter, defaultdict
from graphlib import CycleError, TopologicalSorter
from hashlib import sha256
import json
from math import exp
from pathlib import Path


HERE = Path(__file__).resolve().parent
ARMS = ("adaptive", "fixed", "resolve", "pairs", "special")


def read(name):
    return json.loads((HERE / name).read_bytes())


def priority_certificate(rows, tree, priority=None):
    """Post-trial diagnostic. Does one order reproduce this policy with constant skips?"""
    columns = list(range(len(rows[0])))
    constraints = set()

    def visit(group, node):
        if "answer" in node:
            return 0
        chosen = node["probe"]
        active = [j for j in columns if len({r[j] for r in group}) > 1]
        assert chosen in active
        constraints.update((chosen, j) for j in active if j != chosen)
        assert set(node["then"]) == {str(r[chosen]) for r in group}
        return 1 + sum(visit([r for r in group if str(r[chosen]) == value], child)
                       for value, child in node["then"].items())

    nodes = visit(rows, tree)
    graph = TopologicalSorter({j: set() for j in columns})
    for before, after in sorted(constraints):
        graph.add(after, before)
    try:
        witness = list(graph.static_order())
    except CycleError as cycle:
        if priority is not None:
            raise AssertionError("proposed priority cannot reproduce this tree") from cycle
        return dict(branches=nodes, constraints=len(constraints), cycle=cycle.args[1])
    for order in [witness] + ([] if priority is None else [priority]):
        assert sorted(order) == columns
        assert all(order.index(i) < order.index(j) for i, j in constraints)
    return dict(branches=nodes, constraints=len(constraints), witness=witness, priority=priority)


def inspect_log(cat, model, log):
    # Work only from the public matrix, anonymous row keys and paid transcript.
    table, actions = cat["public"]["rows"], cat["public"]["actions"]
    classes = defaultdict(set)
    for row, action in zip(table, actions, strict=True):
        classes[tuple(row)].add(action)
    assert sorted(i for i, _, _ in log["records"]) == list(range(len(table)))
    refs = len(log["calibration"])
    checked = Counter(references=refs, max_reads=0)
    for i, receipt, answer in log["records"]:
        pool = list(range(len(table)))
        node = model["tree"]
        checked["max_reads"] = max(checked["max_reads"], len(receipt))
        for j, value, raw in receipt:
            assert node["probe"] == j and table[i][j] == value
            hist = Counter(table[k][j] for k in pool)
            assert {str(v): n for v, n in hist.items()} == node["forecast"]
            checked["modal_hits"] += int(min(hist, key=lambda v: (-hist[v], v)) == value)
            pool = [k for k in pool if table[k][j] == value]
            node = node["then"][str(value)]
            checked["probes"] += 1
        assert i in pool and node["answer"] == answer
        if answer == "?":
            # A complete matching signature with opposite required action
            # exists for every remaining hypothesis.
            assert all(len(classes[tuple(table[k])]) == 2 for k in pool)
            checked["abstentions"] += 1
        else:
            assert all(actions[k] == answer for k in pool)
            checked["resolved"] += 1
    checked["paid"] = checked["probes"] + refs
    assert checked["probes"] == model["cost"]
    for key in ("references", "max_reads", "modal_hits", "probes", "paid"):
        assert checked[key] == log["counts"].get(key, 0)
    return checked


def compute():
    if not __debug__:
        raise SystemExit("assertions required")
    for filename, digest in (read("opening.json")["public"] | read("release.json")["files"]).items():
        assert sha256((HERE / filename).read_bytes()).hexdigest() == digest
    plans, observed = read("trees.json"), read("observations.json")
    design, actual = read("planning_host.json"), read("measurement_host.json")
    summaries, verdict = read("summary.json"), read("pairs.json")["rows"]
    totals, correction, per_panel, certificates = defaultdict(Counter), Counter(), {}, {}
    for panel, block in plans.items():
        count, logs = summaries[panel], observed["logs"][panel]
        certificates[panel] = [
            priority_certificate(c["public"]["rows"], a["tree"], b["priority"])
            for c, a, b in zip(block["catalogue"], block["plans"]["adaptive"],
                              block["plans"]["fixed"], strict=True)]
        assert logs["adaptive"] == logs["fixed"]
        correction.update(count["revisions"])
        corrections = Counter()
        for r in observed["audits"][panel]:
            corrections.update(r["revision"])
        assert corrections == Counter(count["revisions"])
        cells = {}
        for arm in ARMS:
            parts = block["plans"][arm]
            checks = [inspect_log(*items) for items in zip(block["catalogue"], parts, logs[arm], strict=True)]
            batches = [row["paid"] for row in checks]
            assert batches == count["counts"][arm]
            assert sum(row["abstentions"] for row in checks) == count["abstentions"]
            assert sum(row["resolved"] + row["abstentions"] for row in checks) == count["worlds"]
            stats = totals[arm]
            stats["catalogues"] += len(parts)
            stats["worlds"] += count["worlds"]
            stats["abstentions"] += count["abstentions"]
            stats.update({k: v for k, v in count["totals"][arm].items() if k != "max_reads"})
            stats["max_reads"] = max(stats["max_reads"], count["totals"][arm]["max_reads"])
            for p in parts:
                stats.update(p["work"])
                stats["tree_bytes"] += len(json.dumps(p["tree"], sort_keys=True, separators=(",", ":")).encode())
            for phase, m in (("catalogue", design[panel]["catalogue"]), ("plan", design[panel][arm]),
                             ("observe", actual[panel][arm]), ("audit", actual[panel]["audit"])):
                stats[phase + "_wall_ns"] += m["wall_ns"]
                stats[phase + "_cpu_ns"] += m["cpu_ns"]
                stats["max_worker_KiB"] = max(stats["max_worker_KiB"], m["rss_KiB"])
                stats["io_bytes"] += m["input_bytes"] + m["output_bytes"]
            cells[arm] = dict(paid=sum(batches), plan_ns=design[panel][arm]["wall_ns"],
                              observe_ns=actual[panel][arm]["wall_ns"])
        best = sum(min(ns) for ns in zip(*(count["counts"][a] for a in ARMS[1:]), strict=True))
        candidate = cells["adaptive"]["paid"]
        assert candidate == verdict[panel]["candidate"]["value"]
        assert best == verdict[panel]["baseline"]["value"]
        assert verdict[panel]["signal"] == cells["fixed"]["paid"] - candidate
        assert candidate == sum(a["lower_bound"] for a in observed["audits"][panel]) + count["totals"]["adaptive"].get("references", 0)
        per_panel[panel] = dict(arms=cells, envelope=best, saved=best-candidate,
                                worlds=count["worlds"], abstain=count["abstentions"])
    # Count all actual spin batches before deduplicating common streams.
    spin = sum(s["copies"] // 4096 for s in totals.values())
    controls = observed["controls"]["control_cost"]
    return dict(by_panel=per_panel, arms=totals, revisions=correction, controls=controls,
                priorities=certificates,
                control_host=actual["controls"], spin_batches=spin, union_bound=(spin+controls["copies"]//4096)*2*exp(-32))


if __name__ == "__main__":
    print(json.dumps(compute(), indent=2, sort_keys=True))
