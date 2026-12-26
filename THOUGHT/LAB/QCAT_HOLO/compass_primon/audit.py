"""Independent finite oracle, all-prefix policy audit and revision checks."""

import ast
from collections import Counter, defaultdict
from fractions import Fraction as F
from itertools import combinations, permutations
import json
import operator
from pathlib import Path
from random import Random
import sys

import designer
import judge


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "p0"))
import observer as p0


def oracle(data):
    """Bottom-up lower bound on every reachable class, over all sensor subsets."""
    rows, labels = data["rows"], data["actions"]
    m = len(rows[0])
    assert data["prices"] == [1]*m and data["budget"] == m
    domain = tuple(range(len(rows)))
    targets, states = {}, set()
    for mask in range(1 << m):
        groups = defaultdict(list)
        for i in domain:
            groups[tuple(val for k, val in enumerate(rows[i]) if mask >> k & 1)].append(i)
        for ids in groups.values():
            states.add(tuple(ids))
            if mask == (1 << m)-1:
                given = {labels[i] for i in ids}
                for i in ids:
                    targets[i] = labels[i] if len(given) == 1 else "?"
    table, bounds = {}, {}
    for ids in sorted(states, key=len):
        if len({targets[i] for i in ids}) == 1:
            bounds[ids] = 0
            continue
        choices = {}
        for j in range(m):
            branches = {}
            for i in ids:
                branches.setdefault(rows[i][j], []).append(i)
            if len(branches) > 1:
                choices[j] = tuple(tuple(child) for child in branches.values())
        bounds[ids] = len(ids) + min(sum(bounds[g] for g in branches)
                                     for branches in choices.values())
        table[ids] = choices

    def order_cost(group, order):
        if group not in table:
            return 0
        j = min(table[group], key=order.index)
        return len(group) + sum(order_cost(g, order) for g in table[group][j])

    fixed = min(order_cost(domain, order) for order in permutations(range(m)))
    return targets, bounds, fixed


def certify(tree, data, targets, bounds, optimal):
    """Check every unrevealed branch, including distributions and stopping conditions."""
    policy = p0.compass()
    rows = data["rows"]

    def visit(node, ids, seen):
        assert node["n"] == len(ids)
        if "answer" in node:
            assert set(node) == {"answer", "n"}
            values = policy.np.array([[2*data["actions"][i]-1] for i in ids], dtype=policy.np.int8)
            signed = int(policy.certificates(values)[0])
            assert node["answer"] == ("?" if not signed else int(signed > 0))
            assert {targets[i] for i in ids} == {node["answer"]}
            return 0
        assert set(node) == {"n", "probe", "forecast", "ties", "then"}
        j = node["probe"]
        assert j in range(6) and j not in seen
        expected = Counter(str(rows[i][j]) for i in ids)
        assert expected == node["forecast"] and len(expected) > 1
        assert set(expected) == set(node["then"])
        amount = len(ids)
        for value, child in node["then"].items():
            subgroup = tuple(i for i in ids if str(rows[i][j]) == value)
            amount += visit(child, subgroup, seen | {j})
        if optimal:
            assert amount == bounds[ids]
        return amount

    return visit(tree, tuple(range(len(rows))), set())


def follow(tree, readings):
    """Full reinterpretation using the paid log alone, without a hidden label."""
    prefix, ids, forecasts, ties = [], [], [], 0
    while "probe" in tree:
        j = tree["probe"]
        ties += int(tree["ties"] > 1)
        ids.append(j)
        forecasts.append(tree["forecast"])
        if j not in readings:
            end = ("request", j)
            break
        v = readings[j]
        if str(v) not in tree["forecast"]:
            end = ("conflict", j)
            break
        prefix.append((j, v))
        tree = tree["then"][str(v)]
    else:
        end = ("answer", tree["answer"])
    return prefix, end, ids, forecasts, ties


def corrections(tree, path, totals):
    original = follow(tree, dict(path))
    assert original[0] == path and original[1][0] == "answer"
    node = tree
    totals["tie_selections"] += original[4]
    for i, (j, v) in enumerate(path):
        alt = min(int(key) for key in node["forecast"] if int(key) != v)
        revised = dict(path)
        revised[j] = alt
        oracle = follow(tree, revised)
        assert designer.revise(tree, path, i, alt) == oracle[:2]
        assert designer.revise(tree, path, i, v) == original[:2]
        # Retain a record of all paid readings even if a hypothetical change
        # would temporarily stop earlier. Reinstating the true reading reopens them.
        changed = list(path)
        changed[i] = (j, alt)
        assert designer.revise(tree, changed, i, v) == original[:2]
        totals["all_positions"] += 1
        if i == 0:
            totals["first_edits"] += 1
            totals["changed_scores"] += int(oracle[3] != original[3])
            totals["changed_settings"] += int(oracle[2] != original[2])
            totals["changed_evidence"] += int(oracle[0] != original[0])
            totals["changed_accepted_suffix"] += int(oracle[0][1:] != original[0][1:])
            totals["same_forecasts_changed_settings"] += int(
                oracle[3] == original[3] and oracle[2] != original[2])
            totals["new_public_requests"] += int(oracle[1][0] == "request")
            totals["conflicts"] += int(oracle[1][0] == "conflict")
            totals["changed_final_labels"] += int(oracle[1][0] == "answer" and
                                                  oracle[1] != original[1])
        node = node["then"][str(v)]


def check(catalog, plans, outcomes):
    data = catalog["public"]
    targets, bounds, fixed = oracle(data)
    flip = {**data, "rows": data["rows"][::-1], "actions": data["actions"][::-1]}
    assert designer.design(flip)["cost"] == plans["adaptive"]["cost"]
    assert fixed == plans["fixed"]["cost"]
    revision = Counter()
    common, observed = None, {}
    for method, plan in plans.items():
        score = certify(plan["tree"], data, targets, bounds, method == "adaptive")
        log = outcomes[method]
        assert plan["cost"] == score == log["counts"].get("probes", 0)
        indices = [record[0] for record in log["records"]]
        assert sorted(indices) == list(range(len(targets)))
        if common is None:
            common = indices, log["calibration"]
        assert common == (indices, log["calibration"])
        for index, path, action in log["records"]:
            assert targets[index] == action
            pairs = [(j, val) for j, val, _ in path]
            assert follow(plan["tree"], dict(pairs))[:2] == (pairs, ("answer", action))
            for j, val, raw in path:
                assert val == data["rows"][index][j]
                assert observed.setdefault((index, j), (val, raw)) == (val, raw)
                if raw is not None:
                    assert round(F(raw, 512)-4) == val
            if method == "adaptive":
                corrections(plan["tree"], pairs, revision)
    return dict(worlds=len(targets), abstentions=list(targets.values()).count("?"),
                lower_bound=bounds[tuple(range(len(targets)))], fixed_min=fixed,
                revision=dict(revision))


def formula(depth):
    """Propagate exact rationals through the four current registered equations."""
    def evaluate(node):
        if isinstance(node, ast.Name):
            return inputs[node.id]
        if isinstance(node, ast.Attribute) and node.value.id == "out":
            return outputs[node.attr]
        if isinstance(node, ast.Constant):
            return F(str(node.value))
        if isinstance(node, ast.BinOp):
            op = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
                  ast.Div: operator.truediv, ast.Pow: operator.pow}[type(node.op)]
            return op(evaluate(node.left), evaluate(node.right))
        raise ValueError("unsupported expression")

    inputs = dict(d_f=F(depth), coherence_sigma=F(1, 2))
    out = []
    for path in sorted((HERE.parent / "formalgen_mechanisms").glob("qch0[1-4]*.mechanism.json")):
        mech = json.loads(path.read_text(), parse_float=F)
        obj = {entry["object_id"]: entry["fields"] for entry in mech["objects"]}
        if out:
            inputs = {f["name"]: prev[f["label"]] for f in obj[mech["entry_object"]]}
        rule, outputs = mech["morphisms"][0], {}
        inputs.update(dict(rule["parameters"]))
        for stmt in ast.parse(rule["law_expr"]).body:
            outputs[stmt.targets[0].id] = evaluate(stmt.value)
        prev = {f["label"]: outputs[f["name"]] for f in obj[mech["exit_object"]]}
        out.append(outputs)
    assert len(out) == 4
    return out


def controls():
    a, b = formula(4), formula(6)
    assert a[2:] == b[2:] and a[1]["semiotic_channel_snr"] != b[1]["semiotic_channel_snr"]
    # The first two columns are X and Z. The third is Y.
    spin = dict(rows=[[0, 0, 0], [0, 0, 4]], actions=[0, 1], prices=[1]*3, budget=1)
    one = designer.design(spin)
    assert one["tree"]["probe"] == 2
    bad = dict(spin, budget=0)
    try:
        designer.design(bad)
    except designer.BudgetError:
        pass
    else:
        raise AssertionError("zero cap allowed a paid probe")
    # Independently test P0's binary separator on the ideal Y distinction.
    separate = p0.compile_menu({0: (0,), 4: (1,)}, 1, 1, Counter(), 7)
    hidden = p0.compile_menu({0: (0,), 4: (1,)}, 1, 1, Counter(), 3)
    assert separate.mask == 4 and hidden.verdicts == {0: (None,)}
    extra = Counter()
    refs = judge.calibrate([(1, 1, 1)], "control", extra)
    readings = [judge.spin_read(v, (1, 1, 1), Random(700+i), extra)
                for i, v in enumerate(((0, 0, 0), (0, 2, 0)))]
    assert [x[0] for x in readings] == [0, 4]
    # Find a genuine pure / half-mixture collision in two prime measurements.
    fields = [43, 47, 59, 67, 71, 79, 83, 103, 107, 127, 131, 139, 151, 163, 167]
    def values(v):
        return [judge.prime_read(v, p, extra) for p in (3, 5, 7, 11, 13, 17, 19, 23)]
    for d, e in combinations(fields, 2):
        pure, mixture = values((d, d, 4)), values((d, e, 2))
        if pure[:2] == mixture[:2] and pure != mixture:
            break
    else:
        raise AssertionError("no qualifying mixture")
    stripes = [judge.stripe("control", lost, extra) for lost in ((), (0, 1))]
    assert [s[0] for s in stripes] == [1, 0]
    collisions = {
        "xz": [x[:2] for x in spin["rows"]],
        "mixture": [pure[:2], mixture[:2]],
        "storage": [[int(x is not None) for x in s[1][2:]] for s in stripes],
        "depth_at_qch04": [[int(x[3]["horizon_adjusted_kc"] * 10**9)] for x in (a, b)],
    }
    for rows in collisions.values():
        result = designer.design(dict(rows=rows, actions=[1, 0], prices=[1]*len(rows[0]), budget=6))
        assert result["tree"] == {"n": 2, "answer": "?"} and not result["cost"]
    return dict(unresolved=collisions, additional_spin_setting="Y", shots=readings,
                references=refs, control_cost=dict(extra), fields=[d,e], prime_rows=[pure,mixture],
                snr=[str(x[1]["semiotic_channel_snr"]) for x in (a, b)],
                threshold=str(a[3]["horizon_adjusted_kc"]))
