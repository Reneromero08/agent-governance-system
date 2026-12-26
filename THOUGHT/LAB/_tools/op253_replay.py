"""Explicit, local OP253 table replay from the original sealed counts. No models or driver imports."""
import json

from _lib.experiments import decode
from _lib.experiments.decisions import evaluate
from _tools.external_consumers import verify_op253


def panel(choices, draw, products, score):
    costs = products["instructions"]

    def rate(client, action):
        row = draw["design"]["clients"][client]
        return sum(f * (1 - costs[str(action)][k] / costs["0"][k]) for k, f in row.items()) / sum(row.values())

    arms = dict(**choices["baselines"], **choices["controls"], actual=choices["actual"])
    contexts = choices["contexts"]
    if any(len(plan) != len(contexts) for plan in arms.values()):
        raise ValueError("Incomplete policy")
    regrets = {name: [] for name in arms}
    for i, (ctx, rec) in enumerate(zip(contexts, score["rows"], strict=True)):
        a, b, w = ctx
        if rec["context"] != ctx or rec["decision"] != arms["actual"][i]:
            raise ValueError("Decision order changed")
        values = {int(j): w * rate(a, j) + (1 - w) * rate(b, j) for j in costs}
        best = max(values.values())
        if values[rec["best"]] != best:
            raise ValueError("Recorded optimum is inconsistent with saved counts")
        for arm, plan in arms.items():
            regrets[arm].append((i, best - values[plan[i]]))
    training = [(f"cal-{i}-{slot}", i) for i, row in enumerate(choices["rows"]) for slot in row["slots"]]
    axes = {x: (training, [(k, ctx[j]) for k, ctx in enumerate(contexts)]) for j, x in enumerate("AB")}
    return evaluate(axes=axes, regrets=regrets, thresholds={"optimal": 1e-10, "close": .02},
                    candidate="actual", unit="case", initial="initial", erasures=("erase", "erase-B"))


def replay():
    data = verify_op253()
    saved = decode(data["groups.json"])["panels"]
    if set(saved) != {"public", "blind"}:
        raise ValueError("Panel coverage changed")
    out = {}
    for label, tables in saved.items():
        result = panel(*(decode(data[f"evidence/{label}-{s}.json"]) for s in ("choices", "draw", "products", "score")))
        actual = {f"{k}-{t}": v for k, scores in result["panels"].items() for t, v in scores.items()}
        if json.dumps(actual, sort_keys=True) != json.dumps(tables, sort_keys=True):
            raise ValueError(f"Grouped OP253 results disagree for {label}")
        optimum = actual["A-optimal"]
        out[label] = dict(tables=len(actual), cases=optimum["count"], arms=len(optimum["exact"]),
                          optimal=optimum["exact"]["actual"], quadratic=optimum["paired"]["quadratic"],
                          corrections=result["corrections"]["close"])
    return out


if __name__ == "__main__":
    print(json.dumps(replay(), indent=2))
