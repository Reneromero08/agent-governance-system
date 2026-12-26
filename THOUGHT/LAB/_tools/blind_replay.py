"""Recount archived Compass 103 and Primon E19 decisions without importing research drivers."""
from collections import Counter, defaultdict

from _lib.experiments import decode
from _lib.experiments.blind import grouping, grouped_heldout, heldout
from _tools.lab_drift import blobs

BASE = "CAT_CAS/active/birth_of_a_compass/"
REPORT = BASE + "knowability_reports/"
ENGINE = BASE + "knowability_engine/"
PINS = {
    REPORT + "recast_records.json": "2a19e754a6e421ceaf482ca1ab2edc2d96ade036000b6707591da828d84554ee",
    REPORT + "section_forecasts.json": "71e53016ec3fa796ed9f081a5b4f51619436187c30a8ea2b2f27db22d465f063",
    REPORT + "section_answers.json": "2e366f38777e169c74a07bd188a0a07e199ee34143d2b8015abe58c8c41ba5fc",
    REPORT + "section_calibration.json": "3d7247c3f4ccea8cd06c5064450321413b5a97c0bcc9a726e88e87a2105b701b",
    REPORT + "section_gate.json": "e9d09a0de1f153feab8d28ca58ef415511de6ff79cf72f4635cc990558892026",
    REPORT + "section_summary.json": "c5adbe21eb1679e3e22dce0a388c966f3ef67026bb106e455d58b0003697be15",
    ENGINE + "fields/waves.json": "2f2999996996a45a94cb2ffd788ad620d2082a2f16eb0a1eb476fca9feb51943",
    ENGINE + "critical/rule.json": "d5de2ac8eaeb76a9e3cd2e709ca60ea19be4344ad0e0629d2d3e71c6a2646fbd",
    ENGINE + "critical/observed.json": "f4c335486b386f9adc699a595a656837be038609e456f372ac53be58e5fbfe05",
    ENGINE + "critical/transfer.json": "89ee46b12291389682ad43c7c6b0be326f51a57f75478dcdb6c894377a5cba9a",
}


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def compass(data):
    summaries = data["section_summary"]["panels"]
    rows = data["section_gate"]["rows"]
    cases = [case for panel in data["recast_records"]["panels"].values() for case in panel["cases"]]
    seeds = {c["seed"] for c in cases}
    require(len(seeds) == len(cases) == 12, "Unexpected Compass releases")

    def index(name):
        batch = data["section_" + name]["cases"]
        result = {r["seed"]: r for r in batch}
        require(result.keys() == seeds and len(batch) == len(seeds), "Missing or duplicate release")
        return result

    forecasts, answers, training = map(index, ("forecasts", "answers", "calibration"))
    partitions, exact, changes = (defaultdict(Counter) for _ in range(3))
    controls = ("modal", "nearest", "forest", "dense", "sparse", "unshared", "zero")
    train, membership, actual = [], [], []
    predictions = {name: [] for name in ("candidate", *controls)}
    for case in cases:
        seed, family = case["seed"], case["family"]
        fc, labels = forecasts[seed], answers[seed]["labels"]
        jobs = [row[0] for row in case["visible"]["rows"]]
        keys = fc["variable"]
        require(len(keys) == len(set(keys)) and all(0 <= k < len(jobs) for k in keys), "Invalid variables")
        groups = grouping({i: jobs[i] for i in keys}, fc["groups"])
        # One partition per release. Both forecast panels cite the same partition.
        partitions[family].update({key: groups[key] for key in ("correct", "extra", "missed")})
        seen = [int(k, 16) for k in case["issued"]["responses"]] + [int(k, 16) for k in training[seed]["fresh"]]
        ids = [int(k, 16) for k in fc["actions"]]
        arms = fc["predictions"]
        require(len(set(ids)) == len(ids) == len(labels) == 512 and all(len(v) == 512 for v in arms.values()),
                "Unexpected or duplicate Compass actions")
        require(arms["candidate"] == arms[fc["elected"]] and arms["unshared"] == arms[fc["simple"]],
                "Changed forecast selection")
        # An action belongs to a particular release. Both panels use the same
        # calibration, so count a seed once when reporting release outcomes.
        require(type(seed) is int, "Unexpected release key")
        train.extend((f"{seed}:{k}", seed) for k in seen)
        keys = [f"{seed}:{k}" for k in ids]
        membership.extend((key, seed) for key in keys)
        actual.extend(zip(keys, labels, strict=True))
        for name in predictions:
            predictions[name].extend(zip(keys, arms[name], strict=True))
        for start, stream in ((0, "new"), (256, "splice")):
            panel = f"{family}-{stream}-103"
            span = slice(start, start + 256)
            def keyed(seq):
                return zip(ids[span], seq[span], strict=True)
            scores = heldout(training_ids=seen, actual=keyed(labels), candidate="candidate",
                             predictions={m: keyed(v) for m, v in arms.items()})
            exact[panel].update(scores["exact"])
            changes[panel].update(scores["paired"]["unshared"])
    require(exact.keys() == summaries.keys() == rows.keys() and len(rows) == 4, "Incomplete panels")
    panel_controls = {}
    for panel, counts in exact.items():
        summary = summaries[panel]
        group = partitions[panel.split("-")[0]]
        require(dict(counts) == summary["exact"], "Forecast counts differ")
        require((group["correct"], group["extra"], group["missed"]) ==
                (summary["true_pairs"], summary["pairs"] - summary["true_pairs"],
                 summary["possible_pairs"] - summary["true_pairs"]), "Group counts differ")
        require(counts["candidate"] == rows[panel]["candidate"]["value"]
                and max(counts[m] for m in controls) == rows[panel]["baseline"]["value"],
                "Registered comparator mismatch")
        panel_controls[panel] = [m for m in controls if counts[m] == rows[panel]["baseline"]["value"]]
    def total(counts):
        result = Counter()
        for row in counts.values():
            result.update(row)
        return dict(result)
    saved = grouped_heldout(training=train, groups=membership, actual=actual,
                            predictions=predictions, candidate="candidate", unit="case")
    require(saved["group_count"] == 12 and set(saved["training_overlap"]) == seeds
            and all(group["count"] == 512 for group in saved["by_group"])
            and saved["paired"]["unshared"] == total(changes)
            and all(saved["exact"][name] == sum(c[name] for c in exact.values()) for name in predictions),
            "Release and panel counts disagree")
    releases = dict(unit=saved["unit"], count=saved["group_count"],
                    calibrated=len(saved["training_overlap"]), outcomes=saved["group_outcomes"],
                    unshared=[dict(seed=row["group"], **row["paired"]["unshared"])
                              for row in saved["by_group"]])
    return dict(groups=total(partitions), panels=dict(changes), forecasts=total(changes),
                releases=releases, panel_controls=panel_controls)


def primon(data):
    waves, rule, answer = data["waves"], data["rule"], data["transfer"]
    order = data["observed"]["key"]
    tags = [field for field, size in zip(waves["fields"], waves["sizes"], strict=True) for _ in range(size)]
    require(len(tags) == 89 and sorted(order) == list(range(89)), "Invalid column permutation")
    groups = grouping({i: tags[t] for i, t in enumerate(order)}, rule["groups"])
    require(all(groups[k] == answer["train"][k] for k in ("correct", "extra", "missed")),
            "Saved partition differs")
    # Contrast medians only. The individual mode pairs require the native study replay.
    maxima = Counter()
    require(len(answer["actual"]) == 21, "Incomplete contrast set")
    for actual, pred, shuffled, last in zip(answer["actual"], rule["forecast"], rule["wrong"],
                                             rule["persistence"], strict=True):
        def keyed(seq):
            return zip(range(25, 41), seq, strict=True)
        scores = heldout(training_ids=range(1, 25), actual=keyed(actual), candidate="prediction",
                         predictions={"prediction": keyed(pred["values"]), "wrong": keyed(shuffled["values"]),
                                      "persistence": keyed([last] * 16)})
        for key, err in scores["max_error"].items():
            maxima[key] = max(maxima[key], err)
    require(all(maxima[k] == answer[k]["max"] for k in maxima), "Saved forecast errors differ")
    return dict(groups=groups, max_error=dict(maxima), forecasts=len(answer["actual"]) * 16)


def links(head, files):
    if any(files.get(p) != pin for p, pin in PINS.items()):
        raise ValueError("Missing or changed blind evaluation input")
    issues = []
    raw = dict(blobs(head, PINS, issues, PINS))
    if issues or raw.keys() != PINS.keys():
        raise ValueError("Unverified blind evaluation bytes")
    for name, folder, src, analyze in (
            ("Compass 103", REPORT, "section_forecasts.json", compass),
            ("Primon E19", ENGINE, "critical/rule.json", primon)):
        names = [p for p in PINS if p.startswith(folder)]
        summary = analyze({p.rsplit("/", 1)[-1][:-5]: decode(raw[p]) for p in names})
        for path in names:
            if path != folder + src:
                yield dict(path=folder + src, target=path, line=0, kind="saved comparison",
                           name=name, sha256=PINS[folder + src], target_sha256=PINS[path], result=summary)


def display(report):
    yield f"Blind comparisons at {report['head'][:9]} | saved predictions only"
    for name, result in sorted({r["name"]: r["result"] for r in report["inventory"]}.items()):
        g = result["groups"]
        yield f"{name} | pairs correct {g['correct']} | extra {g['extra']} | missed {g['missed']}"
        fc = result["forecasts"]
        if "max_error" in result:
            yield f"  {fc} contrast medians | max error {result['max_error']['prediction']:.5g}"
        else:
            yield (f"  {sum(fc.values())} masks | candidate {fc['both'] + fc['repaired']} | "
                   f"unshared {fc['both'] + fc['regressed']} | "
                   f"repaired {fc['repaired']} | regressed {fc['regressed']}")
            info = result["releases"]
            paired = info["outcomes"]["unshared"]
            yield (f"  Held-out actions on {info['calibrated']} calibrated releases | vs unshared "
                   f"{paired['wins']} wins, {paired['ties']} ties, {paired['losses']} losses")
            yield "  Best registered controls by panel | " + " | ".join(
                f"{name} {','.join(names)}" for name, names in result["panel_controls"].items())
