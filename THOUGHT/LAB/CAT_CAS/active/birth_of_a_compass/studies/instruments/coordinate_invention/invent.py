"""Measure learned coordinates, paired counterexamples, withheld words and task transfer.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B invent.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 constructing a transferable coordinate when existing readings fail
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from synthesis import (FULL, agreement, complete, fit, indices, rank,
                       resolve, transform)
from device import BRANCHES, CHECK, COUNT, TRAIN, VALIDATE, Lab, require, setup
from transfer import Transfer
from expand import digest, encode, sources as upstream_sources


HERE = Path(__file__).resolve().parent
RESULT, RECORDS = HERE / "results.json", HERE / "records.jsonl"
PROTOCOL = "c42ad1a276e81367bdc818e047d99a986b9b82afa6d204c01df3749a16bc8222"


def sources():
    prev = HERE.parent / "autonomous_expansion"
    hashes = {"../"+str((prev / name).resolve().relative_to(HERE.parent)): value
              for name, value in upstream_sources().items() if name != "PROTOCOL.md"}
    for name in ("PROTOCOL.md", "invent.py", "synthesis.py", "device.py", "transfer.py"):
        hashes[name] = digest(HERE / name)
    require(hashes["PROTOCOL.md"] == PROTOCOL, "Protocol differs from e25cdf16")
    return hashes


def normalized(table, support):
    x = next(indices(support))
    return table ^ (FULL if (table >> x) & 1 else 0)


def shuffled(rng, pairs):
    out = pairs.copy()
    out[:, 1] = rng.permutation(out[:, 1])
    return out


def fit_record(found, sensor):
    expected = normalized(sensor.truth, found.support)
    family = found.family
    return dict(passive_hits=found.hits, labels=hex(found.labels),
                support=hex(found.support), familiar_exact=found.support == FULL ^ sensor.hidden
                and (found.labels ^ expected) & found.support == 0,
                passed=family is not None, degree=family.degree if family else None,
                rank=family.rank if family else None, free=len(family.directions) if family else None)


def query_rank(family, questions, seed):
    if not family or len(family.directions) > 8 or len(questions) != len(family.directions):
        return None
    rows = {x: family.responses(x) for x in indices(family.unknown())}
    r = len(questions)
    chosen = [rows[x] for x, _ in questions]
    require(rank(chosen) == r, "Redundant chosen packet")
    dropped = [rank(chosen[:i]+chosen[i+1:]) for i in range(r)]
    rng = np.random.default_rng(seed)
    random = Counter()
    keys = list(rows)
    for _ in range(128):
        sample = rng.choice(keys, size=r, replace=False)
        random[rank([rows[int(x)] for x in sample])] += 1
    return dict(full=rank(chosen), omitted=dropped, random_full=random[r], random_hist=dict(random))


def device_record(lab, branch, model):
    sensor = lab.sensors[branch]
    family = model.family
    base = transform(family.base) if family else None
    expected = normalized(sensor.truth, model.support)
    polynomial, questions = resolve(model, lab.buyer(branch))
    reserved = sensor.hidden
    for x, _ in questions:
        reserved &= ~(1 << x)
    out = dict(queries=questions, reserved=reserved.bit_count(), complete=polynomial is not None,
               free_zero_correct=64-((base ^ expected) & sensor.hidden).bit_count() if family else None,
               exact=False, passed=False, sealed_passed=False)
    frozen = None
    if polynomial is not None:
        table = transform(polynomial)
        require((table ^ model.labels) & model.support == 0, "Refit changed the original cut")
        used = {x for x, _ in questions}
        tests = lab.validate(branch, used)
        sealed = lab.validate(branch, used, sealed=True)
        require(all((reserved >> int(x)) & 1 for x in tests[:, 0]), "Probe leaked into validation")
        hits, null = agreement(table, tests), agreement(table, sealed)
        passed = 3*hits >= 2*VALIDATE
        out.update(poly=hex(polynomial), table=hex(table), exact=table == expected,
                   novel_correct=(reserved & ~(table ^ expected)).bit_count(),
                   hidden_correct=64-((table ^ expected) & sensor.hidden).bit_count(),
                   hits=hits, sealed_hits=null, passed=passed, sealed_passed=3*null >= 2*VALIDATE)
        if passed:
            frozen = table
    if branch < 2:
        out["transfer"] = Transfer(lab, branch).run(frozen, base)
    return out


def run(i):
    row, tape, setup_log = setup(i)
    if not tape:
        return row, dict(setup=setup_log)
    lab = Lab(row, tape)
    sensor = lab.sensors[0]
    pairs, check = lab.familiar(80, TRAIN), lab.familiar(85, CHECK)
    model = fit(pairs, check)
    rng = lab.rng(90)
    control = fit(shuffled(rng, pairs), shuffled(rng, check))
    row.update(prefix=fit_record(fit(pairs[:2048], check), sensor),
               full=fit_record(model, sensor), shuffled=fit_record(control, sensor),
               hidden=hex(sensor.hidden), truth=[hex(s.truth) for s in lab.sensors],
               linear=complete(model.support, model.labels, 1) is not None,
               projections=lab.projections, calibration=sha256(pairs.tobytes()+check.tobytes()).hexdigest())
    if model.family:
        row["family"] = dict(base=hex(model.family.base),
                             directions=[hex(poly) for poly in model.family.directions],
                             disputed=hex(model.family.unknown()))
    # No scoring feedback or recipient data enters another branch.
    row["devices"] = {name: device_record(lab, branch, model) for branch, name in enumerate(BRANCHES)}
    a, b = (row["devices"][label] for label in BRANCHES[:2])
    if model.family:
        require(a["free_zero_correct"]+b["free_zero_correct"] == 64, "Twins are not complementary")
    row["probe_rank"] = query_rank(model.family, a["queries"], row["seed"]+95)
    return row, dict(setup=setup_log, **lab.receipt())


def measure(c, row):
    c["setups"] += 1
    if not row["valid"]:
        return
    c["valid"] += 1
    c["roles"] += int(row["correct_roles"])
    c["projections"] += row["projections"]
    c["linear"] += int(row["linear"])
    for key in ("prefix", "full", "shuffled"):
        c[key+"_exact"] += int(row[key]["familiar_exact"])
        c[key+"_passed"] += int(row[key]["passed"])
    c["degree"] += int(row["full"]["degree"] == row["degree"])
    c["predicted_freedom"] += int(row["full"]["free"] == (1 if row["degree"] == 2 else 7))
    if row["probe_rank"] is not None:
        trial = row["probe_rank"]
        c["chosen_full"] += 1
        c["random_full"] += trial["random_full"]
        c["random_trials"] += 128
        c["one_less_ambiguous"] += int(all(n == trial["full"]-1 for n in trial["omitted"]))
    for name in BRANCHES:
        record = row["devices"][name]
        if name == "stress":
            c["stress_passed"] += int(record["passed"])
            c["stress_exact"] += int(record["exact"])
            continue
        c["devices"] += 1
        c["purchases"] += len(record["queries"])
        for key in ("exact", "complete", "passed", "sealed_passed", "hits", "sealed_hits",
                    "free_zero_correct", "novel_correct", "hidden_correct"):
            c[key] += int(record.get(key) or 0)
        if record["complete"]:
            c["reserved"] += record["reserved"]
        c["validated_exact"] += int(record["passed"] and record["exact"])


def summarize(rows):
    partitions, policies, forecasts = defaultdict(Counter), defaultdict(Counter), defaultdict(Counter)
    for row in rows:
        for label in ("all", "degree_"+str(row["degree"])):
            measure(partitions[label], row)
        if not row["valid"]:
            continue
        truth = (row["k"], row["delay"])
        for name in BRANCHES[:2]:
            record = row["devices"][name]["transfer"]
            for rule, called in record["policies"].items():
                c = policies[rule]
                c["runs"] += 1
                c["cost"] += called["cost"]
                c["readings"] += called["discovery"]+called["audit"]
                if called["choice"] is not None:
                    c["right" if called["choice"] == truth else "wrong"] += 1
            if record["forecast"]:
                for label in (("all", "delayed") if row["delay"] > 1 else ("all",)):
                    forecasts[label].update(record["forecast"])
                    forecasts[label]["devices"] += 1
    calls = {}
    for rule in ("learned", "free_zero", "ceiling", *(f"tap{i}" for i in range(8))):
        v = policies[rule]
        calls[rule] = {k: v[k] for k in ("runs", "cost", "readings", "right", "wrong")}
        calls[rule]["held"] = 2*len(rows)-v["right"]-v["wrong"]
    return dict(measurement=dict(partitions), policies=calls, prediction=dict(forecasts))


def replay(write=False):
    before = sources()
    rows, logs = [], []
    for i in range(COUNT):
        row, receipt = run(i)
        rows.append(row)
        logs.append(receipt)
        if (i+1) % 16 == 0:
            partial = summarize(rows)
            print(i+1, "setups", partial["measurement"]["all"]["exact"], "exact coordinates",
                  partial["policies"]["learned"], flush=True)
    records = ("\n".join(json.dumps(row, sort_keys=True, separators=(",", ":"), allow_nan=False)
                         for row in rows)+"\n").encode("ascii")
    custody = dict(rows=sum(r["setup"]["phase_rows"] for r in logs),
                   reads=sum(r.get("reads", 0) for r in logs), toggles=sum(r.get("toggles", 0) for r in logs),
                   packet_bytes=sum(r.get("packet_bytes", 0) for r in logs),
                   sample=logs[0], sha256=sha256(encode(logs)).hexdigest())
    data = dict(sha256=before, records_sha256=sha256(records).hexdigest(),
                restoration=custody, **summarize(rows))
    require(before == sources(), "Sources changed during measurement")
    for path, raw in ((RECORDS, records), (RESULT, encode(data))):
        if write:
            path.write_bytes(raw)
        require(path.read_bytes() == raw, f"Replay differs for {path.name}")
    print("Report", digest(RESULT), data["measurement"]["all"], data["prediction"])
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    replay(parser.parse_args().write)
