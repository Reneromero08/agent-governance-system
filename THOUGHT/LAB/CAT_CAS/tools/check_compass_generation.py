"""Regenerate paired measurements in memory and compare with pinned journals.

FRAME: calibration
REPRO: python3 -B -m CAT_CAS.tools.check_compass_generation
"""
import argparse
from hashlib import sha256
import json

import numpy as np

from CAT_CAS._lib.compass_beliefs import BASE, mix, vote
from CAT_CAS._lib.compass_generation import SENSORS
from CAT_CAS._lib.compass_store import generate
from CAT_CAS._lib.compass_store import COMPASS, ADAPTIVE, RECALL, Measurements, disk
from CAT_CAS._lib.compass_panels import faces, mapped_row, permute, plan, strata
from CAT_CAS._lib import compass_recall_panels as recall
from CAT_CAS._lib.compass_replay import buyer, journal, public_rules
from CAT_CAS.tools import replay_adaptive_memory as memory
from CAT_CAS.tools import replay_partial_trust as trust


def prior(s, i, initial, zero, one):
    public, _, q, _, _ = faces(s, i)
    return dict(s=s, i=i, old=hex(initial), public=hex(public), zero=zero, q=q)


def strategy(training):
    """Reconstruct the common reference history before any private purchases."""
    weights = {}

    def build(s, i, initial, zero, one):
        public, words, _, loose, draw = faces(s, i)
        spec = plan(s)
        same = words[spec["a"]]
        rules = public_rules(zero, public)
        if i < 16:
            prior = weights.get(s, BASE)
            j = int(np.random.default_rng(1_600_000_000 + 1000 * s + i).integers(16))
        else:
            prior = mix(weights[s])
            j = rules.predict(prior).dispute()
        weights[s] = rules.update(prior, j, vote(buyer(zero, same)(j)))
        truths = [same] * (4 if training else 5)
        if i >= spec["start"]:
            if i < spec["back"]:
                truths[1] = words[spec["b"]]
            truths[2] = loose
            for k, width in enumerate([4] if training else [4, 1], 3):
                while truths[k] in words:
                    mask = sum(1 << int(x) for group in strata(same)
                               for x in draw.choice([v for v in group if v != j], width, replace=False))
                    truths[k] = same ^ mask
        return dict(s=s, i=i, public=public, zero=zero, ref=j, truth=truths)

    return build


def partial(s, i, initial, zero, one):
    public, library, _, _, _ = faces(s, i)
    spec = plan(s)
    a, b = library[spec["a"]], library[spec["b"]]
    truth = dict.fromkeys(trust.ARMS, a)
    key = 1000 * s + i
    q = int(np.random.default_rng(1_900_000_000 + key).integers(16))
    mapped = q
    if i >= spec["start"]:
        draw = np.random.default_rng(2_000_000_000 + key)
        order = [draw.permutation(group).tolist() for group in strata(a)]
        for name, width in zip((*trust.PRIMARY, "fourteen"), (1, 2, 3, 4, 7), strict=True):
            truth[name] = a ^ sum(1 << j for group in order for j in group[:width])
        truth["step"] = truth["eight"]
        if i < spec["back"]:
            truth["step"] = truth["two"]
            truth["replace"] = b
            truth["shuffle"], mapping = permute(a, b, draw)
            mapped = mapping[q]
    return dict(s=s, i=i, public=public, zero=zero, truth=truth, q=q, mapped=mapped)


# Only measurement fields are generated for the two journals that also
# record learner state. The entire source journal is always hash-checked.
CASES = {
    "prior": ("prior_revision/results.json",
              "3a970585f2be7fdb9d3b745b10a76f2661dbf90c42d458e4c23e3bb7f060d963",
              range(16), 900_000_000, lambda: prior),
    "strategy_train": ("strategy_audit/fit.json",
                       "ae0f3a7d495c5e567273910083f7990c64781aa49b1122438dca83840ec8d4f0",
                       range(200, 264), 1_400_000_000, lambda: strategy(True)),
    "strategy_eval": ("strategy_audit/results.json",
                      "c6872c4e33ba303d07b2cdfe1b4b126dee643f25431caa1f8f0e0fa1d46ec7ad",
                      range(400, 424), 1_500_000_000, lambda: strategy(False)),
    "partial_trust": ("partial_trust/tape.json",
                      "93dce2e01f8de670f9b9610ea559eb2e1bb156d0442fc70a24954d91bf64766c",
                      trust.STREAMS, 1_800_000_000, lambda: partial),
    "online_map": ("online_map/tape.json",
                   "8347a75dc07c48c0e02789e25890f7a9e68093f33faf42e75844bd4f7ab03c4e",
                   range(800, 832), 2_100_000_000, lambda: mapped_row),
    "adaptive_train": ("adaptive_memory/train_tape.json", memory.TRAIN,
                       memory.STREAMS["train"], 2_500_000_000, lambda: mapped_row),
    "adaptive_test": ("adaptive_memory/test_tape.json",
                      "4ae8feaadee13473fb512a63e4b351c5d7ec3d26b2f8272fd0108a58d0160dfb",
                      memory.STREAMS["test"], 2_600_000_000, lambda: mapped_row),
    "rule_recall": ("rule_recall/tape.json",
                    "39e4f7ee5f71152a2c9be8adaeb33cc10895c3ec6ac7c28ee3c80c4a55398f2d",
                    recall.STREAMS, 2_800_000_000, lambda: recall.recall_row),
}


def check(name, used_keys=None):
    filename, digest, streams, seed, builder = CASES[name]
    inputs = Measurements()
    path = COMPASS / filename
    data = inputs.record(path, digest)
    batch = generate(streams, seed, builder(), used_keys=used_keys)
    if name == "prior" or name.startswith("strategy_"):
        totals = dict(batch.totals, sha256=batch.digest)
        if name == "prior":
            cols = ("s", "i", "old", "public", "zero", "q")
            rows = (batch.blocks[s][i] for i in range(SENSORS) for s in streams)
            totals.update(streams=totals.pop("keys"), sample=batch.receipts[0])
            del totals["ambiguous"], totals["incorrect"]
            field = "records_sha256"
        else:
            cols = ("s", "i", "public", "zero", "truth", "ref")
            rows = batch.rows()
            field = "log" if name == "strategy_train" else "journal"
        raw = disk(path.with_name("training.jsonl" if field == "log" else "records.jsonl"))
        if sha256(raw).hexdigest() != data[field] or data["restoration"] != totals:
            raise ValueError(f"Journal or restoration mismatch: {name}")
        recorded = map(json.loads, raw.splitlines())
        if journal(rows) != journal({k: row[k] for k in cols} for row in recorded):
            raise ValueError(f"Measurement mismatch: {name}")
    else:
        if batch.totals != data["totals"] or batch.digest != data.get("receipts", data.get("restoration")):
            raise ValueError(f"Restoration mismatch: {name}")
        if path.parent == ADAPTIVE:
            split = name.removeprefix("adaptive_")
            inputs.compare(ADAPTIVE / f"{split}_raw.jsonl", journal(batch.rows()))
            memory.panels(inputs, split, {s: memory.schedule(s) for s in streams})
        else:
            inputs.compare(path.with_name("records.jsonl"), journal(batch.rows()))
            if path.parent == RECALL:
                inputs.compare(RECALL / "observations.jsonl", journal(map(recall.observation, batch.rows())))
    print(f"{name} OK  {len(streams) * SENSORS} panels  {batch.totals['keys']} keys  "
          f"receipts {batch.digest}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", nargs="*", metavar="CASE", help=", ".join(CASES))
    args = parser.parse_args()
    keys = set()
    for case in args.cases or CASES:
        if case not in CASES:
            parser.error(f"unknown case {case}")
        check(case, keys)
