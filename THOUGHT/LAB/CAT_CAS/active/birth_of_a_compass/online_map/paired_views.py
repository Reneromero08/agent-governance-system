"""Prepare fresh coupled sensors before scheduling any decision histories.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B paired_views.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 choosing how much to trust the map of exceptions from past observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""

import argparse
from collections import Counter
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
PREV = HERE.parent / "partial_trust"
sys.path.insert(1, str(PREV))
from surfaces import (ARCHIVE, ORIGINAL_LOG, Source, buyer, digest, encode, experiment, journal,
                   plan, require, seal, sources as prior_sources, view)
from beliefs import SITES, vote

REGISTER = "61219f30a748322f716331dab57628081ae6b5d075ec0856295a61f7100f265c"
ARCHIVED = "f897251c57d954316984ba0de79e57d24ae55a90fa2ea25bead585dc8dee2a41"
RECORDS, TAPE = HERE / "records.jsonl", HERE / "tape.json"
IDS = range(800, 832)
WARM = 16
PRIMARY = ("forward", "reverse")
ARMS = (*PRIMARY, "only_rule", "only_shuffle", "random")


def sources():
    hashes = {"../"+str((PREV / name).resolve().relative_to(HERE.parent)): v
              for name, v in prior_sources().items()}
    hashes["../partial_trust/records.jsonl"] = digest(PREV / "records.jsonl")
    hashes["../partial_trust/tracker.py"] = digest(PREV / "tracker.py")
    for name in ("PROTOCOL.md", "paired_views.py"):
        hashes[name] = digest(HERE / name)
    require(hashes["PROTOCOL.md"] == REGISTER and
            hashes["../partial_trust/records.jsonl"] == ARCHIVED, "Parent or protocol changed")
    return hashes


def schedule(s):
    rng = np.random.default_rng(2400000000+s)
    start, back = int(rng.integers(39, 46)), int(rng.integers(65, 72))
    flags = rng.integers(2, size=80).tolist()
    return dict(**plan(s), first=start, second=back, random=flags)


def coherent(arm, i, spec):
    if arm == "random":
        return bool(spec["random"][i-WARM])
    if arm not in PRIMARY:
        return arm == "only_rule"
    middle = spec["first"] <= i < spec["second"]
    return middle == (arm == "reverse")


def alternatives(s, i, library, spec):
    a = library[spec["a"]]
    b = a if i < WARM else library[spec["b"]]
    perm = list(SITES)
    if i >= WARM:
        rng = np.random.default_rng(2200000000+1000*s+i)
        for sign in [0, 1]:
            group = [j for j in SITES if a >> j & 1 == sign]
            for src, dst in zip(group, rng.permutation(group).tolist(), strict=True):
                perm[src] = dst
    twin = sum(1 << perm[j] for j in SITES if b >> j & 1)
    require(sorted(perm) == list(SITES) and all(
        (a >> j & 1, b >> j & 1) == (a >> perm[j] & 1, twin >> perm[j] & 1)
        for j in SITES), "Invalid sign-preserving coupling")
    q = int(np.random.default_rng(2300000000+1000*s+i).integers(16))
    return (b, twin), q, perm[q]


def generate(write=False):
    hashes = sources()
    native = list(map(json.loads, ARCHIVE.read_bytes().splitlines()))
    origins = list(map(json.loads, ORIGINAL_LOG.read_bytes().splitlines()))
    require(len(native) == 96, "Missing setup")
    plans = {s: schedule(s) for s in IDS}
    logs, used, totals = [], set(), Counter()
    streams = {s: [] for s in IDS}
    for i, old in enumerate(zip(origins, native, strict=True)):
        src = Source(*old)
        src.seed = 2100000000 + 10000*i
        src.lab.seed = src.seed
        src.lab.tape.w = replace(src.lab.tape.w, seed=src.seed)
        src.lab.packet_loan = np.random.default_rng(src.seed+61)
        for offset, s in enumerate(IDS):
            x, rules, _, _, _ = experiment(s, i)
            words, q, other = alternatives(s, i, rules, plans[s])
            zero, one = src.sample(offset)
            require(all(n+m == 256 for n, m in zip(zero, one, strict=True)), "Pairing")
            totals["ambiguous"] += sum(vote(n) is None for n in zero)
            totals["incorrect"] += sum(vote(n) == 1 for n in zero)
            streams[s].append(dict(s=s, i=i, public=x, truth=words, q=q, mapped=other, zero=zero))
        log = src.receipt()
        require(log["before"] == log["after"] and log["pre"] == log["post"] and
                log["phase"]["pre"] == log["phase"]["post"], "Unrestored loan")
        keys = {src.seed+k for k in log["streams"]}
        require(used.isdisjoint(keys), "Reused randomness")
        used.update(keys)
        logs.append(log)
        totals["rows"] += log["phase"]["phase_rows"]
        for key in ("reads", "packet_bytes", "toggles"):
            totals[key] += log[key]
        if (i+1) % 24 == 0:
            print(i+1, "setups x", len(IDS), "streams", flush=True)
    require(not totals["ambiguous"] and not totals["incorrect"], f"Pairing invalid: {totals}")
    raw = journal(row for s in IDS for row in streams[s])
    data = dict(hashes=hashes, records=sha256(raw).hexdigest(), totals=dict(**totals, keys=len(used)),
                restoration=sha256(encode(logs)).hexdigest())
    require(sources() == hashes, "Source drift")
    seal(RECORDS, raw, write)
    seal(TAPE, encode(data), write)
    print("Sealed paired records", data["records"], data["totals"], flush=True)
    return data


def load():
    data = json.loads(TAPE.read_bytes())
    require(sources() == data["hashes"] and digest(RECORDS) == data["records"], "Evidence drift")
    return list(map(json.loads, RECORDS.read_bytes().splitlines()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    generate(parser.parse_args().write)
