"""Build the paired sensor worlds and couple their uniform spot checks.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B surfaces.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 measuring residual reliability after contradictions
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
PREV = HERE.parent / "strategy_audit"
sys.path.insert(1, str(PREV))
from arena import (ARCHIVE, ORIGINAL_LOG, Source, buyer, digest, encode, experiment, journal,
                   plan, require, seal, sources as prior_sources, view)
from beliefs import SITES, vote

REGISTER = "fcf1c960d1c9ca1efe3cb724f6d4b6e898197beebd99ae2112559306a456f8aa"
ARCHIVED = "c9281cfbf5a2d08a8729d59f2646ddb68f476d7d933ae6cd614397b0f7ba1c9b"
RECORDS, TAPE = HERE / "records.jsonl", HERE / "tape.json"
IDS = range(600, 632)
WARM = 16
PRIMARY = ("two", "four", "six", "eight")
ARMS = ("stable", *PRIMARY, "fourteen", "step", "replace", "shuffle")


def sources():
    hashes = {"../"+str((PREV / name).resolve().relative_to(HERE.parent)): v
              for name, v in prior_sources().items()}
    hashes["../strategy_audit/records.jsonl"] = digest(PREV / "records.jsonl")
    for name in ("PROTOCOL.md", "surfaces.py"):
        hashes[name] = digest(HERE / name)
    require(hashes["PROTOCOL.md"] == REGISTER and
            hashes["../strategy_audit/records.jsonl"] == ARCHIVED, "Parent or protocol changed")
    return hashes


def alternatives(s, i, library, schedule):
    a, b = library[schedule["a"]], library[schedule["b"]]
    truths = dict.fromkeys(ARMS, a)
    perm = list(SITES)
    if i >= schedule["start"]:
        rng = np.random.default_rng(2000000000+1000*s+i)
        strata = [[j for j in SITES if (a >> j & 1) == bit] for bit in (0, 1)]
        order = [rng.permutation(sign).tolist() for sign in strata]
        for key, n in zip((*PRIMARY, "fourteen"), (1, 2, 3, 4, 7), strict=True):
            mask = sum(1 << j for sign in order for j in sign[:n])
            truths[key] = a ^ mask
        middle = i < schedule["back"]
        truths["step"] = truths["two" if middle else "eight"]
        if middle:
            for group in strata:
                for src, dst in zip(group, rng.permutation(group).tolist(), strict=True):
                    perm[src] = dst
            truths["replace"] = b
            truths["shuffle"] = sum(1 << perm[j] for j in SITES if b >> j & 1)
    require(sorted(perm) == list(SITES) and all(x.bit_count() == 8 for x in truths.values()),
            "Non-bijective mapping or unbalanced face")
    require(all((a >> j & 1) == (a >> perm[j] & 1) for j in SITES), "Reference label moved")
    require((a ^ truths["replace"]).bit_count() == (a ^ truths["shuffle"]).bit_count(),
            "Different reliability")
    # Draw after constructing every world. A permutation of a uniform site is uniform.
    q = int(np.random.default_rng(1900000000+1000*s+i).integers(16))
    return truths, q, perm[q]


def generate(write=False):
    hashes = sources()
    native = list(map(json.loads, ARCHIVE.read_bytes().splitlines()))
    origins = list(map(json.loads, ORIGINAL_LOG.read_bytes().splitlines()))
    require(len(native) == 96, "Missing setup")
    plans = {s: plan(s) for s in IDS}
    logs, used, totals = [], set(), Counter()
    streams = {s: [] for s in IDS}
    for i, old in enumerate(zip(origins, native, strict=True)):
        src = Source(*old)
        src.seed = 1800000000 + 10000*i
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
