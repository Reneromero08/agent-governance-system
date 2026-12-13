"""Reuse all original forecasts and add only the extra packets to the matching graph.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B append192.py report --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 reject impossible prime weights before buying precision
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

from extra192 import P, check, finish, options, pins, require
from band192 import ARMS
from joint192 import SOURCE, blind_map, choose
import compare190
import forecast192
import score192

DRIVER = ("append192.py", "reference192.py")


def sources(*items):
    return pins(*DRIVER, *items)


def combined_sources(*items):
    archived = ("t192_"+f for f in items if f.endswith(".json") and "/" not in f and f != "matches.json")
    return sources(*items, *archived)


def joined(name):
    # The matches already refer to the entire pool. No original matching
    # decision is used for computing the new graph.
    b = check(name)
    if name == "matches.json":
        return b
    a = check("t192_"+name)
    if name == "catalogue.json":
        return dict(minima=a["minima"]+b["minima"], forms=a["forms"]+b["forms"],
                    rejected=a["rejected"]+b["rejected"])
    if name == "public.json":
        require(a["primes"] == b["primes"], "Input labels changed")
        return dict(primes=a["primes"], packets=a["packets"]+b["packets"])
    if name == "predictions.json":
        offset = len(a["outcomes"])
        ids = [{k: v+offset for k, v in row.items()} for row in b["ids"]]
        return dict(ids=a["ids"]+ids, outcomes=a["outcomes"]+b["outcomes"])
    if name in ("waves.json", "direct.json"):
        if name == "direct.json":
            require(a["version"] == b["version"] and a["last_term"] == b["last_term"], "Different GP")
        return dict(b, forms=a["forms"]+b["forms"])
    if name == "fourths.json":
        return dict(outcomes=a["outcomes"]+b["outcomes"])
    require(name in ("choices.json", "replies.json"), "Unrecognized panel")
    return dict(rows=a["rows"]+b["rows"])


def select(args):
    source = sources(*SOURCE)
    public = check("public.json")
    require(tuple(public["primes"]) == P and len(public["packets"]) > 0, "Unexpected packet")
    rows = blind_map(choose, public["packets"], args)
    finish("choices.json", source, args.write, rows=rows)


def observe(args):
    # Bind the existing numerical methods to the supplementary files,
    # changing no solver or reference constants.
    with patch.multiple(compare190, pins=sources, check=check, finish=finish), \
            ThreadPoolExecutor(max_workers=args.workers) as pool:
        if args.stage == "wave":
            compare190.wave(pool, args.write)
        else:
            compare190.direct(pool, args.gp, args.write)


def report(write):
    src = sources("results.json", "t192_results.json", "catalogue.json",
                  "t192_matches.json", "matches.json", "t192_waves.json", "t192_public.json",
                  "t192_catalogue.json", "exchange188.py")
    from exchange188 import align
    old = check("t192_results.json")
    latest = check("results.json")
    extra = {f["index"] for f in check("catalogue.json")["forms"]}
    initial = align(check("t192_catalogue.json")["forms"], check("t192_public.json")["packets"])
    waves = check("t192_waves.json")["forms"]
    require(latest["n"] == old["n"]+len(extra), "Changed population")
    masks, scores = [], {}
    for f in ("t192_matches.json", "matches.json"):
        masks.append({k: {initial[j]["index"] for i, j in v["pairs"]
                          if i < len(waves) and j < len(initial) and waves[i]["index"] == initial[j]["index"]}
                      for k, v in check(f)["matches"].items()})
    for arm in ARMS:
        before, after = [m[arm] for m in masks]
        lost = sorted(before-after)
        failed = sorted(extra & set(latest["nodes"][arm]["failed"]))
        scores[arm] = dict(lost_identity=lost, extra_failures=failed, extra_passed=len(extra)-len(failed))
    print("Extension", scores)
    finish("extension.json", src, write, original=old["n"], added=sorted(extra), scores=scores,
           checks=latest["checks"], paired=check("catalogue.json")["passed"])


if __name__ == "__main__":
    args = options(__doc__, ("choose", "reply", "fit", "wave", "match", "fourth", "direct", "score", "report"))
    if args.stage == "choose":
        select(args)
    elif args.stage in ("wave", "direct"):
        observe(args)
    elif args.stage == "score":
        with patch.multiple(score192, pins=combined_sources, check=joined, finish=finish):
            score192.run(args.write)
    elif args.stage == "report":
        report(args.write)
    elif args.stage == "match":
        with patch.multiple(forecast192, pins=combined_sources, check=joined, finish=finish):
            forecast192.match(args.write)
    else:
        with patch.multiple(forecast192, pins=sources, check=check, finish=finish):
            if args.stage == "fit":
                forecast192.predict(args)
            elif args.stage == "reply":
                forecast192.send(args.write)
            else:
                forecast192.fourth(args.write)
