"""Verify the finite loss table in Lean and link the held-out results through FormalGen.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B verify.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 transfer of query timing to unseen activation thresholds
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""
import argparse
import json

from paths import HOME, TRAIN, encode, require
from catalog import catalog
from fit_distance import GRID, MODEL
from measure_distance import TAPE, inputs
from audit_distance import AUDIT, audit, read
from acquire import COMPASS, digest
from CAT_CAS._lib import compass_recall
from CAT_CAS._lib.compass_measurements import Measurements
from CAT_CAS._lib.compass_verification import checks, verify_pair
from FORMALGEN.formalgen import certify_mechanism_with_evidence

SOURCE = HOME / "Distance.lean"
NAMES = ("search", "lead")
FILES = [HOME / f"distance_{name}.mechanism.json" for name in NAMES]
IDS = ("distance_search:Distance.minimizers", "distance_lead:Distance.no_distance")
THEOREMS = ("minimizers", "constantFit", "tied", "each_fails", "no_distance", "supplied")


def witness(fit):
    src = SOURCE.read_text(encoding="ascii")
    for t in TRAIN:
        row = fit["loss"][str(t)]
        block = f"def loss{t} : List Nat :=\n  ["+",\n   ".join(map(str, row))+"]"
        require(len(row) == 12 and block in src, "Lean table is not the measured loss")
    line = fit["affine"]
    require(f'def floorCost := {line["cost"]}' in src and f'cost 8 5 = {fit["constant"]["cost"]}' in src
            and line["ties"] == [[8, k] for k in range(10, 14)]
            and line["tied_test"] == [[0, 7, 10]], "Wrong minimizer witness")


def replay():
    graph = Measurements()
    graph.record(COMPASS / HOME.name / AUDIT.name, digest(AUDIT))
    graph.verify()
    tape = read("tape.json")
    require(all(tape[k] == v for k, v in inputs().items()), "Bank drift")
    fit, data = read("fit.json"), read("results.json")
    witness(fit["weighted"])
    independent = audit()
    require(independent["archive_library"] == digest(compass_recall.__file__)
            and independent["training"] == fit["commitment"]
            and independent["test"] == read("blind.json")["commitment"], "Different forecasts")
    graph.verify()
    return fit, data, independent, tape


def certify(results, mechanisms, direct, connection):
    fit, data, independent, tape = results
    line = fit["weighted"]["affine"]
    specs = [dict(entries=len(GRID)), dict(optima=len(line["ties"])), dict(lead=7-catalog()[7]["learned"])]
    for m, a, b in zip(mechanisms, specs[:2], specs[1:], strict=True):
        objects = m.object_map()
        require(dict(objects[m.entry_object].witness) == a and
                dict(objects[m.exit_object].witness) == b, "Different boundary")
    training = dict(**specs[0], **specs[1], slope4=line["line"][0], intercept4=line["line"][1],
                    training_queries=independent["training_queries"], test_queries=independent["test_queries"],
                    groups=independent["groups"], streams=independent["histories"], **tape["totals"])
    first = certify_mechanism_with_evidence(
        FILES[0], dict(metrics=training, direct=direct, fit_sha256=digest(MODEL), tape_sha256=digest(TAPE),
                       training=independent["training"], testing=independent["test"]),
        numerical_tests=checks(training, dict(entries=698, optima=4, slope4=8, intercept4=13,
            training_queries=491520, test_queries=430080, streams=64, groups=48,
            reads=201326592, ambiguous=0, incorrect=0)))
    observed = dict(**specs[2], **{k: int(v) for k, v in independent["criteria"].items()})
    for p in ("learned", "constant", "fixed4", "before", "wait"):
        observed[p+"_cost"] = round(data["pooled"][p]["weighted"]*10**7)
        observed[p+"_uses"] = data["pooled"][p]["stable_uses"]
    for name, row in data["paired"].items():
        observed[name+"_wins"] = row["wins"]
    second = certify_mechanism_with_evidence(
        FILES[1], dict(metrics=observed, gaps=data["gaps"], bridge=connection, proof_sha256=direct["sha256"],
                       report_sha256=digest(HOME / "results.json"), audit_sha256=digest(AUDIT),
                       verifier_sha256=digest(HOME / "verify.py")),
        upstream_receipt_hash=first["receipt"]["receipt_hash"],
        numerical_tests=checks(observed, dict(lead=0, distance=0, useful=0, joint=0, supplied=1,
            learned_cost=1362538, constant_cost=1347591, before_cost=1354939, fixed4_cost=1491882,
            wait_cost=1452703, learned_uses=264, constant_uses=198, fixed4_uses=859, before_uses=248,
            wait_uses=719, learned_vs_constant_wins=29, learned_vs_wrong_learned_wins=59,
            before_vs_fixed4_wins=62, before_vs_wrong_before_wins=63, before_vs_wait_wins=59)))
    return first, second


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    verify_pair(source=SOURCE, theorems=["Distance."+k for k in THEOREMS], files=FILES,
                proof_ids=IDS, names=NAMES, replay=replay, seal=certify,
                encode=encode, write=parser.parse_args().write)
    print("Six Lean statements and two linked receipts verified.")
