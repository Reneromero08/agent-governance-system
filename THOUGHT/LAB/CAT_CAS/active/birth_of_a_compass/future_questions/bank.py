"""Verify registered inputs, then acquire the independent controlled test bank.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_future.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 forecast the future ambiguity created by a question
BRANCH_STATUS: OPEN
OFF_MOONSHOT: matched interventions in finite reversible sign worlds
"""
from hashlib import sha256

from branching import HOME, digest, encode, journal, read, require, seal, source_hashes
from matched import origins
from acquire import COMPASS, TEMPLATES, generate, mapped_row

PIN = "203d57ed47aa572e88d49585c1bc51e14f67ab15d289cef0e2776259de89847d"
TEST_IDS = range(2100, 2164)
SEED = 3900000000


def model():
    fit = read("fit.json")
    require(digest(HOME / "fit.json") == PIN and fit["evidence"] == digest(HOME / "train_paths.json"),
            "Changed fit")
    require(all(fit[k] == v for k, v in origins().items()), "Changed training data")
    paths = read("train_paths.json")["hashes"]
    require(source_hashes(HOME, paths) == paths, "Drift in training ledger")
    return fit


def fresh(write=False):
    fit = model()
    batch = generate(TEST_IDS, SEED, mapped_row)
    raw = journal(batch.rows())
    require(batch.totals == dict(incorrect=0, ambiguous=0, reads=201326592, packet_bytes=201326592,
                                 toggles=0, rows=24576, keys=18528), "Unexpected measurements")
    hashes = source_hashes(HOME, ["fit.json", "bank.py", "train_paths.json",
                                  *("../"+str(p.relative_to(COMPASS)) for p in TEMPLATES)])
    info = dict(hashes=hashes, libraries=fit["libraries"], first_seed=SEED, stride=10000,
                streams=list(TEST_IDS), receipts=batch.digest, totals=batch.totals,
                records=sha256(raw).hexdigest())
    seal(HOME / "records.jsonl", raw, write)
    seal(HOME / "tape.json", encode(info), write)
    print("Restored", info["records"], batch.totals, flush=True)
