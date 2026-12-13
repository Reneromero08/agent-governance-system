"""Build anonymous worlds from measured signs and validate the previous calibration.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_memory.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 infer transferable memory from local evidence
BRANCH_STATUS: OPEN
OFF_MOONSHOT: anonymous finite observers on reversible sign panels
"""
from hashlib import sha256
from pathlib import Path
import json
import sys

HOME = Path(__file__).resolve().parent
sys.path.insert(0, str(HOME.parents[3]))
from CAT_CAS._lib.compass_beliefs import translations, visible, vote
from CAT_CAS._lib.compass_generation import COMPASS, TEMPLATES, generate
from CAT_CAS._lib.compass_panels import mapped_row, plan
from CAT_CAS._lib.compass_replay import buyer, encode, journal, ordered_rows, source_hashes

SEED = 4500000000
STREAMS = range(2500, 2596)
RAW = HOME/"records.jsonl"
PINS = {
    "PROTOCOL.md": "1229617377709339eb665b4fcab116d4055e34ccb4b99bf866f4a2a46ef837a4",
    "../future_questions/SHA256SUMS": "3483c923de633fc90ee4269457503d422d3c85d2820b9dacb4a95e293f48d424",
    "../future_questions/clock.json": "0be8bf3384b0de51d3a2e9bddace27ee495987cc6a51c4968ee5bbbd203a2977",
    "../future_questions/Horizon.lean": "4a61b3c10e6c7dd287fcbbdf4f58c93f4ff71c7c0a9ffd5eb523a77fbdcd3a82",
}


def require(ok, why):
    if not ok:
        raise ValueError(why)


def digest(name):
    return sha256((HOME/name).read_bytes()).hexdigest()


def read(name):
    return json.loads((HOME/name).read_bytes())


def check_file(name, contents, write=False):
    f = HOME/name
    if write and not f.exists():
        with f.open("xb") as out:
            out.write(contents)
    require(f.read_bytes() == contents, "Changed artifact "+name)


def inputs():
    require(source_hashes(HOME, PINS) == PINS, "Changed protocol or predecessor")
    code = ("generation", "panels", "measurements", "beliefs", "replay")
    libs = {k: digest(HOME.parents[2]/"_lib"/("compass_"+k+".py")) for k in code}
    hashes = source_hashes(HOME, [*PINS, "tapes.py", *("../"+str(p.relative_to(COMPASS)) for p in TEMPLATES)])
    return dict(hashes=hashes, libraries=libs, streams=list(STREAMS), first_seed=SEED, stride=10000)


def measure(write=False):
    info = inputs()
    batch = generate(STREAMS, SEED, mapped_row)
    require(batch.totals == dict(incorrect=0, ambiguous=0, reads=301989888, packet_bytes=301989888,
                                 toggles=0, rows=24576, keys=27744), "Unexpected acquisition")
    check_file(RAW.name, journal(batch.rows()), write)
    receipt = dict(**info, totals=batch.totals, records=digest(RAW.name), receipts=batch.digest)
    check_file("tape.json", encode(receipt), write)
    print("Restored tape", receipt["records"], batch.totals, flush=True)


def blocks():
    info = read("tape.json")
    require(all(info[k] == v for k, v in inputs().items()), "Bank mismatch")
    raw = RAW.read_bytes()
    require(sha256(raw).hexdigest() == info["records"], "Measurement drift")
    rows = ordered_rows(raw, ((s, i) for s in STREAMS for i in range(96)))
    for s in STREAMS:
        yield s, [next(rows) for _ in range(96)]
    require(next(rows, None) is None, "Extra records")


def public(row):
    x = visible([256-v if row["public"] >> j & 1 else v for j, v in enumerate(row["zero"][:48])])
    require(x == row["public"], "Public vote failed")
    return translations(x)


def purchase(row, word, site):
    y = vote(buyer(row["zero"], word)(site))
    require(y in (0, 1) and y == (word >> site & 1), "Bad purchase")
    return y
