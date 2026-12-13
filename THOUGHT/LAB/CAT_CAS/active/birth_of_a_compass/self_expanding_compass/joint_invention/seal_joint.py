"""Publish only the native weights, certificate, provenance and old reader in the instrument.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, construct a joint phase observation from measured ambiguities
BRANCH_STATUS: OPEN
OFF_MOONSHOT: reversible two-frame software decks with exact histograms
"""
from base_joint import LAST, PIN, check, decode, digest, hashes, ident, keep, load, mode
from receipt import open_record, restore, wrap
from wave_certificate import certify
from wave_readout import inspect
from instrument import Reader

REWRITE = "7a798bb901f09254df1280b671bc06dee05af685ee2190237561dcd6162183d1"
KIND = "compass.joint_instrument.v1"
ANSWER = "compass.joint_instrument_rules.v1"
FILES = ("instrument.py", "seal_joint.py", "base_joint.py", "wave_readout.py",
         "remote_joint.py", "Table.lean", "wave_certificate.py", "../paired_search/hunter.py",
         "../paired_search/receipt.py")


def reopen(raw, pin):
    packet = open_record(raw, pin, KIND)
    check(wrap(KIND, packet) == raw and packet["runtime"] == hashes(*FILES) and
          packet["training"] == REWRITE and set(packet) == {"parent", "weights", "summary",
          "training", "runtime", "proof", "limitation"}, "Changed packet")
    state, previous = restore(packet["parent"].encode(), PIN)
    summary, bits = inspect(state, packet["weights"], packet["summary"]["bank"])
    check(summary == packet["summary"] and summary["prior"] == ident(previous) and
          packet["proof"] == certify(bits), "Disconnected measurement")
    return Reader(state["code"], bits)


def run(write):
    trained = load("rewrite.json", REWRITE)
    raw = (LAST/"generation3.holo").read_bytes()
    state, ranks = restore(raw, PIN)
    summary, bits = inspect(state, trained["weights"], trained["output"]["bank"])
    check(trained["start"] == ident(state["weights"]) and ident(ranks) == summary["prior"]
          and summary == trained["output"] and summary["score"] == [128, 0], "Missing skill")
    proof = certify(bits)
    data = dict(parent=raw.decode(), weights=trained["weights"], summary=summary,
                training=REWRITE, runtime=hashes(*FILES), proof=proof,
                limitation="exact public calibration laws, 128 signed modes, two four-bit frames")
    reader = wrap(KIND, data)
    reopened = reopen(reader, digest(reader))
    check(ident(reopened.probes) == summary["tables"], "Reopened wrong probes")
    sha = keep("reader.holo", reader, write)
    info = dict(hashes=hashes(*FILES, "reader.holo", "rewrite.json"), pin=sha,
                previous=PIN, output=summary, proof=proof)
    print(sha, keep("sealed.json", info, write))


if __name__ == "__main__":
    run(mode())
