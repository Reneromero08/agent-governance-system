"""Typed .holo boundary for the policy, the unresolved relation and the earlier trust record.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 invent a reversible sensor and Q34 transfer the ability to build one
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite anonymous phase instruments, software only
"""
import numpy as np

from ledger import (HERE, LAB, LIMIT, WIDTH, add_reading, canonical, cells, check, decode,
                    digest, filehash, ident, legal, pack, residual, span)
from CAT_CAS._lib import holo_schema as schema

POLICY = "compass.native_eigen_pointer.v1"
FAMILY = "compass.collision_relation.v1"
SCHEMA_HASH = filehash(LAB/"CAT_CAS/_lib/holo_schema.py")
TRUST = "7983d023c4234d63025465345a72c3ae1443b76ffeaf85274511fd1f742c5dc2"


def move(payload):
    # XOR copy through nonzero borrowed bytes. No implicit storage in the loan.
    x = np.frombuffer(payload, dtype=np.uint8)
    loan = np.random.default_rng([4701, len(x)]).integers(0, 256, len(x), dtype=np.uint8)
    pre = digest(loan.tobytes())
    meter = np.zeros_like(x)
    for i in range(2):
        meter ^= loan
        loan ^= x
        meter ^= loan
        loan ^= x
        if i == 0:
            outgoing = meter.tobytes()
    post = digest(loan.tobytes())
    check(pre == post and not meter.any() and outgoing == payload, "Transfer damaged")
    return outgoing, dict(restored=True, substrate_type="catalytic_tape",
                          borrowed_region=[0, len(x)], pre_hash=pre, post_hash=post,
                          closure_law="two XORs per byte per pass")


def transition(before, after, operator, index):
    return dict(pre_digest=ident(before), post_digest=ident(after), operator=operator, index=index)


def envelope(kind, coordinates, history, boundary):
    raw, receipt = move(pack(coordinates))
    return pack(schema.seal_holo_object(dict(
        schema_family=schema.SCHEMA_FAMILY, schema_version=schema.SCHEMA_VERSION,
        integrity_profile=schema.INTEGRITY_PROFILE, lifecycle_state="restored",
        materialization_mode="hybrid", claim_level="software_reference",
        geometry=dict(geometry_basis=kind, coordinates=decode(raw), neutral_reference="no outcomes",
                      relation_graph="phase responses and equalities of preparations",
                      constraint_set=["exact typed fields", "no hidden wiring or target"]),
        carrier=dict(carrier_type="catalytic_tape", substrate_status="software_reference"),
        evolution=dict(operator_id=kind, path_history=history),
        projection=dict(operator=boundary, boundary_crossed=False,
                        collapse_boundary="commit one proposal before a trial"),
        invariant_family=dict(relations=["loan return", "retained distinctions"],
                              controls=["erase phase", "forget installed measurements"]),
        restoration=receipt)))


def open_record(raw, pin, kind):
    check(digest(raw) == pin, "Wrong external pin")
    obj = decode(raw)
    check(not schema.validate_holo_object(obj), "Invalid .holo geometry")
    check(obj["geometry"]["geometry_basis"] == kind, "Unsupported producer")
    return obj["geometry"]["coordinates"]


def export_policy(weights):
    return envelope(POLICY, weights, [transition({}, weights, "self-training", 0)],
                    "rank unused buttons")


def import_policy(raw, pin):
    from pointer import Pointer
    w = open_record(raw, pin, POLICY)
    check(export_policy(w) == raw, "Extra policy information")
    return Pointer.load(w)


def inspect_trust(raw):
    # Only the known CAT_CAS producer can enter this legacy path. Preserve
    # all 21 weights and compare the continuation after a unitary basis change.
    import torch
    kind = "link mixture a=i/20 in index order for i=0..20"
    w = torch.tensor(open_record(raw, TRUST, kind), dtype=torch.float64)
    check(len(w) == 21 and min(w) >= 0 and abs(w.sum()-1) < 1e-12, "Trust simplex")
    a = torch.arange(21, dtype=torch.float64)/20
    spectrum = torch.fft.fft(w, norm="ortho")
    restored = torch.fft.ifft(spectrum, norm="ortho").real
    maximum = float((w-restored).abs().max())
    for ratio in (3., .125, 1., 2., .5):
        def advance(v):
            t = v*(1-a+ratio*a)
            return (31*t/t.sum()+1/21)/32
        w, restored = advance(w), advance(restored)
        maximum = max(maximum, float((w-restored).abs().max()))
    check(maximum < 1e-13, "Lost trust coordinates")
    return dict(coordinates=21, steps=5, tolerance=1e-13, passed=True)


def inspect_episode(ep):
    check(set(ep) == {"survey", "trials"}, "Unexpected episode fields")
    obs = ep["survey"]
    check(set(obs) == {"lines", "response", "public"}, "Unexpected calibration")
    lines, phases, labels = obs["lines"], obs["response"], obs["public"]
    check(type(lines) is int and 4 <= lines <= 12 and 3 <= len(phases) <= 32 and
          all(type(r) is int and 0 < r < 2**lines for r in phases), "Bad calibration")
    check(len(labels) == 12 and all(type(x) is int for x in labels) and
          labels == canonical(labels), "Bad initial partition")
    check(len(ep["trials"]) <= LIMIT, "Over budget")
    tested, accepted = [], []
    for trial in ep["trials"]:
        check(set(trial) == {"word", "bits", "proof"}, "Extra trial data")
        word = trial["word"]
        program = legal(word, len(phases))
        if residual(phases, word):
            check(trial["bits"] is None and trial["proof"] is None, "Unstable evidence")
            continue
        tested.append(program)
        refined = add_reading(labels, trial["bits"])
        if cells(refined) > cells(labels):
            check(type(trial["proof"]) is str and len(trial["proof"]) == 64 and
                  len(bytes.fromhex(trial["proof"])) == 32, "Uncertified instrument")
            accepted.append(word)
            labels = refined
        else:
            check(trial["proof"] is None, "Redundant promotion")
    unseen = len(phases)-span(phases)-span(tested)
    if cells(labels) == len(labels):
        status = "pilots separated"
    elif unseen == 0:
        status = "span exhausted"
    elif len(ep["trials"]) == LIMIT:
        status = "budget exhausted"
    else:
        status = "continue"
    return dict(labels=labels, instruments=accepted, untested_dimension=unseen, status=status)


def export_memory(episodes):
    # Preserve every equivalence class and executable program, not a winner.
    coordinates = []
    history = []
    prior = []
    for ep in episodes:
        state = inspect_episode(ep)
        coordinates.append(dict(observations=ep, relation=state))
        history.append(transition(prior, coordinates, "extend_observation_bank", len(history)))
        prior = list(coordinates)
    return envelope(FAMILY, coordinates, history, "choose a remaining collision")


def import_memory(raw, pin):
    coords = open_record(raw, pin, FAMILY)
    episodes = [item["observations"] for item in coords]
    check(episodes and raw == export_memory(episodes), "Unreplayable family")
    return episodes
