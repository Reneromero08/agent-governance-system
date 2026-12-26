"""Check the information needed to continue the receiver through a .holo record.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_trust.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 price the evidence and Q34 learn the value of a message without answer labels
BRANCH_STATUS: OPEN
OFF_MOONSHOT: privately named finite clocks with hidden message reliability
"""
from fractions import Fraction as F
from hashlib import sha256
import json
import math

import numpy as np

from trust_source import HOME, LAB, borrow, check, digest, encode, read, seal, source_hashes
from CAT_CAS._lib import holo_schema as hs
from replay_trust import fingerprints

GRID = np.arange(21)/20
UNIFORM = np.full(21, 1/21)
OP = "weighted_likelihood_then_uniform_share_v1"
OBS = "d52b0bcd61d0b330944786ef2c18f96bd19bba5c0b421bde555acd2e1978d4ac"


def evolve(w, ratio):
    check(math.isfinite(ratio) and ratio > 0, "Bad evidence")
    p = w*((1-GRID)+ratio*GRID)
    return (31*p/p.sum()+UNIFORM)/32


def raw(w):
    return np.ascontiguousarray(w, dtype="<f8").view(np.uint8)


def checksum(w):
    return sha256(raw(w).tobytes()).hexdigest()


def project(w):
    return float(w @ GRID)


def minimal_spread(mean):
    # Pick the narrowest distribution on the declared grid with that mean.
    j = min(19, int(20*mean))
    w = np.zeros(21)
    w[j+1] = 20*mean-j
    w[j] = 1-w[j+1]
    return w


def export(w, count):
    # Loan addresses depend on length alone. All payload coordinates are paid.
    data, receipt = borrow(raw(w), [94117, count])
    coords = data.view("<f8")
    check(receipt["measured"] == checksum(w), "Wrong outgoing tape")
    entry = dict(index=0, operator=OP, repetitions=count, pre_digest=checksum(UNIFORM),
                 post_digest=checksum(coords))
    obj = dict(
        schema_family=hs.SCHEMA_FAMILY, schema_version=hs.SCHEMA_VERSION,
        integrity_profile=hs.INTEGRITY_PROFILE, lifecycle_state="restored",
        materialization_mode="hybrid", claim_level="software_reference",
        geometry=dict(geometry_basis="link mixture a=i/20 in index order for i=0..20",
                      coordinates=coords.tolist(), encoding="binary64 little endian",
                      neutral_reference="all weights 1/21",
                      relation_graph="all coordinates share a normalizer and uniform redistribution",
                      constraint_set=["nonnegative", "mass one to within 1e-12"]),
        carrier=dict(carrier_type="catalytic_tape", substrate_status="software_reference"),
        evolution=dict(operator_id=OP, path_history=[entry], input="R = class to word likelihood ratio",
                       rule="v_i = w_i (1-a_i+a_i R), next_i = (31 v_i / sum(v) + 1/21)/32"),
        projection=dict(operator="sum_i a_i w_i", collapse_boundary="before the next event",
                        use="prior mixture for one forecast only", boundary_crossed=False),
        invariant_family=dict(relations=["simplex", "next predictive weight under continuation"],
                              controls=["same mean with minimum spread", "tampered coordinates"]),
        restoration=dict(substrate_type="catalytic_tape", borrowed_region=[0, receipt["bytes"]],
                         pre_hash=receipt["before"], post_hash=receipt["after"],
                         restored=receipt["before"] == receipt["after"],
                         evidence_level="software_path_roundtrip", closure_law="XOR involution"))
    return encode(hs.seal_holo_object(obj))


def restore(payload, pinned):
    # The caller must get the pin separately. A self-reported digest is insufficient.
    obj = json.loads(payload)
    check(not hs.validate_holo_object(obj), "Bad envelope")
    check(sha256(payload).hexdigest() == pinned, "Wrong external pin")
    w = np.array(obj["geometry"]["coordinates"], dtype=float)
    check(w.shape == (21,) and np.all(w >= 0) and abs(sum(w)-1) <= 1e-12, "Bad weights")
    step, = obj["evolution"]["path_history"]
    n = step["repetitions"]
    check(type(n) == int and 1 <= n <= 96 and step["post_digest"] == checksum(w), "Bad step")
    check(payload == export(w, n), "Unexpected field or failed restoration")
    return w


def counterexample():
    # Likelihood ratios are algebraic inputs, independent of the physical traces.
    result = []
    for ratios in ((F(1), F(1)), (F(3), F(33, 95))):
        w = [F(1, 21)]*21
        grid = [F(i, 20) for i in range(21)]
        for r in (*ratios, F(3)):
            v = [p*(1-a+a*r) for p, a in zip(w, grid)]
            if r == 3:
                before = [sum(p*a**k for p, a in zip(w, grid)) for k in (1, 2)]
            w = [(31*p/sum(v)+F(1, 21))/32 for p in v]
        result.append(dict(history=list(map(str, ratios)), mean=str(before[0]),
                           second=str(before[1]), after_three=str(sum(p*a for p, a in zip(w, grid)))))
    check(result[0]["mean"] == result[1]["mean"] == "1/2" and
          result[0]["after_three"] != result[1]["after_three"], "Missing witness")
    return result


def trials(streams, cuts, steps, exemplar=None):
    gaps, logdiff, sizes = [], [], []
    chain = sha256()
    records = 0
    for i, stream in enumerate(streams):
        states = [UNIFORM]
        for r in stream[:, 3]:
            states.append(evolve(states[-1], r))
        for cut in cuts:
            payload = export(states[cut], cut)
            key = sha256(payload).digest()
            chain.update(key)
            sizes.append(len(payload))
            if i == 0 and cut == cuts[0] and exemplar is not None:
                seal("trust.holo", payload, exemplar)
            w = restore(payload, key.hex())
            compressed = minimal_spread(project(w))
            for j in range(cut, cut+steps):
                mean = project(w)
                check(np.array_equal(w, states[j]), "Diverged at a continuation")
                check(abs(mean-stream[j, 0]) < 1e-12, "Independent prior mismatch")
                records += 1
                approx, ratio = project(compressed), stream[j, 3]
                if j == cut:
                    check(abs(approx-mean) < 1e-14, "Control changed first forecast weight")
                else:
                    gaps.append(abs(approx-mean))
                    logdiff.append(math.log2((1-mean+mean*ratio)/(1-approx+approx*ratio)))
                w, compressed = evolve(w, ratio), evolve(compressed, ratio)
            check(np.array_equal(w, states[cut+steps]), "Terminal mismatch")
    return dict(cuts=cuts, steps=steps, handoffs=len(sizes), priors_checked=records,
                digest_chain=chain.hexdigest(), min_bytes=min(sizes), max_bytes=max(sizes),
                later_priors=len(gaps), changed_over_1e_12=sum(d > 1e-12 for d in gaps),
                mean_absolute_gap=round(float(np.mean(gaps)), 12),
                full_minus_control_log_bits=round(float(np.mean(logdiff)), 12))


def run(batch, write=False):
    check(digest("observable.json") == OBS and
          read("observable.json")["digests"] == fingerprints(batch), "Wrong replay")
    streams = batch[1][1:].reshape(-1, 96, 5)
    switches = trials(streams, [32, 64], 32, write)
    interior = trials(streams, [16, 48, 80], 16)
    result = dict(hashes=source_hashes(HOME, ["memory_trust.py", "observable.json", "trust.holo"]),
                  validator=digest(LAB/"CAT_CAS/_lib/holo_schema.py"),
                  witness=counterexample(), switches=switches, interior=interior,
                  coordinate_bytes=168, extra_sensor_trials=0,
                  scope="Retrospective continuation of the receiver state on recorded evidence")
    seal("handoff.json", result, write)
    print("Handoff", digest("handoff.json"), flush=True)
    return result
