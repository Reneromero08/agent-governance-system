"""Strict Compass geometry envelopes, loan receipts and memory records for new studies."""
from CAT_CAS._lib import holo_schema as schema
from _lib.experiments import _compact, decode
from _lib.experiments.compass import Files, digest, need


def pack(data):
    return _compact(data, sort_keys=True).encode("ascii")


def ident(data):
    return digest(pack(data))


def move(payload):
    """Replay the two-pass byte loan including the original NumPy seed and restoration."""
    import numpy as np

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
    need(pre == post and not meter.any() and outgoing == payload, "Transfer damaged")
    return outgoing, dict(restored=True, substrate_type="catalytic_tape",
                          borrowed_region=[0, len(x)], pre_hash=pre, post_hash=post,
                          closure_law="two XORs per byte per pass")


def transition(before, after, operator, index):
    need(isinstance(operator, str) and operator and type(index) is int and index >= 0,
         "Invalid transition")
    return dict(pre_digest=ident(before), post_digest=ident(after), operator=operator, index=index)


def envelope(kind, coordinates, history, boundary):
    need(isinstance(kind, str) and kind and isinstance(boundary, str) and boundary, "Missing producer")
    need(history and history[-1]["post_digest"] == ident(coordinates), "Unbound coordinates")
    raw, receipt = move(pack(coordinates))
    obj = schema.seal_holo_object(dict(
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
        restoration=receipt))
    errors = schema.validate_holo_object(obj)
    need(not errors, f"Invalid Compass envelope: {errors}")
    return pack(obj)


def open_record(raw, pin, kind):
    """Require the external pin even for a correctly self-sealed object."""
    need(digest(raw) == pin, "Wrong external pin")
    obj = decode(raw)
    need(not schema.validate_holo_object(obj), "Invalid .holo geometry")
    need(obj["geometry"]["geometry_basis"] == kind, "Unsupported producer")
    coordinates = obj["geometry"]["coordinates"]
    expected = envelope(kind, coordinates, obj["evolution"]["path_history"], obj["projection"]["operator"])
    need(raw == expected, "Noncanonical envelope or restoration mismatch")
    return coordinates


class Memory(Files):
    """Bind each receipt to the Compass memory producer and its original name."""

    def take(self, name, pin):
        return open_record(self.lock(name), pin, "compass.memory." + name)

    def seal(self, name, obj, *, write=False):
        kind = "compass.memory." + name
        step = transition({}, obj, "retain calibration ambiguity", 0)
        raw = envelope(kind, obj, [step], "preserve unresolved pairs and issued decisions")
        pin = digest(raw)
        need(pack(open_record(raw, pin, kind)) == pack(obj), "Corrupt calibration")
        self.save(name, raw, write)
        return pin
