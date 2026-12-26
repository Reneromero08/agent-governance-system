"""A sealed software reference with explicit source paths and no restoration claim."""
from CAT_CAS._lib import holo_schema as schema
from .measurement import SOURCES, readings


def cartridge(root):
    obj = schema.seal_holo_object({
        "schema_family": schema.SCHEMA_FAMILY,
        "schema_version": schema.SCHEMA_VERSION,
        "integrity_profile": schema.INTEGRITY_PROFILE,
        "materialization_mode": "materialized_fallback",
        "lifecycle_state": "initialized",
        "geometry": {"basis": "ordered_readings", "coordinates": {
            "sources": SOURCES, "values": readings(root)}},
        "carrier": {"carrier_type": "software_orbit", "substrate_status": "software_reference"},
        "evolution": {"operator_id": "identity", "path_history": []},
        "projection": {"boundary_crossed": False},
        "invariant_family": {"relations": []},
        "restoration": {"restored": False},
    })
    errors = schema.validate_holo_object(obj)
    if errors:
        raise ValueError(errors)
    return obj
