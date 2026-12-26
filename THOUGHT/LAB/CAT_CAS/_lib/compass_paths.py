"""Physical storage for Compass studies and their immutable, pre-move identifiers.

FRAME: calibration. Identifiers in receipts are relative to the original Compass
root. Only the first, explicitly registered component changes. Neither lookup
performs a filesystem search or silently falls back to a file with the same name.
"""
from pathlib import Path

COMPASS = Path("CAT_CAS/active/birth_of_a_compass")
HOME = Path(__file__).resolve().parents[2] / COMPASS
GROUPS = {
    "geometry": """
        geometry_of_knowability discovery_law scientific_compass blind_geometry
        complementary_observers hidden_groups collective_obstruction divisor_tesseract
        diagnosing_ambiguity observer_capacity radical_readout shared_world
        task_equivalence two_paths""".split(),
    "instruments": """
        instrument_invention teaching_invention independent_instruments
        independent_routes autonomous_expansion coordinate_invention coordinate_repair
        language_growth new_measurements blind_refinement blind_landing
        coherent_substitution composition_audit checking_the_instrument
        intervention_calibration self_calibration""".split(),
    "inquiry": """
        active_inquiry prediction_control when_to_stop steering_inquiry
        future_questions strategy_audit arbitrary_pairs probing_cycles
        buying_stability missing_link selective_resolution placement_advice
        placement_gap fresh_outcomes""".split(),
    "phase": """
        hidden_phase hidden_stride hidden_timescale hidden_order missing_ticks
        lost_origin moving_reference active_cadence phase_transfer phase_confidence
        calibration_drift calibration_stock noisy_calibration""".split(),
    "memory": """
        anonymous_memory frequency_memory adaptive_memory challenge_memory
        timing_inquiry commitment_distance rule_recall prior_revision online_map
        partial_trust budgeted_trust autonomous_trust forecast_validation""".split(),
    "cooperation": """
        asking_for_help ambiguous_peers peer_projection distributed_capacity
        partial_overlap joint_sampling checking_replay blind_supports blind_deployment
        fault_depth recovery_vote repair_geometry unknown_geometry wiring_invariance""".split(),
}
TOPIC = {name: topic for topic, names in GROUPS.items() for name in names}
if len(TOPIC) != sum(map(len, GROUPS.values())):
    raise ValueError("Duplicate Compass study")


def study(name):
    """Study ID or Compass-relative artifact -> canonical relative path."""
    path = Path(name)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"Expected a Compass-relative name: {path}")
    if path.parts and path.parts[0] in TOPIC:
        return Path("studies") / TOPIC[path.parts[0]] / path
    return path


def identifier(name):
    """Inverse for receipts, including the historical FormalGen source_ref."""
    path = Path(name)
    if path.parts[:1] != ("studies",) or len(path.parts) < 3:
        return path
    old = Path(*path.parts[2:])
    if study(old) != path:
        raise ValueError(f"Unknown study location: {name}")
    return old


def _translate(path, translate):
    path = Path(path)
    for root in (COMPASS, HOME, Path("THOUGHT/LAB") / COMPASS):
        if path.is_relative_to(root):
            return root / translate(path.relative_to(root))
    return path


def physical(path):
    """Translate an evidence key at the filesystem or Git boundary."""
    return _translate(path, study)


def recorded(path):
    """Keep relative paths inside archived evidence in their original namespace."""
    return _translate(path, identifier)


def sensor_paths(entry):
    """Ordered dependency chain of the original top-level sensor imports."""
    chain = (
        "forecast_validation", "repair_geometry", "hidden_stride", "lost_origin",
        "blind_landing", "missing_link", "hidden_order", "active_cadence",
        "missing_ticks", "hidden_phase", "phase_confidence", "noisy_calibration",
        "phase_transfer", "frequency_memory", "buying_stability", "checking_replay",
        "joint_sampling",
    )
    return [str(HOME / study(name)) for name in chain[chain.index(entry):]]
