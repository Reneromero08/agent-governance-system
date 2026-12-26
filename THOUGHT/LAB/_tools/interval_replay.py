"""One diagnostic at the Phase 32 decision boundary. No HOLO driver execution."""
import ast
from hashlib import sha256
from pathlib import Path

from _lib.verification.interval import certify_interval
from _tools.lab_drift import blobs

SOURCE = "EIGEN_HOLO/holo/container/compass_harvest_v5.py"
HELPER = "_lib/verification/interval.py"
PINS = {SOURCE: "5cae569b2f0d74ff250c5f5d117a81d8e1854da20ed1112cb1279fec4c75948f",
        HELPER: "d076778256827627b8f69024deb02df0cb384db5255546412819e4dfb68330e0"}


def links(head, files):
    if any(files.get(p) != h for p, h in PINS.items()):
        raise ValueError("Phase 32 diagnostic unavailable or changed")
    issues = []
    data = dict(blobs(head, PINS, issues, PINS))
    if issues or data.keys() != PINS.keys():
        raise ValueError("Phase 32 evidence bytes differ")
    if sha256((Path(__file__).resolve().parents[1] / HELPER).read_bytes()).hexdigest() != PINS[HELPER]:
        raise ValueError("Interval helper changed")
    fn, = [node for node in ast.parse(data[SOURCE]).body if isinstance(node, ast.FunctionDef)
           and node.name == "certify_law_two_sided_interval"]
    y = t = 1.0
    e = 2.0 ** -54
    # Reproduce the pinned upper-endpoint comparison without importing the experiment.
    result = certify_interval(y, t, e)
    if not (abs(y) + e <= t and result["decision"] == "ABSTAIN_COMPATIBLE_UNCERTIFIED"):
        raise ValueError("Interval boundary discrepancy did not reproduce")
    yield dict(path=SOURCE, line=fn.lineno, target=HELPER, pins=PINS, result=result,
               name="y=t=1 e=2^-54", kind="rounded upper bound certifies, exact bound abstains")
