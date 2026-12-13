"""Reproduce the two cache controls solely from their archived measurements."""
from __future__ import annotations

import json
from fractions import Fraction
from pathlib import Path

from .costs import Point, PointResult
from .schema import sha256_record
from .typing_and_feasibility import rational

_ROOT = Path(__file__).resolve().parents[2] / "CAT_CAS/active/entropy_hardening"
_PAYLOADS = {
    "evidence_eh09.json": "b712ab9d223c9b7960287f30b82534b3ef2ea308cd8997580f6370372fe1a62d",
    "evidence_eh09b_phenom.json": "f3d8d0a0e1efcd8b93b28191b6cb91b8f43c38214ebd045f03229e2779ba14a7",
}


def checked_payload(name: str, data: dict) -> dict:
    """Bind the original sweep independently of a later mechanism reseal."""
    clean = {k: v for k, v in data.items() if k not in {"formalgen_certification", "receipt"}}
    if sha256_record(clean) != _PAYLOADS[name]:
        raise ValueError(f"{name} measurements differ from the reviewed cache experiment")
    return clean


def _read(name: str) -> dict:
    try:
        return checked_payload(name, json.loads((_ROOT / name).read_bytes()))
    except OSError as exc:
        raise ValueError(f"Missing archived sweep: {name}") from exc


def _fit(matrix, y):
    """Solve XᵀX β = Xᵀy over rationals. Lean checks the proposed coefficients."""
    columns = list(zip(*matrix))
    gram = [[sum(a*b for a, b in zip(col, other)) for other in [*columns, y]] for col in columns]
    for i, row in enumerate(gram):
        pivot = row[i]
        if not pivot:
            raise ValueError("Singular cache design")
        gram[i] = [v / pivot for v in row]
        for j, other in enumerate(gram):
            if i != j:
                gram[j] = [v - other[i] * c for v, c in zip(other, gram[i])]
    beta = tuple(row[-1] for row in gram)
    avg = sum(y) / len(y)
    rss = sum((v - sum(a*b for a, b in zip(row, beta)))**2 for v, row in zip(y, matrix))
    tss = sum((v - avg)**2 for v in y)
    return beta, round(1 - rss / tss, 6)


def timing(src: Point, p: Point) -> PointResult | None:
    d = _read("evidence_eh09.json")
    rows = d["catalytic_sweep_rows"]
    size = src["working_set_bytes"]
    table = {rational(row["n_bytes"]): rational(row["median_cyc"]) for row in rows}
    if size not in table:
        return None
    tiers = [p[k] for k in ("l1d_bytes", "l2_bytes", "l3_bytes")]
    matrix = [[Fraction(1), n/64, *(max(Fraction(0), (n-t)/64) for t in tiers)] for n in table]
    beta, r2 = _fit(matrix, list(table.values()))
    measured = d["fits_cross_tier_256B_to_48MB"]["median_cyc"]["hw_cache_tier_null"]["R2"]
    failures = sum(r["restore_fails"] for r in rows)
    if failures or len(table) != 14 or r2 != rational(measured):
        raise ValueError("Cache latency fit or restoration mismatch")
    return {"median_cycles": table[size], "restore_fails": Fraction(failures),
            "working_set_verified_bytes": size}, (*beta, r2)


def thickness(src: Point, p: Point) -> PointResult | None:
    d = _read("evidence_eh09b_phenom.json")
    rows = d["phenom_sweep_rows"]
    size = src["working_set_bytes"]
    table = {rational(r["working_set_bytes"]): rational(r["phase58_geometry"]["boundary_thickness_nn_mean"])
             for r in rows}
    if size not in table:
        return None
    if any(r["working_set_bytes"] != 2 * r["tape_bytes"] for r in rows):
        raise ValueError("Phenom working set must count both tape and key")
    tiers = [p[k] for k in ("phenom_l1d_bytes", "phenom_l2_bytes", "phenom_l3_bytes")]
    matrix = [[Fraction(1), *(Fraction(n > t) for t in tiers)] for n in table]
    beta, r2 = _fit(matrix, list(table.values()))
    l1 = d["fits_l1_only_256B_to_4KB"]["phase58_thickness"]
    cross = d["fits_cross_tier_256B_to_8MB"]["phase58_thickness_nn_mean"]
    failures = sum(r["restore_fails"] for r in rows)
    if failures or len(table) != 12 or r2 != rational(cross["phenom_cache_tier_null"]["R2"]):
        raise ValueError("Cache thickness fit or restoration mismatch")
    return {"thickness_nn": table[size], "restore_fails": Fraction(failures)}, (
        *beta, r2, rational(l1["log2_N"]["R2"]), rational(cross["area_N_2_3"]["R2"]))
