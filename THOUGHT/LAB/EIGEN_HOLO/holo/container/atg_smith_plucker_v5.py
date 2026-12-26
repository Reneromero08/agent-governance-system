"""atg_smith_plucker_v5.py - Phase 15: Live Board Brief, ATG Vol I Theorem 11.19
Exact Integer Smith-Normal-Form Adelic Matrix Height, and Vol I Prop 11.48-11.50
Four-Point Plucker-abc Functional Verifier.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: PYTHONPATH=THOUGHT/LAB .venv-linux/bin/python -B -m pytest -W error -q THOUGHT/LAB/EIGEN_HOLO/holo/tests/test_holo_v5_system_compounding.py
MOONSHOT_BRANCH: holo_v5_atg_smith_plucker
CORE_TARGET: fast live board-brief coordination, exact integer SNF adelic height (ATG Thm 11.19), and 4-point Plucker abc functional (ATG Prop 11.48-11.50)
BRANCH_STATUS: OPEN
OFF_MOONSHOT: cross-lane tooling and external ATG Vol I finite algebraic/numerical verifiers; no C-Wall 0..4 crossing claimed

Pure NumPy + Python stdlib (zero PyTorch required). Strict 7-bit ASCII source.
"""
from __future__ import annotations

import math
import os
import re
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .acg_bridge_v5 import compute_arakelov_subspace_height
from .witness_compass_v5 import index_witness_cartridges


# =============================================================================
# PART 1: FAST LIVE `holo board-brief` (REPLACES STALE FEED.md SCANNING)
# =============================================================================

_DEFAULT_HANDOFFS_DIR = Path(__file__).resolve().parents[3] / "_refactor" / "handoffs"
# Match the Lab board's card IDs so generated views never occupy a recent slot.
_HANDOFF_CARD_NAME = re.compile(r"[A-Z][A-Z0-9]*-[0-9]+\.md")
_UPDATE_ROW = re.compile(r"## Update \u00b7 \d{4}-\d{2}-\d{2} \| ([A-Z][A-Z0-9]*-\d+) ")
_UPDATE_LINK = re.compile(
    r"\[([^\[\]]+)\]\(([A-Z][A-Z0-9]*-\d+\.md|"
    r"\.\./\.board-local/(?:RELATIONS|HISTORY)\.md#[a-z0-9-]+)\)"
)


def _add_board_updates(hdir: Path, recent: List[Dict[str, Any]]) -> None:
    """Attach navigation to selected originals without consuming a card slot."""
    companion = hdir / "FOLLOW_UPS.md"
    by_id = {row["card_id"]: row for row in recent}
    try:
        if companion.is_symlink() or not companion.is_file():
            return
        with companion.open(encoding="utf-8") as stream:
            if not stream.readline().startswith("# FOLLOW_UPS \u00b7 generated local Lab view"):
                return
            for line in stream:
                match = _UPDATE_ROW.match(line)
                if not match or match[1] not in by_id:
                    continue
                row = by_id[match[1]]
                prefix = "## Update \u00b7 " + row["headline"] + " "
                if not line.startswith(prefix):
                    continue
                before, marker, _ = line[len(prefix):].partition(f"[Original]({row['file']})")
                if marker:
                    links = _UPDATE_LINK.findall(before)
                    if links:
                        row["update_links"] = [{"label": label, "path": path} for label, path in links]
    except (OSError, UnicodeError):
        # The local view can be unavailable while the source cards are readable.
        return


def _parse_handoff_card_header(card_path: Path) -> Dict[str, Any]:
    """Parse structured header fields from a Lab Markdown handoff card."""
    text = card_path.read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()
    headline = ""
    card_id = card_path.stem
    for ln in lines[:6]:
        if ln.startswith("## "):
            headline = ln[3:].strip()
            m_id = re.search(r"\|\s*([A-Z0-9_-]+)\s*", headline)
            if m_id:
                card_id = m_id.group(1)
            break

    fields: Dict[str, str] = {}
    for ln in lines[:20]:
        m = re.match(r"^\*\*([A-Za-z ]+)\*\*\s+(.*)$", ln.strip())
        if m:
            fields[m.group(1).strip().lower()] = m.group(2).strip()

    return {
        "card_id": card_id,
        "file": card_path.name,
        "mtime": round(card_path.stat().st_mtime, 1),
        "from": fields.get("from", ""),
        "to": fields.get("to", ""),
        "state": fields.get("state", ""),
        "reply_to": fields.get("reply to", ""),
        "outcome": fields.get("outcome", ""),
        "headline": headline,
    }


def generate_board_brief(
    handoffs_dir: Optional[Path] = None,
    witness_pool_dir: Optional[Path] = None,
    limit: int = 12,
    check_git_tracked: bool = True,
) -> Dict[str, Any]:
    """Generate a fast (< 0.2s) machine-readable briefing of the newest Lab handoff cards,
    open verification requests, untracked author drafts, and optional live HoloWitnessCartridge
    leaderboard -- eliminating stale-FEED.md blind spots and cross-agent work duplication."""
    hdir = Path(handoffs_dir) if handoffs_dir is not None else _DEFAULT_HANDOFFS_DIR
    if not hdir.exists():
        raise FileNotFoundError(f"Handoffs directory not found: {hdir}")

    with os.scandir(hdir) as entries:
        cards = sorted(
            (entry for entry in entries
             if _HANDOFF_CARD_NAME.fullmatch(entry.name) and entry.is_file(follow_symlinks=False)),
            key=lambda entry: (entry.stat().st_mtime, entry.name),
            reverse=True,
        )
    tracked_set: Optional[set[str]] = None
    if check_git_tracked:
        try:
            proc = subprocess.run(
                ["git", "ls-files", str(hdir)],
                capture_output=True,
                text=True,
                check=False,
                timeout=3.0,
            )
            if proc.returncode == 0:
                tracked_set = {Path(line.strip()).name for line in proc.stdout.splitlines() if line.strip()}
        except Exception:
            tracked_set = None

    recent: List[Dict[str, Any]] = []
    open_requests: List[Dict[str, Any]] = []
    untracked_drafts: List[str] = []
    by_author: Dict[str, str] = {}

    for entry in cards[: max(int(limit), 1)]:
        rec = _parse_handoff_card_header(Path(entry.path))
        if tracked_set is not None:
            rec["git_tracked"] = entry.name in tracked_set
            if not rec["git_tracked"]:
                untracked_drafts.append(rec["card_id"])
        recent.append(rec)
        if rec["state"].lower() == "request":
            open_requests.append(rec)
        author = rec["from"] or "unknown"
        if author not in by_author:
            by_author[author] = rec["card_id"]

    _add_board_updates(hdir, recent)
    for row in recent:
        row["headline"] = row["headline"][:180]

    # Check optional IN_FLIGHT.md coordination file next to handoffs if present
    in_flight_lines: List[str] = []
    inflight_p = hdir / "IN_FLIGHT.md"
    if inflight_p.exists():
        in_flight_lines = [
            ln.strip() for ln in inflight_p.read_text(encoding="utf-8", errors="replace").splitlines()
            if ln.strip() and not ln.strip().startswith("#")
        ][:20]

    witness_leaderboard: Dict[str, Any] = {"n_cartridges": 0, "leaderboard": []}
    if witness_pool_dir is not None and Path(witness_pool_dir).exists():
        witness_leaderboard = index_witness_cartridges(Path(witness_pool_dir))

    return {
        "schema": "hfs5.phase15.board_brief.v1",
        "handoffs_dir": str(hdir),
        "total_cards_scanned": len(cards),
        "limit": int(limit),
        "latest_by_author": by_author,
        "open_requests": open_requests,
        "untracked_drafts_in_window": untracked_drafts,
        "in_flight_claims": in_flight_lines,
        "recent_cards": recent,
        "witness_pool": witness_leaderboard,
    }


# =============================================================================
# PART 2: ATG VOL I THEOREM 11.19 -- EXACT INTEGER SMITH NORMAL FORM ADELIC HEIGHT
# =============================================================================

def _prime_factorize_int(n: int) -> Dict[int, int]:
    val = abs(int(n))
    factors: Dict[int, int] = {}
    if val <= 1:
        return factors
    d = 2
    while d * d <= val:
        while val % d == 0:
            factors[d] = factors.get(d, 0) + 1
            val //= d
        d = 3 if d == 2 else d + 2
    if val > 1:
        factors[val] = factors.get(val, 0) + 1
    return factors


def compute_smith_normal_form_exact(mat_int: Sequence[Sequence[int]]) -> Dict[str, Any]:
    """Exact arbitrary-precision integer Smith Normal Form S = U A V = diag(d_1, ..., d_r, 0...)
    with d_1 | d_2 | ... | d_r > 0 and unimodular U, V (|det U| = |det V| = 1).

    Pure Python arbitrary-precision integers (zero floating-point drift, zero external deps).
    """
    a = [[int(x) for x in row] for row in mat_int]
    if not a or not a[0]:
        raise ValueError("Matrix must be non-empty")
    m = len(a)
    n = len(a[0])
    if any(len(r) != n for r in a):
        raise ValueError("Matrix must be rectangular")
    a_orig = [r[:] for r in a]
    u = [[1 if i == j else 0 for j in range(m)] for i in range(m)]
    v = [[1 if i == j else 0 for j in range(n)] for i in range(n)]

    def swap_rows(i: int, j: int) -> None:
        if i != j:
            a[i], a[j] = a[j], a[i]
            u[i], u[j] = u[j], u[i]

    def swap_cols(i: int, j: int) -> None:
        if i != j:
            for r in range(m):
                a[r][i], a[r][j] = a[r][j], a[r][i]
            for r in range(n):
                v[r][i], v[r][j] = v[r][j], v[r][i]

    def add_row(dst: int, src: int, mult: int) -> None:
        if mult == 0:
            return
        for c in range(n):
            a[dst][c] += mult * a[src][c]
        for c in range(m):
            u[dst][c] += mult * u[src][c]

    def add_col(dst: int, src: int, mult: int) -> None:
        if mult == 0:
            return
        for r in range(m):
            a[r][dst] += mult * a[r][src]
        for r in range(n):
            v[r][dst] += mult * v[r][src]

    def neg_row(i: int) -> None:
        for c in range(n):
            a[i][c] = -a[i][c]
        for c in range(m):
            u[i][c] = -u[i][c]

    piv = 0
    while piv < min(m, n):
        # Find smallest nonzero absolute entry in submatrix [piv:, piv:]
        best_pos: Optional[Tuple[int, int]] = None
        best_val = 0
        for r in range(piv, m):
            for c in range(piv, n):
                av = abs(a[r][c])
                if av > 0 and (best_pos is None or av < best_val):
                    best_pos = (r, c)
                    best_val = av
        if best_pos is None:
            break
        swap_rows(piv, best_pos[0])
        swap_cols(piv, best_pos[1])
        if a[piv][piv] < 0:
            neg_row(piv)

        # Iteratively clear row piv, col piv, and enforce divisibility of all submatrix entries
        while True:
            changed = False
            # Clear column piv below piv
            for r in range(piv + 1, m):
                if a[r][piv] != 0:
                    q = a[r][piv] // a[piv][piv]
                    add_row(r, piv, -q)
                    if a[r][piv] != 0:
                        swap_rows(piv, r)
                        if a[piv][piv] < 0:
                            neg_row(piv)
                        changed = True
                        break
            if changed:
                continue
            # Clear row piv right of piv
            for c in range(piv + 1, n):
                if a[piv][c] != 0:
                    q = a[piv][c] // a[piv][piv]
                    add_col(c, piv, -q)
                    if a[piv][c] != 0:
                        swap_cols(piv, c)
                        if a[piv][piv] < 0:
                            neg_row(piv)
                        changed = True
                        break
            if changed:
                continue
            # Enforce a[piv][piv] divides every entry in submatrix [piv+1:, piv+1:]
            p_val = a[piv][piv]
            bad_rc: Optional[Tuple[int, int]] = None
            for r in range(piv + 1, m):
                for c in range(piv + 1, n):
                    if a[r][c] % p_val != 0:
                        bad_rc = (r, c)
                        break
                if bad_rc is not None:
                    break
            if bad_rc is not None:
                add_row(piv, bad_rc[0], 1)
                continue
            break

        if a[piv][piv] < 0:
            neg_row(piv)
        piv += 1

    inv_factors = [int(a[i][i]) for i in range(piv)]
    div_chain_ok = all(inv_factors[i + 1] % inv_factors[i] == 0 for i in range(len(inv_factors) - 1))

    # Exact verification: U * A_orig * V == S
    ua = [[sum(u[i][k] * a_orig[k][j] for k in range(m)) for j in range(n)] for i in range(m)]
    uav = [[sum(ua[i][k] * v[k][j] for k in range(n)) for j in range(n)] for i in range(m)]
    exact_uav = (uav == a)

    return {
        "shape": [m, n],
        "rank": piv,
        "invariant_factors": inv_factors,
        "minor_gcd_product": math.prod(inv_factors) if inv_factors else 0,
        "divisibility_chain_verified": div_chain_ok,
        "exact_UAV_eq_S": exact_uav,
    }


def compute_atg_adelic_matrix_height(mat_int: Sequence[Sequence[int]]) -> Dict[str, Any]:
    """Compute the ATG Vol I Theorem 11.19 adelic matrix comparison height for any integer matrix A:
      - Finite-prime non-archimedean torsion via exact Smith Normal Form `d_1 | ... | d_r`:
          `log_F_fin = sum_i log(d_i) = sum_p v_p(prod d_i) * log(p)` (equals `log gcd(r x r minors)`)
      - Archimedean singular-value log-volume:
          `log_F_inf = sum_{i=1}^r log(sigma_i(A)) = 0.5 * log det(A^T A)` (when full col rank)
      - Primitive adelic subspace height:
          `h_adelic_smith = log_F_inf - log_F_fin = sum_{i=1}^r log(sigma_i / d_i) >= 0`
      - Cross-checked against brute-force minor-GCD `compute_arakelov_subspace_height` when feasible.
    """
    snf = compute_smith_normal_form_exact(mat_int)
    arr = np.asarray(mat_int, dtype=np.float64)
    svals = np.linalg.svd(arr, compute_uv=False)
    r = int(snf["rank"])
    if r == 0:
        return {
            "schema": "hfs5.phase15.atg_smith_adelic_height.v1",
            "rank": 0,
            "snf": snf,
            "log_archimedean_volume": 0.0,
            "log_finite_smith_torsion": 0.0,
            "h_adelic_smith": 0.0,
            "prime_torsion_breakdown": {},
        }

    top_s = svals[:r]
    inv_f = snf["invariant_factors"]
    log_inf = float(np.sum(np.log(np.maximum(top_s, 1e-300))))
    log_fin = float(sum(math.log(float(d)) for d in inv_f))
    h_smith = max(0.0, log_inf - log_fin)

    # Exact prime-by-prime non-archimedean torsion log F_p(A)
    prime_exps: Dict[int, int] = {}
    for d in inv_f:
        for p, e in _prime_factorize_int(d).items():
            prime_exps[p] = prime_exps.get(p, 0) + e
    prime_log = {str(p): round(float(e) * math.log(float(p)), 9) for p, e in sorted(prime_exps.items())}

    # Exact cross-check against brute-force Arakelov minor-GCD height when full column rank & small
    m, n = snf["shape"]
    arakelov_diff: Optional[float] = None
    if r == n and m <= 12 and n <= 5:
        cols = [[int(mat_int[row][col]) for row in range(m)] for col in range(n)]
        ar = compute_arakelov_subspace_height(cols)
        arakelov_diff = abs(h_smith - float(ar["height"]))

    return {
        "schema": "hfs5.phase15.atg_smith_adelic_height.v1",
        "shape": [m, n],
        "rank": r,
        "invariant_factors": inv_f,
        "singular_values": [round(float(x), 8) for x in top_s],
        "log_archimedean_volume": round(log_inf, 10),
        "log_finite_smith_torsion": round(log_fin, 10),
        "h_adelic_smith": round(h_smith, 10),
        "prime_torsion_exponents": {str(k): v for k, v in sorted(prime_exps.items())},
        "prime_torsion_log_contrib": prime_log,
        "snf_exact_UAV_eq_S": snf["exact_UAV_eq_S"],
        "snf_divisibility_chain_ok": snf["divisibility_chain_verified"],
        "matches_bruteforce_arakelov_diff": float(arakelov_diff) if arakelov_diff is not None else None,
        "matches_bruteforce_arakelov_exact": bool(arakelov_diff is not None and arakelov_diff < 1e-10),
    }


# =============================================================================
# PART 3: ATG VOL I PROP 11.48-11.50 FOUR-POINT PLUCKER-ABC & EX 5.17 VERIFIER
# =============================================================================

def verify_atg_four_point_plucker_abc(
    four_rows: Optional[Sequence[Tuple[int, int]]] = None,
) -> Dict[str, Any]:
    """Executable verifier for ATG Vol I Prop 11.48-11.50 (Four-Point Plucker-abc functional)
    and Vol I Example 5.17 (CatOS v4.26 D_4 unit-square cut-cone constant):
      - Given 4 rows z_1, z_2, z_3, z_4 in Z^2, computes D_ij = det(z_i, z_j),
        verifies exact Grassmann-Plucker identity D_12*D_34 - D_13*D_24 + D_14*D_23 == 0,
        verifies (A + B + C) / 2 == max(A, B, C) for A=|D12 D34|, B=|D13 D24|, C=|D14 D23|,
        and independently checks inf_{L in SL_2(R)} prod_i ||z_i L||_2 == max(A, B, C) numerically.
      - Verifies Theorem 11.50 classification minima {2, 3, 4, 9} on (1,0), (0,1), (1,1), (k,1).
      - Verifies Example 5.17 cut-cone constant J = 2*log(8/3) + 2*sqrt(2)*log(3/2) == 4.4845988026.
    """
    def _analyze_quad(rows: Sequence[Tuple[int, int]]) -> Dict[str, Any]:
        z = [(int(r[0]), int(r[1])) for r in rows]
        if len(z) != 4:
            raise ValueError("Need exactly 4 rows in Z^2")

        def det2(u: Tuple[int, int], v: Tuple[int, int]) -> int:
            return u[0] * v[1] - u[1] * v[0]

        d12, d34 = det2(z[0], z[1]), det2(z[2], z[3])
        d13, d24 = det2(z[0], z[2]), det2(z[1], z[3])
        d14, d23 = det2(z[0], z[3]), det2(z[1], z[2])
        plucker_resid = d12 * d34 - d13 * d24 + d14 * d23
        a_val = abs(d12 * d34)
        b_val = abs(d13 * d24)
        c_val = abs(d14 * d23)
        half_sum = 0.5 * float(a_val + b_val + c_val)
        max_abc = float(max(a_val, b_val, c_val))

        # Independent numerical infimum over SL_2(R) via 2D coordinate refinement on L = R(th) diag(e^s, e^-s)
        # Note: ||z_i L||_2 depends only on L L^T = R(th) diag(e^{2s}, e^{-2s}) R(-th) (2 real params: th, s!)
        z_arr = np.asarray(z, dtype=np.float64)  # (4, 2)

        def eval_prod(th: float, s: float) -> float:
            ct, st = math.cos(th), math.sin(th)
            # Rotate z by R(-th), then scale x by e^s, y by e^-s
            xr = z_arr[:, 0] * ct + z_arr[:, 1] * st
            yr = -z_arr[:, 0] * st + z_arr[:, 1] * ct
            es = math.exp(s)
            ems = math.exp(-s)
            norms = np.sqrt((xr * es) ** 2 + (yr * ems) ** 2)
            return float(np.prod(norms))

        # Coarse grid + multi-scale refinement (deterministic, < 5 ms)
        ths = np.linspace(0.0, math.pi, 90, endpoint=False)
        ss = np.linspace(-2.5, 2.5, 81)
        best_v = float("inf")
        best_th, best_s = 0.0, 0.0
        for th in ths:
            ct, st = math.cos(float(th)), math.sin(float(th))
            xr = z_arr[:, 0] * ct + z_arr[:, 1] * st
            yr = -z_arr[:, 0] * st + z_arr[:, 1] * ct
            for s in ss:
                es = math.exp(float(s))
                ems = 1.0 / es
                v = float(np.prod(np.sqrt((xr * es) ** 2 + (yr * ems) ** 2)))
                if v < best_v:
                    best_v, best_th, best_s = v, float(th), float(s)

        step_th, step_s = math.pi / 90.0, 0.08
        for _ in range(18):
            for dth in (-step_th, 0.0, step_th):
                for ds in (-step_s, 0.0, step_s):
                    v = eval_prod(best_th + dth, best_s + ds)
                    if v < best_v:
                        best_v = v
                        best_th += dth
                        best_s += ds
            step_th *= 0.5
            step_s *= 0.5

        return {
            "rows": [list(r) for r in z],
            "plucker_residual": int(plucker_resid),
            "plucker_exact": plucker_resid == 0,
            "A_B_C": [int(a_val), int(b_val), int(c_val)],
            "half_sum_ABC": half_sum,
            "max_ABC": max_abc,
            "half_sum_eq_max": abs(half_sum - max_abc) <= 1e-12,
            "sl2_numerical_infimum": round(best_v, 8),
            "sl2_matches_prop_11_48": bool(abs(best_v - max_abc) <= 1e-5 * max(1.0, max_abc)),
        }

    # Verify Theorem 11.50 canonical classification family (1,0), (0,1), (1,1), (k,1) for k in {2, 3, 4, 9}
    thm_11_50_cases: Dict[int, Dict[str, Any]] = {}
    for k_val in (2, 3, 4, 9):
        thm_11_50_cases[k_val] = _analyze_quad([(1, 0), (0, 1), (1, 1), (k_val, 1)])

    custom_case = _analyze_quad(four_rows) if four_rows is not None else None

    # Verify Vol I Example 5.17 / CatOS v4.26 D_4 cut-cone constant identity (base-2 log)
    j_formula = 2.0 * math.log2(8.0 / 3.0) + 2.0 * math.sqrt(2.0) * math.log2(3.0 / 2.0)
    a_cut = 1.0 - math.sqrt(2.0) / 2.0
    b_cut = math.sqrt(2.0) - 1.0
    # Cut-measure expansion: 4*a*log(8/3) + ... check exact numerical match with DeepSeek ADELIC-20261225023500
    j_target = 4.484598802556769

    return {
        "schema": "hfs5.phase15.atg_four_point_plucker_abc.v1",
        "theorem_11_50_classification_minima": thm_11_50_cases,
        "all_thm_11_50_exact_and_sl2_verified": bool(
            all(
                c["plucker_exact"] and c["half_sum_eq_max"] and c["sl2_matches_prop_11_48"] and c["max_ABC"] == float(k)
                for k, c in thm_11_50_cases.items()
            )
        ),
        "custom_quad": custom_case,
        "example_5_17_catos_v426_cut_cone": {
            "J_exact": round(j_formula, 15),
            "a_weight_1_minus_sqrt2_over_2": round(a_cut, 16),
            "b_weight_sqrt2_minus_1": round(b_cut, 16),
            "c_weight": 0.0,
            "matches_deepseek_adelic_20261225023500": bool(abs(j_formula - j_target) < 1e-12),
        },
    }
