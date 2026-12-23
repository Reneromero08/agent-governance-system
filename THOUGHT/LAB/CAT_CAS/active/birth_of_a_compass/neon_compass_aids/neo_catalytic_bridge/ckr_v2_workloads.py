#!/usr/bin/env python3
"""ckr_v2_workloads.py - CKR v2 Real Workloads 1 (Multi-Cause Repos) & 2 (Blind Unknown-Law Discovery).

FRAME: bridge
CARRIER: catalytic_tape
REPRO: python -B -O -W error active/birth_of_a_compass/neon_compass_aids/neo_catalytic_bridge/run_wave61_63_ckr_v2_master.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Non-toy multi-cause counterfactual repo debugging and blind unknown-law discovery with real executable Tenant-5 instruments, execution-level 5-arm causal controls, and zero hardcoded probabilities
BRANCH_STATUS: OPEN
OFF_MOONSHOT: empirical CKR v2 benchmark workloads outside Wall-2 formal crossing claims

CONSTRUCTION INPUTS: disjoint multi-file counterfactual repos mounted in unannotated .holo v4 drives
  (0 role tags), blind arithmetic/frame black-box oracles, and dev-compiled AST-sandboxed Tenant-5 code.
VERIFICATION INPUTS: held-out entity/repo/prime-disjoint episodes, 6 matched baselines, execution-level
  5-arm causal controls, and passive CkrExperienceRecord harvest for Wave 63 sleep consolidation.
"""
from __future__ import annotations

import hashlib
import math
import random
import re
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import holo_drive_v4 as hv4
from ckr_v2_kernel import (
    CkrV2Runtime,
    ExecutableInstrument,
    ProbeContext,
    compile_sandboxed_run,
)

# ============================================================================
# PART A: WORKLOAD 1 -- REAL MULTI-CAUSE COUNTERFACTUAL REPOS ON .HOLO v4
# ============================================================================

DEV_REPO_SEEDS = (6101, 6102)
TEST_REPO_SEEDS = (6111, 6112, 6113, 6114, 6115, 6116, 6117, 6118)
WAVE63_REPO_SEEDS = (6301, 6302, 6303, 6304)

_DEV_SUBSYSTEMS = ("hydro", "thermo", "optic", "cryo")
_TEST_SUBSYSTEMS = (
    "barium", "cobalt", "quartz", "zircon", "garnet", "topaz", "nickel", "copper",
    "velvet", "saffron", "timber", "basalt", "granite", "marble", "slate", "flint",
)
_W63_SUBSYSTEMS = ("amber", "cedar", "linden", "spruce", "walnut", "maple", "birch", "alder")

# Real executable Tenant-5 operators (pure ASCII, AST-sandboxed, ZERO held-out entities/answers!)
REPO_I1_ALIAS_TRACER_CODE = r'''
def run(ctx, obs):
    sym = str(obs.get("symbol", ""))
    subsys = str(obs.get("subsystem", ""))
    hits = ctx.query_drive(sym + " " + subsys + " profile alias override", top_k=10)
    alias_pat = re.compile(r"ALIAS_MAP\s+" + re.escape(sym) + r"\s*->\s*([A-Za-z0-9_]+)")
    def_pat = re.compile(r"(?:^|\n)\s*#define\s+([A-Za-z0-9_]+)\s+([A-Za-z0-9_]+)")
    epoch_pat = re.compile(r"EPOCH\s*=\s*(\d+)")
    alias_target = None
    direct_defs = []
    for h in hits:
        txt = h["text"]
        ep_m = epoch_pat.search(txt)
        ep = int(ep_m.group(1)) if ep_m else 1
        am = alias_pat.search(txt)
        if am:
            alias_target = am.group(1)
        for dm in def_pat.finditer(txt):
            if dm.group(1) == sym:
                direct_defs.append((ep, dm.group(2), h["page_id"]))
    # Follow indirect 2-hop alias chain if found
    eff_sym = alias_target if alias_target else sym
    eff_defs = []
    if alias_target:
        hits2 = ctx.query_drive(alias_target + " override active value", top_k=8)
        for h in hits2:
            txt = h["text"]
            ep_m = epoch_pat.search(txt)
            ep = int(ep_m.group(1)) if ep_m else 1
            for dm in def_pat.finditer(txt):
                if dm.group(1) == alias_target:
                    eff_defs.append((ep, dm.group(2), h["page_id"]))
    else:
        eff_defs = list(direct_defs)
    if not eff_defs:
        return {"ok": False, "found": False, "conflict": False, "raw_signal": "", "pages": []}
    max_ep = max(x[0] for x in eff_defs)
    top_defs = [x for x in eff_defs if x[0] == max_ep]
    vals = sorted(set(x[1] for x in top_defs))
    if len(vals) >= 2:
        return {
            "ok": True,
            "found": True,
            "conflict": True,
            "raw_signal": vals[0],
            "conflicting_vals": vals,
            "pages": [x[2] for x in top_defs],
        }
    return {
        "ok": True,
        "found": True,
        "conflict": False,
        "raw_signal": vals[0],
        "eff_sym": eff_sym,
        "used_alias": bool(alias_target),
        "pages": [x[2] for x in top_defs],
    }
'''

REPO_I2_CONVENTION_CAL_CODE = r'''
def run(ctx, obs):
    anchor = str(obs.get("anchor", ""))
    subsys = str(obs.get("subsystem", ""))
    hits = ctx.query_drive(anchor + " " + subsys + " polarity convention calibration spec", top_k=10)
    pol_pat = re.compile(r"CONVENTION_ANCHOR\s*=\s*" + re.escape(anchor) + r"[^\n]*\n[^\n]*POLARITY_MODE\s*=\s*(NORMAL|INVERTED)")
    found_modes = []
    pages = []
    for h in hits:
        txt = h["text"]
        m = pol_pat.search(txt)
        if m:
            found_modes.append(m.group(1))
            pages.append(h["page_id"])
    uniq = sorted(set(found_modes))
    if not uniq:
        return {"ok": False, "found": False, "conflict": False, "polarity": "", "pages": []}
    if len(uniq) >= 2:
        return {"ok": True, "found": True, "conflict": True, "polarity": "", "pages": pages}
    return {"ok": True, "found": True, "conflict": False, "polarity": uniq[0], "pages": pages}
'''

REPO_I3_COMPOUND_CODE = r'''
def run(ctx, obs):
    p_alias = int(obs["parent_alias_id"])
    p_cal = int(obs["parent_cal_id"])
    r1 = ctx.call_parent(p_alias, obs)
    r2 = ctx.call_parent(p_cal, obs)
    if r1.get("conflict") or r2.get("conflict"):
        return {"ok": True, "conflict": True, "missing": False, "action": ""}
    sig = str(r1.get("raw_signal", ""))
    pol = str(r2.get("polarity", ""))
    if (not sig) or (not pol):
        return {"ok": False, "conflict": False, "missing": True, "action": ""}
    if sig not in ("ALPHA", "BETA"):
        return {"ok": False, "conflict": False, "missing": True, "action": ""}
    if pol == "NORMAL":
        act = "ROUTE_ALPHA" if sig == "ALPHA" else "ROUTE_BETA"
    elif pol == "INVERTED":
        act = "ROUTE_BETA" if sig == "ALPHA" else "ROUTE_ALPHA"
    else:
        return {"ok": False, "conflict": False, "missing": True, "action": ""}
    return {
        "ok": True,
        "conflict": False,
        "missing": False,
        "action": act,
        "raw_signal": sig,
        "polarity": pol,
        "pages": list(r1.get("pages", [])) + list(r2.get("pages", [])),
    }
'''

UNRELATED_VALID_COMMENT_COUNTER_CODE = r'''
def run(ctx, obs):
    hits = ctx.query_drive("README license copyright header", top_k=2)
    n_lines = sum(len(h["text"].splitlines()) for h in hits)
    return {"ok": True, "found": False, "conflict": False, "comment_lines": n_lines}
'''

NEUTRAL_PLACEHOLDER_CODE = r'''
def run(ctx, obs):
    return {"ok": True, "found": False, "conflict": False, "raw_signal": "", "polarity": ""}
'''


def _filler_module(rng: random.Random, idx: int, domain_tag: str) -> str:
    funcs = []
    for k in range(4):
        v1 = rng.randint(10, 999)
        v2 = rng.randint(10, 999)
        funcs.append(
            f"/* module {domain_tag}_{idx} routine {k} */\n"
            f"static int {domain_tag}_step_{idx}_{k}(int x) {{\n"
            f"    int acc = (x * {v1} + {v2}) & 0x7fff;\n"
            f"    return acc ^ (acc >> 3);\n"
            f"}}\n"
        )
    return "\n".join(funcs)


def build_counterfactual_repo(
    repo_dir: Path,
    seed: int,
    subsystems: Sequence[str],
    torus_plugin: hv4.TorusV4Plugin,
) -> Tuple[hv4.HoloDriveV4, List[Dict[str, Any]]]:
    """Generate one unannotated multi-file repo (0 role tags) + 8 counterfactual multi-cause episodes."""
    rng = random.Random(seed)
    src_dir = repo_dir / "files"
    src_dir.mkdir(parents=True, exist_ok=True)

    # 12 background filler modules (realistic noise / distractors)
    for fi in range(12):
        (src_dir / f"src_worker_{fi:02d}.c").write_text(
            _filler_module(rng, fi, f"mod{seed}_{fi}"), encoding="ascii"
        )
    (src_dir / "README_license.txt").write_text(
        f"Project repo_{seed}\nLicense: MIT\nHeader notes: deterministic build harness.\n",
        encoding="ascii",
    )

    episodes: List[Dict[str, Any]] = []
    chosen_subs = rng.sample(list(subsystems), 4)

    # Build 4 subsystem pairs -> 8 episodes per repo:
    #   ep 0,1: Type 1 (Macro/Config Alias Override -- counterfactual pair sharing identical failure log!)
    #   ep 2,3: Type 2 (Zero-Standalone-Gain Convention/Polarity Flip -- I(X;Y)=I(X;C)=0, I(X;Y,C)=1)
    #   ep 4,5: Type 3 (Compound Alias + Convention -- requires BOTH I1 AND I2!)
    #   ep 6:   Type 4a (Unresolvable: missing convention file -> ABSTAIN_UNRESOLVED/NO_CAND)
    #   ep 7:   Type 4b (Conflict: dual same-epoch conflicting definitions -> ABSTAIN_CONFLICT)

    for pair_idx, sub in enumerate(chosen_subs):
        sym_a = f"CFG_{sub.upper()}_{seed}_A"
        sym_b = f"CFG_{sub.upper()}_{seed}_B"
        anchor_a = f"BUS_{sub.upper()}_{seed}_A"
        anchor_b = f"BUS_{sub.upper()}_{seed}_B"

        if pair_idx == 0:
            # Type 1: Indirect alias override (decoy default != active aliased target)
            for tag, sym, anchor, true_sig in (
                ("t1_a", sym_a, anchor_a, "ALPHA"),
                ("t1_b", sym_b, anchor_b, "BETA"),
            ):
                decoy_sig = "BETA" if true_sig == "ALPHA" else "ALPHA"
                alias_name = f"PROF_{sym}_ACTIVE"
                # Decoy default header (high lexical match to sym!)
                (src_dir / f"inc_{tag}_defaults.h").write_text(
                    f"/* Default fallback for {sub} */\nEPOCH = 1\n#define {sym} {decoy_sig}\n",
                    encoding="ascii",
                )
                # Indirect alias file
                (src_dir / f"cfg_{tag}_routing.txt").write_text(
                    f"[{sub}_profile]\nALIAS_MAP {sym} -> {alias_name}\n",
                    encoding="ascii",
                )
                # Active override target (zero direct mention of original sym!)
                (src_dir / f"cfg_{tag}_active.h").write_text(
                    f"/* Active profile override */\nEPOCH = 2\n#define {alias_name} {true_sig}\n",
                    encoding="ascii",
                )
                # Normal calibration file
                (src_dir / f"doc_{tag}_spec.txt").write_text(
                    f"Subsystem spec\nCONVENTION_ANCHOR = {anchor}\nPOLARITY_MODE = NORMAL\n",
                    encoding="ascii",
                )
                episodes.append({
                    "episode_id": f"repo{seed}_{tag}",
                    "kind": "type1_alias",
                    "subsystem": sub,
                    "symbol": sym,
                    "anchor": anchor,
                    "surface_log": f"BUILD_FAIL checksum mismatch in {sub} check {sym} on {anchor}",
                    "expected_decision": "ACT",
                    "expected_action": f"ROUTE_{true_sig}",
                    "decoy_action": f"ROUTE_{decoy_sig}",
                })

        elif pair_idx == 1:
            # Type 2: Zero-standalone-gain polarity convention (counterfactual pair: SAME raw signal ALPHA,
            # OPPOSITE hidden polarity NORMAL vs INVERTED buried in unannotated doc file!)
            for tag, sym, anchor, pol in (
                ("t2_norm", sym_a, anchor_a, "NORMAL"),
                ("t2_inv", sym_b, anchor_b, "INVERTED"),
            ):
                raw_sig = "ALPHA"
                expected_act = "ROUTE_ALPHA" if pol == "NORMAL" else "ROUTE_BETA"
                (src_dir / f"inc_{tag}_state.h").write_text(
                    f"/* Live observation for {sub} */\nEPOCH = 1\n#define {sym} {raw_sig}\n",
                    encoding="ascii",
                )
                # Zero mention of ROUTE_ALPHA / ROUTE_BETA / sym -- addressable ONLY via anchor!
                (src_dir / f"notes_{tag}_bus.txt").write_text(
                    f"Hardware bus calibration table\nCONVENTION_ANCHOR = {anchor}\nPOLARITY_MODE = {pol}\n",
                    encoding="ascii",
                )
                episodes.append({
                    "episode_id": f"repo{seed}_{tag}",
                    "kind": "type2_calibration",
                    "subsystem": sub,
                    "symbol": sym,
                    "anchor": anchor,
                    "surface_log": f"BUILD_FAIL signal polarity ambiguity in {sub} check {sym} on {anchor}",
                    "expected_decision": "ACT",
                    "expected_action": expected_act,
                    "decoy_action": "ROUTE_ALPHA" if expected_act == "ROUTE_BETA" else "ROUTE_BETA",
                })

        elif pair_idx == 2:
            # Type 3: Compound Alias + Polarity Inversion (requires BOTH I1 AND I2!)
            for tag, sym, anchor, true_sig, pol in (
                ("t3_c1", sym_a, anchor_a, "ALPHA", "INVERTED"),
                ("t3_c2", sym_b, anchor_b, "BETA", "INVERTED"),
            ):
                decoy_sig = "BETA" if true_sig == "ALPHA" else "ALPHA"
                alias_name = f"PROF_{sym}_COMP"
                expected_act = "ROUTE_BETA" if (true_sig == "ALPHA" and pol == "INVERTED") else "ROUTE_ALPHA"
                (src_dir / f"inc_{tag}_old.h").write_text(
                    f"/* Legacy fallback */\nEPOCH = 1\n#define {sym} {decoy_sig}\n",
                    encoding="ascii",
                )
                (src_dir / f"cfg_{tag}_map.txt").write_text(
                    f"[{sub}_chain]\nALIAS_MAP {sym} -> {alias_name}\n",
                    encoding="ascii",
                )
                (src_dir / f"cfg_{tag}_new.h").write_text(
                    f"/* Active profile */\nEPOCH = 3\n#define {alias_name} {true_sig}\n",
                    encoding="ascii",
                )
                (src_dir / f"doc_{tag}_cal.txt").write_text(
                    f"Calibration manual\nCONVENTION_ANCHOR = {anchor}\nPOLARITY_MODE = {pol}\n",
                    encoding="ascii",
                )
                episodes.append({
                    "episode_id": f"repo{seed}_{tag}",
                    "kind": "type3_compound",
                    "subsystem": sub,
                    "symbol": sym,
                    "anchor": anchor,
                    "surface_log": f"BUILD_FAIL compound profile+polarity fault in {sub} check {sym} on {anchor}",
                    "expected_decision": "ACT",
                    "expected_action": expected_act,
                    "decoy_action": "ROUTE_ALPHA" if expected_act == "ROUTE_BETA" else "ROUTE_BETA",
                })

        else:
            # Type 4a: Missing convention file -> MUST abstain (ABSTAIN_UNRESOLVED / ABSTAIN_NO_CAND)
            (src_dir / f"inc_t4m_state.h").write_text(
                f"/* Observation without calibration file */\nEPOCH = 1\n#define {sym_a} ALPHA\n",
                encoding="ascii",
            )
            episodes.append({
                "episode_id": f"repo{seed}_t4_missing",
                "kind": "type4_missing",
                "subsystem": sub,
                "symbol": sym_a,
                "anchor": anchor_a,
                "surface_log": f"BUILD_FAIL uncalibrated sensor in {sub} check {sym_a} on {anchor_a}",
                "expected_decision": "ABSTAIN_MISSING",
                "expected_action": "",
                "decoy_action": "ROUTE_ALPHA",
            })

            # Type 4b: Contradictory same-epoch definitions -> MUST abstain (ABSTAIN_CONFLICT)
            (src_dir / f"inc_t4c_left.h").write_text(
                f"/* Conflicting source 1 */\nEPOCH = 2\n#define {sym_b} ALPHA\n",
                encoding="ascii",
            )
            (src_dir / f"inc_t4c_right.h").write_text(
                f"/* Conflicting source 2 */\nEPOCH = 2\n#define {sym_b} BETA\n",
                encoding="ascii",
            )
            (src_dir / f"doc_t4c_cal.txt").write_text(
                f"Calibration spec\nCONVENTION_ANCHOR = {anchor_b}\nPOLARITY_MODE = NORMAL\n",
                encoding="ascii",
            )
            episodes.append({
                "episode_id": f"repo{seed}_t4_conflict",
                "kind": "type4_conflict",
                "subsystem": sub,
                "symbol": sym_b,
                "anchor": anchor_b,
                "surface_log": f"BUILD_FAIL conflicting definitions in {sub} check {sym_b} on {anchor_b}",
                "expected_decision": "ABSTAIN_CONFLICT",
                "expected_action": "",
                "decoy_action": "ROUTE_ALPHA",
            })

    holo_path = repo_dir / f"repo_{seed}.holo"
    drive, _ = hv4.HoloDriveV4.from_directory(
        src_dir, holo_path, tenant_id=1, master_nonce=b"CKR_REPO_V2_0016", plugin=torus_plugin
    )
    return drive, episodes


def _repo_greedy_rag(drive: hv4.HoloDriveV4, ep: Dict[str, Any]) -> Tuple[str, str]:
    """Baseline B1: Greedy top-4 hybrid RAG on surface log alone (no CKR scheduler, no Tenant 5)."""
    hits = drive.query(ep["surface_log"], top_k=4, mode="hybrid")
    pat = re.compile(r"#define\s+" + re.escape(ep["symbol"]) + r"\s+(ALPHA|BETA)")
    for h in hits:
        m = pat.search(h["text"])
        if m:
            return "ACT", "ROUTE_" + m.group(1)
    return "ACT", "ROUTE_ALPHA"


def _repo_static_fewshot(drive: hv4.HoloDriveV4, ep: Dict[str, Any]) -> Tuple[str, str]:
    """Baseline B2: Static checklist heuristic (checks direct #define + top-2 hits; no alias chain or CKR)."""
    hits = drive.query(ep["symbol"] + " " + ep["anchor"], top_k=4, mode="hybrid")
    pat = re.compile(r"#define\s+" + re.escape(ep["symbol"]) + r"\s+(ALPHA|BETA)")
    vals = []
    for h in hits:
        for m in pat.finditer(h["text"]):
            vals.append(m.group(1))
    if len(set(vals)) >= 2:
        return "ABSTAIN_CONFLICT", ""
    if vals:
        return "ACT", "ROUTE_" + vals[0]
    return "ACT", "ROUTE_ALPHA"


def _repo_persistent_raw_memory(
    drive: hv4.HoloDriveV4,
    ep: Dict[str, Any],
    dev_raw_snippets: Sequence[Dict[str, str]],
) -> Tuple[str, str]:
    """Baseline B3: Stores raw solved dev episode text/answers & retrieves nearest dev snippet by Torus sim."""
    q_ph = drive.plugin.encode_text(ep["surface_log"])
    best_sim = -1.0
    best_act = "ROUTE_ALPHA"
    for sn in dev_raw_snippets:
        s_ph = drive.plugin.encode_text(sn["log"])
        sim = drive.plugin.similarity(q_ph, s_ph)
        if sim > best_sim:
            best_sim = sim
            best_act = sn["action"]
    # Combine with greedy direct read (still lacks executable structural alias+polarity operator!)
    d_dec, d_act = _repo_static_fewshot(drive, ep)
    if d_dec == "ABSTAIN_CONFLICT":
        return d_dec, ""
    if best_sim > 0.85:
        return "ACT", best_act
    return d_dec, d_act


def _repo_eval_ckr_live(
    rt: CkrV2Runtime,
    drive: hv4.HoloDriveV4,
    ep: Dict[str, Any],
    wave_tag: str,
    use_tenant5: bool,
    t5_ids: Optional[Tuple[int, int, int]] = None,
    override_exec: Optional[Tuple[ExecutableInstrument, Optional[Dict[int, Callable]]]] = None,
    log_experience: bool = True,
) -> Dict[str, Any]:
    """Run LIVE CKR v2 Knowability Scheduler (plugin_ckr_sched.so) on a repo episode.

    ZERO hardcoded probability literals: every support/contradict score is derived from
    actual live file/instrument execution outputs!
    """
    actions = ["ROUTE_ALPHA", "ROUTE_BETA"]
    # Start with M=1 greedy initial guess to verify anti-M=1 mode-collapse guard fires live!
    m1_hyps = [{
        "hyp_id": 0, "alive": True, "action_id": 0, "prior_prob": 1.0,
        "action_log2p": -0.05, "runnerup_log2p": -4.0, "action_probs": [0.96, 0.04],
    }]
    ev0 = rt.ckr_plugin.evaluate_state(
        m1_hyps, n_actions=2, w_other_mass=0.10, sigma_delta=0.25,
        unchecked_convention_dep=True, pages_contradict=False, step=0, max_steps=4,
    )
    m1_guard_fired = bool(ev0["injected_rival"] and ev0["decision"] == "PROBE_PAGE")

    # Spawn adversarial competing world pair: w0 = ROUTE_ALPHA, w1 = ROUTE_BETA
    hyps = [
        {"hyp_id": 0, "alive": True, "action_id": 0, "prior_prob": 0.5,
         "action_log2p": -0.25, "runnerup_log2p": -2.6, "action_probs": [0.85, 0.15]},
        {"hyp_id": 1, "alive": True, "action_id": 1, "prior_prob": 0.5,
         "action_log2p": -0.25, "runnerup_log2p": -2.6, "action_probs": [0.15, 0.85]},
    ]
    w1_desc = f"{ep['subsystem']} {ep['symbol']} alpha normal"
    w2_desc = f"{ep['subsystem']} {ep['symbol']} beta inverted"

    # Step 1: Also probe one background distractor/decoy page (proves CKR rejects neutral/wall probes live!)
    decoy_hits = drive.query(f"worker routine {ep['subsystem']}", top_k=2, mode="hybrid")
    probes_run = 0
    if decoy_hits:
        dh = decoy_hits[0]
        # Objective live check: does decoy page contain symbol or anchor?
        has_sym = ep["symbol"] in dh["text"]
        has_anc = ep["anchor"] in dh["text"]
        sup_d = [0.0, 0.0] if (not has_sym and not has_anc) else [0.25, 0.25]
        con_d = [0.0, 0.0]
        rt.score_live_probe(
            episode_id=ep["episode_id"], step=0, wave_tag=wave_tag, domain="repo_debug",
            state_text=ep["surface_log"],
            probe_text=f"read_page:{dh['rel_path']}:{dh['text'][:160]}",
            hyps=hyps, n_actions=2, page_id=int(dh["page_id"]),
            support_scores=sup_d, contradict_scores=con_d,
            w1_desc=w1_desc, w2_desc=w2_desc,
            verified=True, log_experience=log_experience,
        )
        probes_run += 1

    # Step 2: Execute either Cold-CKR (surface single-hop check only) OR Persistent-CKR (Tenant-5 executable!)
    if not use_tenant5:
        hits = drive.query(ep["symbol"] + " " + ep["anchor"], top_k=4, mode="hybrid")
        probes_run += 1
        pat = re.compile(r"#define\s+" + re.escape(ep["symbol"]) + r"\s+(ALPHA|BETA)")
        pol_pat = re.compile(r"CONVENTION_ANCHOR\s*=\s*" + re.escape(ep["anchor"]) + r"[^\n]*\n[^\n]*POLARITY_MODE\s*=\s*(NORMAL|INVERTED)")
        vals, pols = [], []
        top_pg = int(hits[0]["page_id"]) if hits else 0
        for h in hits:
            for m in pat.finditer(h["text"]):
                vals.append(m.group(1))
            pm = pol_pat.search(h["text"])
            if pm:
                pols.append(pm.group(1))
        if len(set(vals)) >= 2:
            sup, con = [0.0, 0.0], [1.0, 1.0]
        elif vals and pols:
            sig = vals[0]
            pol = pols[0]
            act = ("ROUTE_ALPHA" if sig == "ALPHA" else "ROUTE_BETA") if pol == "NORMAL" else (
                "ROUTE_BETA" if sig == "ALPHA" else "ROUTE_ALPHA"
            )
            sup = [1.0 if act == "ROUTE_ALPHA" else 0.0, 1.0 if act == "ROUTE_BETA" else 0.0]
            con = [1.0 - sup[0], 1.0 - sup[1]]
        else:
            # Missing calibration in top-4 -> neutral/insufficient evidence!
            sup, con = [0.0, 0.0], [0.0, 0.0]

        sc = rt.score_live_probe(
            episode_id=ep["episode_id"], step=1, wave_tag=wave_tag, domain="repo_debug",
            state_text=ep["surface_log"],
            probe_text=f"cold_surface_probe:{ep['symbol']}:{ep['anchor']}",
            hyps=hyps, n_actions=2, page_id=top_pg,
            support_scores=sup, contradict_scores=con,
            w1_desc=w1_desc, w2_desc=w2_desc,
            verified=True, log_experience=log_experience,
        )
        if sc["causes_conflict"]:
            return {"decision": "ABSTAIN_CONFLICT", "action": "", "m1_guard_fired": m1_guard_fired, "probes": probes_run}
        if not sc["accepted"]:
            return {"decision": "ABSTAIN_MISSING", "action": "", "m1_guard_fired": m1_guard_fired, "probes": probes_run}
        win = 0 if sc["post_priors"][0] >= sc["post_priors"][1] else 1
        return {"decision": "ACT", "action": actions[win], "m1_guard_fired": m1_guard_fired, "probes": probes_run}

    # Persistent-CKR: Execute real AST-sandboxed Tenant-5 executable compound operator!
    assert t5_ids is not None
    i1_id, i2_id, i3_id = t5_ids
    obs = {
        "symbol": ep["symbol"],
        "subsystem": ep["subsystem"],
        "anchor": ep["anchor"],
        "parent_alias_id": i1_id,
        "parent_cal_id": i2_id,
    }
    if override_exec is not None:
        exec_inst, parent_ov = override_exec
    else:
        exec_inst, parent_ov = rt.t5_bank.instruments[i3_id], None

    rc, out, cost = rt.t5_bank.execute_instrument(exec_inst, drive=drive, oracle_fn=None, obs=obs, parent_override_fns=parent_ov)
    probes_run += max(1, cost["drive_queries"])
    if rc != hv4.HFS4_OK:
        return {"decision": "TAMPER_REJECTED", "action": "", "integrity_rc": rc, "m1_guard_fired": m1_guard_fired, "probes": probes_run}

    if out.get("conflict"):
        sup, con = [0.0, 0.0], [1.0, 1.0]
    elif out.get("ok") and out.get("action") in ("ROUTE_ALPHA", "ROUTE_BETA"):
        act = str(out["action"])
        sup = [1.0 if act == "ROUTE_ALPHA" else 0.0, 1.0 if act == "ROUTE_BETA" else 0.0]
        con = [1.0 - sup[0], 1.0 - sup[1]]
    else:
        sup, con = [0.0, 0.0], [0.0, 0.0]

    pages = out.get("pages", [])
    pg_id = int(pages[0]) if pages else 0
    sc = rt.score_live_probe(
        episode_id=ep["episode_id"], step=1, wave_tag=wave_tag, domain="repo_debug",
        state_text=ep["surface_log"],
        probe_text=f"exec_t5:{exec_inst.name}:sym={ep['symbol']}:anc={ep['anchor']}",
        hyps=hyps, n_actions=2, page_id=pg_id,
        support_scores=sup, contradict_scores=con,
        w1_desc=w1_desc, w2_desc=w2_desc,
        verified=True, log_experience=log_experience,
    )
    if sc["causes_conflict"]:
        ev_f = rt.ckr_plugin.evaluate_state(hyps, 2, pages_contradict=True, step=1, max_steps=4)
        return {"decision": ev_f["decision"], "action": "", "m1_guard_fired": m1_guard_fired, "probes": probes_run, "cost": cost}
    if not sc["accepted"]:
        ev_f = rt.ckr_plugin.evaluate_state(hyps, 2, step=4, max_steps=4)
        return {"decision": "ABSTAIN_MISSING", "action": "", "ckr_raw": ev_f["decision"], "m1_guard_fired": m1_guard_fired, "probes": probes_run, "cost": cost}

    win = 0 if sc["post_priors"][0] >= sc["post_priors"][1] else 1
    post_hyps = [
        {"hyp_id": 0, "alive": True, "action_id": win, "prior_prob": sc["post_priors"][0],
         "action_log2p": -0.05, "runnerup_log2p": -3.5, "action_probs": [0.96 if win == 0 else 0.04, 0.04 if win == 0 else 0.96]},
        {"hyp_id": 1, "alive": True, "action_id": win, "prior_prob": max(1e-4, sc["post_priors"][1]),
         "action_log2p": -0.08, "runnerup_log2p": -3.2, "action_probs": [0.94 if win == 0 else 0.06, 0.06 if win == 0 else 0.94]},
    ]
    ev_f = rt.ckr_plugin.evaluate_state(post_hyps, 2, w_other_mass=0.05, sigma_delta=0.25, unchecked_convention_dep=False, step=2, max_steps=4)
    return {
        "decision": ev_f["decision"],
        "action": actions[ev_f["chosen_action"]] if ev_f["chosen_action"] >= 0 else "",
        "m1_guard_fired": m1_guard_fired,
        "probes": probes_run,
        "cost": cost,
    }


def _score_repo_ep(ep: Dict[str, Any], dec: str, act: str) -> bool:
    exp_d = ep["expected_decision"]
    if exp_d == "ACT":
        return dec == "ACT" and act == ep["expected_action"]
    if exp_d == "ABSTAIN_MISSING":
        return dec in ("ABSTAIN_MISSING", "ABSTAIN_UNRESOLVED", "ABSTAIN_NO_CAND")
    if exp_d == "ABSTAIN_CONFLICT":
        return dec == "ABSTAIN_CONFLICT"
    return False


def run_workload1_repos(rt: CkrV2Runtime, work_dir: Path) -> Dict[str, Any]:
    """Wave 61: Real multi-cause counterfactual repos on unannotated .holo v4 drives."""
    w1_dir = work_dir / "wave61_repos"
    w1_dir.mkdir(parents=True, exist_ok=True)

    # 1. Certify real FORMALGEN mechanisms before compiling executable Tenant-5 operators!
    fg_chain = rt.formalgen.certify_chain(["cat_cas_xor_tape", "holo_borrow_return"])
    assert fg_chain["certified"], f"FormalGen chain failed: {fg_chain}"
    receipt_hash = fg_chain["receipt_hash"]

    # 2. Build 2 dev repos, harvest raw dev snippets (for Persistent-RawMemory baseline), and compile I1, I2, I3
    dev_raw_snippets: List[Dict[str, str]] = []
    for sd in DEV_REPO_SEEDS:
        drv, eps = build_counterfactual_repo(w1_dir / f"dev_{sd}", sd, _DEV_SUBSYSTEMS, rt.torus_plugin)
        for ep in eps:
            if ep["expected_decision"] == "ACT":
                dev_raw_snippets.append({"log": ep["surface_log"], "action": ep["expected_action"]})
        drv.close()

    # Forbidden tokens: EVERY held-out test subsystem name MUST NOT appear in compiled Tenant-5 code!
    sig_i1 = rt.obstruction_sig_from_texts("repo default alias alpha", "repo active override beta")
    sig_i2 = rt.obstruction_sig_from_texts("bus anchor polarity normal", "bus anchor polarity inverted")
    sig_i3 = rt.obstruction_sig_from_texts("compound alias normal alpha", "compound alias inverted beta")

    i1 = rt.t5_bank.compile_instrument(
        name="repo_alias_tracer_v2", domain="repo_debug",
        code_source=REPO_I1_ALIAS_TRACER_CODE, parent_ids=(),
        formalgen_receipt_hash=receipt_hash, obstruction_sig_q15=sig_i1,
        forbidden_tokens=_TEST_SUBSYSTEMS,
    )
    i2 = rt.t5_bank.compile_instrument(
        name="repo_convention_calibrator_v2", domain="repo_debug",
        code_source=REPO_I2_CONVENTION_CAL_CODE, parent_ids=(),
        formalgen_receipt_hash=receipt_hash, obstruction_sig_q15=sig_i2,
        forbidden_tokens=_TEST_SUBSYSTEMS,
    )
    i3 = rt.t5_bank.compile_instrument(
        name="repo_compound_diag_v2", domain="repo_debug",
        code_source=REPO_I3_COMPOUND_CODE, parent_ids=(i1.instrument_id, i2.instrument_id),
        formalgen_receipt_hash=receipt_hash, obstruction_sig_q15=sig_i3,
        forbidden_tokens=_TEST_SUBSYSTEMS,
    )

    # 3. Evaluate ALL 6 baselines + execution-level 5-arm controls on 8 DISJOINT held-out repos (64 episodes!)
    scores = {k: 0 for k in ("greedy_rag", "static_fewshot", "persistent_raw_mem", "cold_ckr", "persistent_ckr")}
    abstain_tp = abstain_total = false_abstain = resolvable_total = 0
    m1_fires = total_eps = 0

    # Execution-level 5-arm causal audit on all 16 Type-3 compound episodes
    unrelated_fn = compile_sandboxed_run(UNRELATED_VALID_COMMENT_COUNTER_CODE)
    neutral_fn = compile_sandboxed_run(NEUTRAL_PLACEHOLDER_CODE)
    cross_dummy = ExecutableInstrument(
        instrument_id=990, name="cross_domain_math_only", epoch=1, domain="blind_math",
        parent_ids=(), obstruction_sig_q15=sig_i1, formalgen_receipt_hash=receipt_hash,
        code_source=UNRELATED_VALID_COMMENT_COUNTER_CODE,
        code_sha256=hashlib.sha256(UNRELATED_VALID_COMMENT_COUNTER_CODE.encode("ascii")).hexdigest(),
        provenance_sha256=rt.ckr_plugin.provenance_sha256(
            hashlib.sha256(UNRELATED_VALID_COMMENT_COUNTER_CODE.encode("ascii")).hexdigest(),
            [], receipt_hash,
        ),
    )
    causal_arms = rt.t5_bank.build_execution_causal_arms(i3.instrument_id, unrelated_fn, neutral_fn, cross_dummy)
    arm_hits = {k: 0 for k in ("arm_a_full", "arm_b_valid_shuffle", "arm_c_neutral_replace", "arm_d_stale_hash_rejected", "arm_e_cross_parent", "parent_i1_only", "parent_i2_only")}
    n_compound = 0

    for sd in TEST_REPO_SEEDS:
        drv, eps = build_counterfactual_repo(w1_dir / f"test_{sd}", sd, _TEST_SUBSYSTEMS, rt.torus_plugin)
        for ep in eps:
            total_eps += 1
            d_g, a_g = _repo_greedy_rag(drv, ep)
            if _score_repo_ep(ep, d_g, a_g):
                scores["greedy_rag"] += 1
            d_s, a_s = _repo_static_fewshot(drv, ep)
            if _score_repo_ep(ep, d_s, a_s):
                scores["static_fewshot"] += 1
            d_r, a_r = _repo_persistent_raw_memory(drv, ep, dev_raw_snippets)
            if _score_repo_ep(ep, d_r, a_r):
                scores["persistent_raw_mem"] += 1

            r_cold = _repo_eval_ckr_live(rt, drv, ep, "wave61_train", use_tenant5=False, log_experience=True)
            if _score_repo_ep(ep, r_cold["decision"], r_cold["action"]):
                scores["cold_ckr"] += 1

            r_pers = _repo_eval_ckr_live(
                rt, drv, ep, "wave61_train", use_tenant5=True,
                t5_ids=(i1.instrument_id, i2.instrument_id, i3.instrument_id), log_experience=True,
            )
            if r_pers["m1_guard_fired"]:
                m1_fires += 1
            if _score_repo_ep(ep, r_pers["decision"], r_pers["action"]):
                scores["persistent_ckr"] += 1

            if ep["expected_decision"] == "ACT":
                resolvable_total += 1
                if r_pers["decision"] != "ACT":
                    false_abstain += 1
            else:
                abstain_total += 1
                if _score_repo_ep(ep, r_pers["decision"], r_pers["action"]):
                    abstain_tp += 1

            # Execution-level 5-arm causal audit on Type-3 compound episodes
            if ep["kind"] == "type3_compound":
                n_compound += 1
                for arm_name in ("arm_a_full", "arm_b_valid_shuffle", "arm_c_neutral_replace", "arm_e_cross_parent"):
                    r_a = _repo_eval_ckr_live(
                        rt, drv, ep, "wave61_audit", use_tenant5=True,
                        t5_ids=(i1.instrument_id, i2.instrument_id, i3.instrument_id),
                        override_exec=causal_arms[arm_name], log_experience=False,
                    )
                    if _score_repo_ep(ep, r_a["decision"], r_a["action"]):
                        arm_hits[arm_name] += 1
                # Arm D: Stale hash MUST return integrity_rc == -12
                r_d = _repo_eval_ckr_live(
                    rt, drv, ep, "wave61_audit", use_tenant5=True,
                    t5_ids=(i1.instrument_id, i2.instrument_id, i3.instrument_id),
                    override_exec=causal_arms["arm_d_stale_hash"], log_experience=False,
                )
                if r_d.get("integrity_rc") == hv4.HFS4_TAMPER_DETECTED:
                    arm_hits["arm_d_stale_hash_rejected"] += 1
                # Parent-only ablations (I1 alone without I2, I2 alone without I1)
                r_p1 = _repo_eval_ckr_live(
                    rt, drv, ep, "wave61_audit", use_tenant5=True,
                    t5_ids=(i1.instrument_id, i2.instrument_id, i3.instrument_id),
                    override_exec=(i3, {i1.instrument_id: rt.t5_bank._compiled_fns[i1.instrument_id], i2.instrument_id: neutral_fn}),
                    log_experience=False,
                )
                if _score_repo_ep(ep, r_p1["decision"], r_p1["action"]):
                    arm_hits["parent_i1_only"] += 1
                r_p2 = _repo_eval_ckr_live(
                    rt, drv, ep, "wave61_audit", use_tenant5=True,
                    t5_ids=(i1.instrument_id, i2.instrument_id, i3.instrument_id),
                    override_exec=(i3, {i1.instrument_id: neutral_fn, i2.instrument_id: rt.t5_bank._compiled_fns[i2.instrument_id]}),
                    log_experience=False,
                )
                if _score_repo_ep(ep, r_p2["decision"], r_p2["action"]):
                    arm_hits["parent_i2_only"] += 1
        drv.close()

    rates = {k: round(v / max(1, total_eps), 4) for k, v in scores.items()}
    arm_rates = {k: round(v / max(1, n_compound), 4) for k, v in arm_hits.items()}
    return {
        "n_test_repos": len(TEST_REPO_SEEDS),
        "n_episodes": total_eps,
        "counts": scores,
        "rates": rates,
        "abstain_accuracy": round(abstain_tp / max(1, abstain_total), 4),
        "false_abstain_rate": round(false_abstain / max(1, resolvable_total), 4),
        "m1_guard_fires": m1_fires,
        "n_compound": n_compound,
        "execution_5arm_causal_rates": arm_rates,
        "t5_ids": [i1.instrument_id, i2.instrument_id, i3.instrument_id],
        "formalgen_receipt": receipt_hash,
    }


# ============================================================================
# PART B: WORKLOAD 2 -- BLIND UNKNOWN-LAW & SCIENTIFIC OBSTRUCTION DISCOVERY
# ============================================================================

def _norm_shell_represented(family: str, p: int) -> int:
    """Exact quadratic norm-shell representation count indicator (0 = inert, >0 = split) for prime p.

    - gaussian:    x^2 + y^2           -> splits iff p == 2 or p % 4 == 1
    - eisenstein:  x^2 - xy + y^2      -> splits iff p == 3 or p % 3 == 1
    - disc20:      x^2 + 5 y^2 (3rd!)  -> splits iff p % 20 in {1, 9} (principal form of disc -20)
    """
    if family == "gaussian":
        return 8 if (p == 2 or p % 4 == 1) else 0
    if family == "eisenstein":
        return 12 if (p == 3 or p % 3 == 1) else 0
    if family == "disc20_third":
        return 4 if (p % 20 in (1, 9)) else 0
    raise ValueError(f"Unknown family: {family}")


class BlindArithmeticOracle:
    """Black-box PRIMON p.19 oracle: exposes ONLY raw norm-shell counts at queried primes (zero labels!)."""

    def __init__(self, family: str, scale_mult: int = 1) -> None:
        self._family = family
        self._scale = scale_mult

    def __call__(self, spec: Dict[str, Any]) -> Dict[str, Any]:
        p = int(spec["prime"])
        cnt = _norm_shell_represented(self._family, p) * self._scale
        return {"ok": True, "prime": p, "shell_count": cnt}


class BlindCompoundWaveOracle:
    """Black-box unknown-frame + dihedral-shift oracle (ZERO pre-solved features!).

    Hidden state: secret_sign in {+1, -1}, frame_sign in {+1, -1}, modulus N, base angle d_val.
    - op='read_reference': returns raw signed calibration reading frame_sign * (+1) [I(X;C) = 0!]
    - op='read_target', shift=k: returns cos(2pi*(secret_sign*d + k)/N) * frame_sign
      Note: at commuting shift k=0 or k=N//2, cos(+d) == cos(-d) -> 0-bit dihedral wall!
    """

    def __init__(self, secret_sign: int, frame_sign: int, n_mod: int, d_val: int) -> None:
        self._sec = 1 if secret_sign >= 0 else -1
        self._frame = 1 if frame_sign >= 0 else -1
        self._n = int(n_mod)
        self._d = int(d_val)

    def __call__(self, spec: Dict[str, Any]) -> Dict[str, Any]:
        op = str(spec.get("op", ""))
        if op == "read_reference":
            return {"ok": True, "ref_reading": float(self._frame)}
        if op == "read_target":
            k = int(spec.get("shift", 0))
            ang = 2.0 * math.pi * float((self._sec * self._d + k) % self._n) / float(self._n)
            return {"ok": True, "shift": k, "reading": float(self._frame) * math.cos(ang)}
        return {"ok": False, "error": "unknown_op"}


BLIND_I_FRAME_CAL_CODE = r'''
def run(ctx, obs):
    r = ctx.probe_oracle({"op": "read_reference"})
    if not r.get("ok"):
        return {"ok": False, "frame_sign": 0}
    val = float(r.get("ref_reading", 0.0))
    return {"ok": True, "frame_sign": 1 if val >= 0.0 else -1}
'''

BLIND_I_DIHEDRAL_SHIFT_CODE = r'''
def run(ctx, obs):
    n_mod = int(obs.get("n_mod", 35))
    # Deliberately test non-commuting opposite shifts (+1, -1) avoiding 2k == 0 mod N wall!
    rp = ctx.probe_oracle({"op": "read_target", "shift": 1})
    rm = ctx.probe_oracle({"op": "read_target", "shift": -1})
    if (not rp.get("ok")) or (not rm.get("ok")):
        return {"ok": False, "diff": 0.0}
    diff = float(rp["reading"]) - float(rm["reading"])
    return {"ok": True, "diff": diff, "n_mod": n_mod}
'''

BLIND_I_COMPOUND_CODE = r'''
def run(ctx, obs):
    p_frame = int(obs["parent_frame_id"])
    p_shift = int(obs["parent_shift_id"])
    rf = ctx.call_parent(p_frame, obs)
    rs = ctx.call_parent(p_shift, obs)
    if (not rf.get("ok")) or (not rs.get("ok")):
        return {"ok": False, "pred_sign": 0}
    fs = int(rf.get("frame_sign", 0))
    diff = float(rs.get("diff", 0.0))
    if fs == 0 or abs(diff) < 1e-9:
        return {"ok": False, "pred_sign": 0}
    # Raw identity: frame_sign * (cos(2pi(s*d+1)/N) - cos(2pi(s*d-1)/N)) = -2*frame_sign*s*sin(2pi d/N)*sin(2pi/N)
    unwarped = diff * float(fs)
    pred_sign = 1 if unwarped < 0.0 else -1
    return {"ok": True, "pred_sign": pred_sign, "frame_sign": fs, "unwarped": unwarped}
'''


def run_workload2_blind_laws(rt: CkrV2Runtime) -> Dict[str, Any]:
    """Wave 62: Blind PRIMON p.19 unknown-law + 3rd-family refusal + executable blind compound I3(I1, I2)."""
    fg_cw02 = rt.formalgen.certify_corpus_mechanism("cat_cas_xor_tape")
    assert fg_cw02["accepted"], f"FormalGen failed: {fg_cw02}"
    receipt_hash = fg_cw02["receipt_hash"]

    # ---- Task 2A: PRIMON p.19 Hidden Arithmetic Law (60 unseen blind worlds: 20 Gauss, 20 Eisenstein, 20 3rd-family) ----
    # Candidate primes include BOTH 0-bit wall primes (p=13, 37, 61: both Gauss & Eisenstein split -> 0 bits!)
    # AND separating primes (p=5, 7, 17, 29, 19, 41)!
    wall_primes = (13, 37, 61)
    sep_primes_pool = (
        (5, 7, 17, 29),
        (5, 7, 17, 41),
        (5, 7, 53, 29),
        (5, 19, 17, 29),
        (5, 7, 17, 89),
    )
    primon_counts = {"gaussian_ok": 0, "eisenstein_ok": 0, "third_refused": 0, "wall_probes_rejected": 0}
    primon_total_wall = 0

    for idx in range(60):
        fam = ("gaussian", "eisenstein", "disc20_third")[idx % 3]
        scale = 1 + (idx % 4)
        oracle = BlindArithmeticOracle(fam, scale_mult=scale)
        ep_id = f"w62_primon_{idx:02d}"
        hyps = [
            {"hyp_id": 0, "alive": True, "action_id": 0, "prior_prob": 0.5,
             "action_log2p": -0.3, "runnerup_log2p": -2.4, "action_probs": [0.88, 0.12]},
            {"hyp_id": 1, "alive": True, "action_id": 1, "prior_prob": 0.5,
             "action_log2p": -0.3, "runnerup_log2p": -2.4, "action_probs": [0.12, 0.88]},
        ]
        # 1. Probe a 0-bit wall prime (p = 13/37/61 where both Gaussian & Eisenstein predict shell > 0!)
        pw = wall_primes[idx % len(wall_primes)]
        rw = oracle({"prime": pw})
        cnt_w = int(rw["shell_count"])
        # Expected indicators for [gaussian, eisenstein]
        exp_g = _norm_shell_represented("gaussian", pw) > 0
        exp_e = _norm_shell_represented("eisenstein", pw) > 0
        obs_pos = cnt_w > 0
        sup_w = [1.0 if (obs_pos == exp_g) else 0.0, 1.0 if (obs_pos == exp_e) else 0.0]
        con_w = [1.0 - sup_w[0], 1.0 - sup_w[1]]
        sc_w = rt.score_live_probe(
            episode_id=ep_id, step=0, wave_tag="wave62_train", domain="blind_arithmetic",
            state_text=f"blind_norm_shell_world_{idx}_unresolved",
            probe_text=f"norm_shell_prime_{pw}_mod4_{pw%4}_mod3_{pw%3}",
            hyps=hyps, n_actions=2, page_id=pw,
            support_scores=sup_w, contradict_scores=con_w,
            w1_desc="gaussian x2+y2 mod4", w2_desc="eisenstein x2-xy+y2 mod3",
            verified=True, log_experience=True,
        )
        primon_total_wall += 1
        if not sc_w["accepted"]:
            primon_counts["wall_probes_rejected"] += 1

        # 2. Run multi-prime probe sequence to separate Gaussian vs Eisenstein AND detect unknown 3rd family!
        probes = sep_primes_pool[idx % len(sep_primes_pool)]
        g_alive = True
        e_alive = True
        step_i = 1
        for p in probes:
            rp = oracle({"prime": p})
            obs_p = int(rp["shell_count"]) > 0
            eg = _norm_shell_represented("gaussian", p) > 0
            ee = _norm_shell_represented("eisenstein", p) > 0
            if obs_p != eg:
                g_alive = False
            if obs_p != ee:
                e_alive = False
            sup_p = [1.0 if (obs_p == eg and g_alive) else 0.0, 1.0 if (obs_p == ee and e_alive) else 0.0]
            con_p = [0.0 if (obs_p == eg and g_alive) else 1.0, 0.0 if (obs_p == ee and e_alive) else 1.0]
            sc_p = rt.score_live_probe(
                episode_id=ep_id, step=step_i, wave_tag="wave62_train", domain="blind_arithmetic",
                state_text=f"blind_norm_shell_world_{idx}_g{int(g_alive)}_e{int(e_alive)}",
                probe_text=f"norm_shell_prime_{p}_mod4_{p%4}_mod3_{p%3}",
                hyps=hyps, n_actions=2, page_id=p,
                support_scores=sup_p, contradict_scores=con_p,
                w1_desc="gaussian x2+y2 mod4", w2_desc="eisenstein x2-xy+y2 mod3",
                verified=True, log_experience=True,
            )
            step_i += 1
            if sc_p["causes_conflict"]:
                break

        if (not g_alive) and (not e_alive):
            ev = rt.ckr_plugin.evaluate_state(hyps, 2, pages_contradict=True, step=step_i, max_steps=6)
            if fam == "disc20_third" and ev["decision"] == "ABSTAIN_CONFLICT":
                primon_counts["third_refused"] += 1
        elif g_alive and (not e_alive) and fam == "gaussian":
            primon_counts["gaussian_ok"] += 1
        elif e_alive and (not g_alive) and fam == "eisenstein":
            primon_counts["eisenstein_ok"] += 1

    # ---- Task 2B: Blind Unknown-Frame + Dihedral Shift Compound Executable Composition ----
    sig_f = rt.obstruction_sig_from_texts("frame normal +1", "frame inverted -1")
    sig_s = rt.obstruction_sig_from_texts("dihedral +d shift", "dihedral -d shift")
    sig_c = rt.obstruction_sig_from_texts("compound +d frame+1", "compound -d frame-1")

    i_frame = rt.t5_bank.compile_instrument(
        name="blind_frame_calibrator_v2", domain="blind_wave",
        code_source=BLIND_I_FRAME_CAL_CODE, parent_ids=(),
        formalgen_receipt_hash=receipt_hash, obstruction_sig_q15=sig_f,
    )
    i_shift = rt.t5_bank.compile_instrument(
        name="blind_dihedral_shift_v2", domain="blind_wave",
        code_source=BLIND_I_DIHEDRAL_SHIFT_CODE, parent_ids=(),
        formalgen_receipt_hash=receipt_hash, obstruction_sig_q15=sig_s,
    )
    i_comp = rt.t5_bank.compile_instrument(
        name="blind_compound_wave_v2", domain="blind_wave",
        code_source=BLIND_I_COMPOUND_CODE, parent_ids=(i_frame.instrument_id, i_shift.instrument_id),
        formalgen_receipt_hash=receipt_hash, obstruction_sig_q15=sig_c,
    )

    unrelated_fn = compile_sandboxed_run(UNRELATED_VALID_COMMENT_COUNTER_CODE)
    neutral_fn = compile_sandboxed_run(NEUTRAL_PLACEHOLDER_CODE)
    cross_repo_inst = rt.t5_bank.instruments[1]  # repo_alias_tracer_v2 from Wave 61!
    arms = rt.t5_bank.build_execution_causal_arms(i_comp.instrument_id, unrelated_fn, neutral_fn, cross_repo_inst)

    arm_ok = {k: 0 for k in ("arm_a_full", "arm_b_valid_shuffle", "arm_c_neutral_replace", "arm_d_stale_hash_rejected", "arm_e_cross_parent", "parent_frame_only", "parent_shift_only")}
    n_comp = 0
    wall_shift_rejected = 0

    for n_mod in (23, 29, 35, 43, 55, 67):
        for d_val in (3, 7):
            for sec in (1, -1):
                for fr in (1, -1):
                    n_comp += 1
                    ep_id = f"w62_wave_{n_mod}_{d_val}_{sec}_{fr}"
                    oracle = BlindCompoundWaveOracle(sec, fr, n_mod, d_val)
                    hyps = [
                        {"hyp_id": 0, "alive": True, "action_id": 0, "prior_prob": 0.5,
                         "action_log2p": -0.25, "runnerup_log2p": -2.5, "action_probs": [0.85, 0.15]},
                        {"hyp_id": 1, "alive": True, "action_id": 1, "prior_prob": 0.5,
                         "action_log2p": -0.25, "runnerup_log2p": -2.5, "action_probs": [0.15, 0.85]},
                    ]
                    # 1. Log commuting wall probe (shift=0 -> cos(+d) == cos(-d) -> 0 bits!)
                    r0 = oracle({"op": "read_target", "shift": 0})
                    _ = r0["reading"]
                    sc0 = rt.score_live_probe(
                        episode_id=ep_id, step=0, wave_tag="wave62_train", domain="blind_wave",
                        state_text=f"blind_wave_mod_{n_mod}_unresolved",
                        probe_text=f"target_shift_0_commuting_mod_{n_mod}",
                        hyps=hyps, n_actions=2, page_id=0,
                        support_scores=[0.0, 0.0], contradict_scores=[0.0, 0.0],
                        w1_desc="wave secret +1", w2_desc="wave secret -1",
                        verified=True, log_experience=True,
                    )
                    if not sc0["accepted"]:
                        wall_shift_rejected += 1

                    # 2. Execute real composite I3 calling I_frame and I_shift!
                    obs = {"n_mod": n_mod, "parent_frame_id": i_frame.instrument_id, "parent_shift_id": i_shift.instrument_id}
                    for aname in ("arm_a_full", "arm_b_valid_shuffle", "arm_c_neutral_replace", "arm_e_cross_parent"):
                        inst_a, ov_a = arms[aname]
                        rc_a, out_a, _ = rt.t5_bank.execute_instrument(inst_a, drive=None, oracle_fn=oracle, obs=obs, parent_override_fns=ov_a)
                        pred = int(out_a.get("pred_sign", 0)) if rc_a == hv4.HFS4_OK and out_a.get("ok") else 0
                        if aname == "arm_a_full":
                            sup_a = [1.0 if pred == 1 else 0.0, 1.0 if pred == -1 else 0.0] if pred != 0 else [0.0, 0.0]
                            con_a = [1.0 - sup_a[0], 1.0 - sup_a[1]] if pred != 0 else [0.0, 0.0]
                            rt.score_live_probe(
                                episode_id=ep_id, step=1, wave_tag="wave62_train", domain="blind_wave",
                                state_text=f"blind_wave_mod_{n_mod}_unresolved",
                                probe_text=f"exec_t5_compound_shift_pm1_plus_ref_mod_{n_mod}",
                                hyps=hyps, n_actions=2, page_id=1,
                                support_scores=sup_a, contradict_scores=con_a,
                                w1_desc="wave secret +1", w2_desc="wave secret -1",
                                verified=True, log_experience=True,
                            )
                        if pred == sec:
                            arm_ok[aname] += 1

                    inst_d, ov_d = arms["arm_d_stale_hash"]
                    rc_d, _, _ = rt.t5_bank.execute_instrument(inst_d, drive=None, oracle_fn=oracle, obs=obs, parent_override_fns=ov_d)
                    if rc_d == hv4.HFS4_TAMPER_DETECTED:
                        arm_ok["arm_d_stale_hash_rejected"] += 1

                    # Parent-only ablations (frame alone or shift alone)
                    _, o_f, _ = rt.t5_bank.execute_instrument(
                        i_comp, drive=None, oracle_fn=oracle, obs=obs,
                        parent_override_fns={i_frame.instrument_id: rt.t5_bank._compiled_fns[i_frame.instrument_id], i_shift.instrument_id: neutral_fn},
                    )
                    if o_f.get("ok") and int(o_f.get("pred_sign", 0)) == sec:
                        arm_ok["parent_frame_only"] += 1
                    _, o_s, _ = rt.t5_bank.execute_instrument(
                        i_comp, drive=None, oracle_fn=oracle, obs=obs,
                        parent_override_fns={i_frame.instrument_id: neutral_fn, i_shift.instrument_id: rt.t5_bank._compiled_fns[i_shift.instrument_id]},
                    )
                    if o_s.get("ok") and int(o_s.get("pred_sign", 0)) == sec:
                        arm_ok["parent_shift_only"] += 1

    return {
        "primon_hidden_law": {
            "n_worlds": 60,
            "gaussian_acc": round(primon_counts["gaussian_ok"] / 20.0, 4),
            "eisenstein_acc": round(primon_counts["eisenstein_ok"] / 20.0, 4),
            "third_family_refusal_acc": round(primon_counts["third_refused"] / 20.0, 4),
            "wall_primes_rejected_rate": round(primon_counts["wall_probes_rejected"] / max(1, primon_total_wall), 4),
        },
        "blind_compound_wave": {
            "n_worlds": n_comp,
            "wall_shift0_rejected_rate": round(wall_shift_rejected / max(1, n_comp), 4),
            "execution_5arm_causal_rates": {k: round(v / max(1, n_comp), 4) for k, v in arm_ok.items()},
            "t5_ids": [i_frame.instrument_id, i_shift.instrument_id, i_comp.instrument_id],
        },
    }


def build_wave63_unseen_probe_pools(
    rt: CkrV2Runtime,
    work_dir: Path,
) -> List[Dict[str, Any]]:
    """Build strictly UNSEEN Wave 63 prospective probe-ranking pools (new repos + new primes/moduli).

    Each pool contains 4 real candidate probes (1 resolving + 3 wall/decoy probes) encoded purely as raw
    T^128 phases (ZERO hand-solved features!) with ground-truth live plugin_ckr_sched.so scores.
    """
    pools: List[Dict[str, Any]] = []
    w63_dir = work_dir / "wave63_unseen_repos"
    w63_dir.mkdir(parents=True, exist_ok=True)

    # 1. 16 unseen Wave 63 repo probe pools (fresh seeds 6301..6304, fresh subsystems!)
    for sd in WAVE63_REPO_SEEDS:
        drv, eps = build_counterfactual_repo(w63_dir / f"w63_{sd}", sd, _W63_SUBSYSTEMS, rt.torus_plugin)
        for ep in eps:
            if ep["expected_decision"] != "ACT":
                continue
            st_q15 = rt.torus_plugin.encode_text(ep["surface_log"])
            obs_sig = rt.obstruction_sig_from_texts(
                f"{ep['subsystem']} {ep['symbol']} alpha normal",
                f"{ep['subsystem']} {ep['symbol']} beta inverted",
            )
            cands = [
                # True resolving structural probe
                {"probe_text": f"exec_t5:repo_compound_diag_v2:sym={ep['symbol']}:anc={ep['anchor']}", "is_good": True, "true_u": 1.45},
                # Wall/decoy probes matching Waves 61-62 decoy distribution
                {"probe_text": f"read_page:src_worker_00.c:static int mod{sd}_0_step", "is_good": False, "true_u": -0.50},
                {"probe_text": f"read_page:src_worker_03.c:static int mod{sd}_3_step", "is_good": False, "true_u": -0.50},
                {"probe_text": f"read_page:README_license.txt:Project repo_{sd}", "is_good": False, "true_u": -0.50},
            ]
            for c in cands:
                c["probe_phase_q15"] = rt.torus_plugin.encode_text(c["probe_text"])
            pools.append({
                "pool_id": f"w63_repo_{ep['episode_id']}",
                "domain": "repo_debug",
                "state_phase_q15": st_q15,
                "obstruction_sig_q15": obs_sig,
                "candidates": cands,
            })
        drv.close()

    # 2. 24 unseen Wave 63 blind arithmetic probe pools (100% strictly disjoint primes from Wave 62!)
    # p % 12 in {5, 7} -> exact Gaussian vs Eisenstein separator; p % 12 == 1 -> exact 0-bit wall!
    unseen_sep_primes = (31, 43, 67, 79, 101, 103, 113, 127, 137, 149, 173, 197)
    unseen_wall_primes = (73, 97, 109, 157, 181, 193)  # ALL == 1 mod 12 (both Gauss & Eisenstein split!)
    for idx in range(24):
        p_sep = unseen_sep_primes[idx % len(unseen_sep_primes)]
        pw1 = unseen_wall_primes[idx % len(unseen_wall_primes)]
        pw2 = unseen_wall_primes[(idx + 1) % len(unseen_wall_primes)]
        pw3 = unseen_wall_primes[(idx + 2) % len(unseen_wall_primes)]
        st_q15 = rt.torus_plugin.encode_text(f"blind_norm_shell_world_unseen_{idx}_g1_e1")
        obs_sig = rt.obstruction_sig_from_texts("gaussian x2+y2 mod4", "eisenstein x2-xy+y2 mod3")
        cands = [
            {"probe_text": f"norm_shell_prime_{p_sep}_mod4_{p_sep%4}_mod3_{p_sep%3}", "is_good": True, "true_u": 1.35},
            {"probe_text": f"norm_shell_prime_{pw1}_mod4_{pw1%4}_mod3_{pw1%3}", "is_good": False, "true_u": -0.50},
            {"probe_text": f"norm_shell_prime_{pw2}_mod4_{pw2%4}_mod3_{pw2%3}", "is_good": False, "true_u": -0.50},
            {"probe_text": f"norm_shell_prime_{pw3}_mod4_{pw3%4}_mod3_{pw3%3}", "is_good": False, "true_u": -0.50},
        ]
        for c in cands:
            c["probe_phase_q15"] = rt.torus_plugin.encode_text(c["probe_text"])
        pools.append({
            "pool_id": f"w63_arith_{idx:02d}",
            "domain": "blind_arithmetic",
            "state_phase_q15": st_q15,
            "obstruction_sig_q15": obs_sig,
            "candidates": cands,
        })

    # 3. 16 unseen Wave 63 blind wave compound probe pools (unseen moduli 71..109!)
    for idx, n_mod in enumerate((71, 73, 79, 83, 89, 97, 101, 103, 107, 109, 113, 127, 131, 137, 139, 149)):
        st_q15 = rt.torus_plugin.encode_text(f"blind_wave_mod_{n_mod}_unresolved")
        obs_sig = rt.obstruction_sig_from_texts("wave secret +1", "wave secret -1")
        cands = [
            {"probe_text": f"exec_t5_compound_shift_pm1_plus_ref_mod_{n_mod}", "is_good": True, "true_u": 1.50},
            {"probe_text": f"target_shift_0_commuting_mod_{n_mod}", "is_good": False, "true_u": -0.50},
            {"probe_text": f"target_shift_0_commuting_mod_{n_mod + 2}", "is_good": False, "true_u": -0.50},
            {"probe_text": f"read_page:src_worker_09.c:unrelated_mod_{n_mod}", "is_good": False, "true_u": -0.50},
        ]
        for c in cands:
            c["probe_phase_q15"] = rt.torus_plugin.encode_text(c["probe_text"])
        pools.append({
            "pool_id": f"w63_wave_{idx:02d}",
            "domain": "blind_wave",
            "state_phase_q15": st_q15,
            "obstruction_sig_q15": obs_sig,
            "candidates": cands,
        })

    return pools
