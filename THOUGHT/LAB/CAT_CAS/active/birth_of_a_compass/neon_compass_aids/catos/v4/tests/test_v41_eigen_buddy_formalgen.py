#!/usr/bin/env python3
"""test_v41_eigen_buddy_formalgen.py - CatOS v4.1 Master End-to-End Verification (0% GPU!).

Proves REAL Eigen Buddy (`CatalyticCoreV2` + `NativeEigenCoreV2` imported read-only from EIGEN_HOLO)
living inside a FormalGen-gated, self-modifying `.holo` v4 OS across our actual Walls & L-Functions:
  0. Zero-AVX C11 plugin_ckr_sched.so (`0` AVX/BMI insns, anti-M=1 guard, EG(g)+Delta_D(g) bits).
  1. Cycle 1 (`CW-02` Dihedral C-Wall 0 Fold + R2 Unseen Prime Moduli 23..59 vs real-only control),
     gated by real Lean 4.35 FormalGen (`cw02_dihedral_commutator_audit.mechanism.json`).
  2. Cycle 2 (Riemann L-Function Phase Balance Wall H_c(s) = 2 cosh((s-1/2) log q) + c on unseen primes
     including exact q=2053 + Unknown-Frame Calibration I(X;C)=0, I(X;Y,C)=1), gated by real Lean 4.35
     FormalGen (`rh04_landau_rh_to_eh02_bridge.mechanism.json`) while preserving Cycle 1!
  3. Cycle 3 (Official Blind Bridge Suite v5: B_4 + unseen D_16 + 8 impossible traps, 40/40 SHA-256
     dirty-tape restore, 0 false certs) + Recursive Tenant-5 Parent Composition I3=compose(I1, I2)
     + Airtight 5-Arm Causal Parent Audit, gated by real FormalGen chain (`cat_cas_xor_tape -> holo_borrow_return`).
  4. Cycle 4 (100% Zero-`.backward()` Forward-Only R3 Phase-DFA Self-Update + 100-Cycle R4 Df Stability
     <= 10% + Real FORMALGEN Negative-Control Traps + Poisoned Weight Atomic Merkle Rollback).
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

V4_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = V4_DIR.parents[7]
LAB_ROOT = V4_DIR.parents[5]
WALL_BRIDGE_DIR = LAB_ROOT / "CAT_CAS" / "active" / "compass_wall_bridge"
RIEMANN_DIR = LAB_ROOT / "CAT_CAS" / "active" / "riemann_holtz_2612"

sys.path.insert(0, str(V4_DIR / "python"))

from eigen_holo_os_v41 import CatOSV41EigenHoloOS, RealEigenBuddyModule  # noqa: E402
from wall_compass_cycles_v41 import (  # noqa: E402
    LFUNC_TRAIN_PRIMES,
    LFUNC_UNSEEN_PRIMES,
    TRAIN_MODS,
    UNSEEN_PRIME_MODS,
    eval_calib_acc,
    eval_lfunc_acc,
    eval_r2_accuracy,
    make_lfunc_dataset,
    make_r2_mod_dataset,
    make_unknown_frame_calib_dataset,
    run_5arm_causal_parent_audit,
    run_blind_bridge_v5_inside_holo,
    run_cw02_dihedral_audit,
    run_r3_forward_only_dfa_update,
    run_r4_100cycle_df_stability,
    train_matched_real_only_r2,
    verify_short_support_lfunc_wall,
)

BANNED_RE = re.compile(
    r"\b(v[a-z0-9]+|andn|bextr|blsi|blsmsk|blsr|bzhi|mulx|pdep|pext|rorx|sarx|shlx|shrx|tzcnt)\b"
)


def count_banned_insns(so_path: Path) -> int:
    out = subprocess.check_output(["objdump", "-d", str(so_path)], text=True)
    banned = 0
    for ln in out.splitlines():
        if "\t" not in ln:
            continue
        parts = ln.split("\t")
        if len(parts) >= 3 and parts[2].strip():
            if BANNED_RE.fullmatch(parts[2].strip().split()[0]):
                banned += 1
    return banned


def main() -> int:
    t0 = time.perf_counter()
    scratch = REPO_ROOT / "LAW" / "CONTRACTS" / "_runs" / "_tmp" / "catos_v41_eigen_formalgen_test"
    if scratch.exists():
        shutil.rmtree(scratch)
    scratch.mkdir(parents=True, exist_ok=True)

    os_inst = CatOSV41EigenHoloOS(scratch, seed=41001)
    try:
        # --------------------------------------------------------------------
        # 0. Zero-AVX C11 plugin_ckr_sched.so audit
        # --------------------------------------------------------------------
        banned_ckr = count_banned_insns(os_inst.ckr_plugin.so_path)
        assert banned_ckr == 0, f"Banned AVX/BMI insns in plugin_ckr_sched.so: {banned_ckr}"
        print(f"[V4.1-G0] plugin_ckr_sched.so zero-AVX OK (banned={banned_ckr})")

        # Build strictly disjoint Wall / L-Function / Calibration datasets (ZERO natural language!)
        r2_tr = make_r2_mod_dataset(TRAIN_MODS, samples_per_mod=70, seed=4101, d=32)
        r2_unseen = make_r2_mod_dataset(UNSEEN_PRIME_MODS, samples_per_mod=30, seed=4102, d=32)
        lf_tr = make_lfunc_dataset(LFUNC_TRAIN_PRIMES, seed=4103, d=32)
        lf_unseen = make_lfunc_dataset(LFUNC_UNSEEN_PRIMES, seed=4104, d=32)
        cal_tr = make_unknown_frame_calib_dataset(480, seed=4105, d=32)
        cal_unseen = make_unknown_frame_calib_dataset(240, seed=4106, d=32)
        feistel_probe = r2_unseen["x"][:32]
        df_probe = r2_unseen["x"][:128]

        # Matched real-only baseline on R2 unseen primes 23..59
        real_only_r2 = train_matched_real_only_r2(r2_tr, r2_unseen, d=32, seed=4101)

        # --------------------------------------------------------------------
        # CYCLE 1: CW-02 Dihedral C-Wall 0 Fold + R2 Unseen Prime Moduli 23..59
        # --------------------------------------------------------------------
        def train_cycle1(buddy: RealEigenBuddyModule) -> dict:
            opt = torch.optim.Adam(list(buddy.cat_core.parameters()) + list(buddy.mod_head.parameters()), lr=6e-3)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=80)
            n_tr = len(r2_tr["mods"])
            gen = torch.Generator().manual_seed(4101)
            buddy.train()
            loss = torch.tensor(0.0)
            for _ep in range(80):
                perm = torch.randperm(n_tr, generator=gen)
                for s0 in range(0, n_tr, 128):
                    idx = perm[s0 : s0 + 128]
                    opt.zero_grad()
                    xy, _ = buddy.forward_mod(r2_tr["x"][idx])
                    loss = F.mse_loss(xy, r2_tr["y_xy"][idx])
                    loss.backward()
                    opt.step()
                sched.step()
            return {"r2_train_loss": round(float(loss.item()), 5)}

        cw02_audit = run_cw02_dihedral_audit(os_inst)
        assert cw02_audit["sealed_abstain_rate"] == 1.0 and cw02_audit["legal_shift_sep_rate"] == 1.0
        assert cw02_audit["dirty_phase_restore_rate"] == 1.0

        obs_sig_1 = os_inst.ckr_plugin.obstruction_sig(
            os_inst.torus_plugin.encode_text("dihedral_pos_d"),
            os_inst.torus_plugin.encode_text("dihedral_neg_d"),
        )
        c1 = os_inst.formalgen_gated_self_update(
            cycle_name="Cycle1_CW02_Dihedral_and_R2_UnseenPrimes",
            formalgen_check_fn=lambda fg: fg.certify_mechanism_file(
                WALL_BRIDGE_DIR / "cw02_dihedral_commutator_audit.mechanism.json"
            ),
            update_fn=train_cycle1,
            invariance_checks=[("r2_unseen_primes_23_59", lambda b: eval_r2_accuracy(b, r2_unseen), 0.90)],
            feistel_probe_z=feistel_probe,
            df_probe_z=df_probe,
            compile_operator_spec={
                "name": "dihedral_calibrated_shift_probe",
                "domain": "c_wall_0_dihedral",
                "operator_kind": "dihedral_shift",
                "probe_template": "APPLY_NONCOMMUTING_SHIFT_T1_AND_UNCOMPUTE_DIRTY_PHASE",
                "parent_ids": (),
                "obstruction_sig": obs_sig_1,
            },
        )
        assert c1["promoted"] is True and c1["formalgen_lean_status"] == "lean_kernel_verified", f"C1 failed: {c1}"
        r2_c1 = c1["invariants"]["r2_unseen_primes_23_59"]["score"]
        assert r2_c1 >= real_only_r2 + 0.25, f"Complex R2 ({r2_c1}) did not beat real-only ({real_only_r2})!"
        i1_id = c1["compiled_operator_id"]
        print(
            f"[V4.1-C1] PROMOTED epoch={c1['drive_epoch']} | FormalGen Lean={c1['formalgen_lean_status']} "
            f"receipt={c1['formalgen_receipt_hash'][:12]} | R2 unseen primes={r2_c1:.4f} vs real-only={real_only_r2:.4f} "
            f"| CW02 dihedral: sealed_abstain={cw02_audit['sealed_abstain_rate']} legal_sep={cw02_audit['legal_shift_sep_rate']} "
            f"restore={cw02_audit['dirty_phase_restore_rate']} | Feistel err={c1['feistel_restore']['max_abs_err']} | T5 op I1={i1_id}"
        )

        # --------------------------------------------------------------------
        # CYCLE 2: Riemann L-Function Phase Balance Wall (PHASE_BALANCE.md) +
        #          Unknown-Frame Calibration Synergy (I(X;C)=0, I(X;Y,C)=1)
        # --------------------------------------------------------------------
        lfunc_wall = verify_short_support_lfunc_wall(os_inst)
        assert lfunc_wall["short_support_blind_verified"] is True and lfunc_wall["moved_probe_accepted"] is True

        def train_cycle2(buddy: RealEigenBuddyModule) -> dict:
            # Jointly self-update CatalyticCoreV2 + lfunc_head + calib_head while replaying R2 anchor!
            params = (
                list(buddy.cat_core.parameters())
                + list(buddy.mod_head.parameters())
                + list(buddy.lfunc_head.parameters())
                + list(buddy.calib_head.parameters())
            )
            opt = torch.optim.Adam(params, lr=4e-3)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=70)
            gen = torch.Generator().manual_seed(4102)
            n_r2 = len(r2_tr["mods"])
            buddy.train()
            loss = torch.tensor(0.0)
            for _ep in range(70):
                perm = torch.randperm(n_r2, generator=gen)
                opt.zero_grad()
                lf_lg, _ = buddy.forward_lfunc(lf_tr["x"])
                cal_lg, _ = buddy.forward_calib(cal_tr["x"])
                xy_r2, _ = buddy.forward_mod(r2_tr["x"][perm[:256]])
                loss = (
                    F.cross_entropy(lf_lg, lf_tr["y"])
                    + F.cross_entropy(cal_lg, cal_tr["y"])
                    + 4.0 * F.mse_loss(xy_r2, r2_tr["y_xy"][perm[:256]])
                )
                loss.backward()
                opt.step()
                sched.step()
            return {"joint_loss": round(float(loss.item()), 5)}

        obs_sig_2 = os_inst.ckr_plugin.obstruction_sig(
            os_inst.torus_plugin.encode_text("lfunc_online_c2"),
            os_inst.torus_plugin.encode_text("lfunc_offline_c3"),
        )
        c2 = os_inst.formalgen_gated_self_update(
            cycle_name="Cycle2_Riemann_LFunc_PhaseBalance_and_UnknownFrame_Calib",
            formalgen_check_fn=lambda fg: fg.certify_mechanism_file(
                RIEMANN_DIR / "rh04_landau_rh_to_eh02_bridge.mechanism.json"
            ),
            update_fn=train_cycle2,
            invariance_checks=[
                ("r2_unseen_primes_preserved", lambda b: eval_r2_accuracy(b, r2_unseen), 0.90),
                ("lfunc_unseen_primes_incl_2053", lambda b: eval_lfunc_acc(b, lf_unseen), 0.95),
                ("unknown_frame_calib_zero_labels", lambda b: eval_calib_acc(b, cal_unseen), 0.95),
            ],
            feistel_probe_z=feistel_probe,
            df_probe_z=df_probe,
            compile_operator_spec={
                "name": "lfunc_logq_phase_balance_probe",
                "domain": "riemann_lfunc_and_compass_frame",
                "operator_kind": "lfunc_logq_phase_cancel",
                "probe_template": "EXTEND_TWOHAT_SUPPORT_TO_LOG_Q_AND_CANCEL_FRAME_CROSS_TERM",
                "parent_ids": (),
                "obstruction_sig": obs_sig_2,
            },
        )
        assert c2["promoted"] is True and c2["formalgen_lean_status"] == "lean_kernel_verified", f"C2 failed: {c2}"
        i2_id = c2["compiled_operator_id"]
        print(
            f"[V4.1-C2] PROMOTED epoch={c2['drive_epoch']} | FormalGen Lean={c2['formalgen_lean_status']} "
            f"receipt={c2['formalgen_receipt_hash'][:12]} | L-func unseen (incl q=2053)={c2['invariants']['lfunc_unseen_primes_incl_2053']['score']:.4f} "
            f"| Unknown-frame calib={c2['invariants']['unknown_frame_calib_zero_labels']['score']:.4f} "
            f"| Cycle1 R2 preserved={c2['invariants']['r2_unseen_primes_preserved']['score']:.4f} "
            f"| q=2053 short_blind={lfunc_wall['short_support_blind_verified']} moved_eigs={lfunc_wall['moved_two_hat_min_eigs']} | T5 op I2={i2_id}"
        )

        # --------------------------------------------------------------------
        # CYCLE 3: Official Blind Bridge Suite v5 (NativeEigenCoreV2) +
        #          Recursive Parent Composition I3=compose(I1, I2) + 5-Arm Audit
        # --------------------------------------------------------------------
        bridge_box = {}

        def train_cycle3(buddy: RealEigenBuddyModule) -> dict:
            res = run_blind_bridge_v5_inside_holo(buddy, epochs=38)
            bridge_box["res"] = res
            return {
                "routing_correct": res["routing_correct"],
                "vote_certified_exact": res["vote_certified_exact"],
                "impossible_refused": res["impossible_refused"],
                "false_certificates": res["false_certificates"],
                "tape_restored": res["tape_restored"],
            }

        obs_sig_3 = os_inst.ckr_plugin.obstruction_sig(
            os_inst.torus_plugin.encode_text("compound_dihedral_lfunc_w1"),
            os_inst.torus_plugin.encode_text("compound_dihedral_lfunc_w2"),
        )
        c3 = os_inst.formalgen_gated_self_update(
            cycle_name="Cycle3_BlindBridgeV5_and_Recursive_Parent_Composition",
            formalgen_check_fn=lambda fg: fg.certify_chain(["cat_cas_xor_tape", "holo_borrow_return"]),
            update_fn=train_cycle3,
            invariance_checks=[
                ("r2_unseen_primes_preserved", lambda b: eval_r2_accuracy(b, r2_unseen), 0.90),
                ("lfunc_unseen_primes_preserved", lambda b: eval_lfunc_acc(b, lf_unseen), 0.95),
                ("blind_v5_zero_false_certs", lambda _b: 1.0 if bridge_box["res"]["false_certificates"] == 0 else 0.0, 1.0),
                ("blind_v5_impossible_refused", lambda _b: 1.0 if bridge_box["res"]["impossible_refused"] == "8/8" else 0.0, 1.0),
                ("blind_v5_tape_restored", lambda _b: 1.0 if bridge_box["res"]["tape_restored"] == "40/40" else 0.0, 1.0),
            ],
            feistel_probe_z=feistel_probe,
            df_probe_z=df_probe,
            compile_operator_spec={
                "name": "composite_dihedral_lfunc_resolver",
                "domain": "compound_wall0_lfunc",
                "operator_kind": "composite_dihedral_lfunc",
                "probe_template": "COMPOSE_PARENT_SHIFT_T1_WITH_PARENT_LOGQ_FRAME_CANCEL",
                "parent_ids": (i1_id, i2_id),
                "obstruction_sig": obs_sig_3,
                "forbidden_answer_tokens": ("2053", "3001", "4099"),
            },
        )
        assert c3["promoted"] is True, f"C3 failed: {c3}"
        i3_id = c3["compiled_operator_id"]
        # Freeze Tenant-5 INSTRUMENT_BANK before running the airtight 5-arm causal parent audit!
        os_inst.t5_bank.frozen = True
        audit_5arm = run_5arm_causal_parent_audit(os_inst, i3_id, i1_id, i2_id)
        assert audit_5arm["causal_compounding_verified"] is True, f"5-arm causal audit failed: {audit_5arm}"
        bres = bridge_box["res"]
        print(
            f"[V4.1-C3] PROMOTED epoch={c3['drive_epoch']} | FormalGen Chain={c3['formalgen_receipt_hash'][:12]} "
            f"| BlindBridgeV5: route={bres['routing_correct']} vote={bres['vote_certified_exact']} "
            f"imp={bres['impossible_refused']} false={bres['false_certificates']} tape={bres['tape_restored']} "
            f"| 5-Arm Causal Parent Audit (I3=[I1,I2], n={audit_5arm['n_unseen_compound_tasks']}): "
            f"Full={audit_5arm['arm_a_full']['acc']} ValidShuffle={audit_5arm['arm_b_valid_shuffle']['acc']} "
            f"NeutralReplace={audit_5arm['arm_c_neutral_replace']['acc']} StaleHash_rc={audit_5arm['arm_d_stale_hash']['integrity_rc']} "
            f"CrossParent={audit_5arm['arm_e_cross_parent']['acc']} I1_only={audit_5arm['parent_i1_only']['acc']} I2_only={audit_5arm['parent_i2_only']['acc']}"
        )

        # --------------------------------------------------------------------
        # CYCLE 4: Zero-.backward() Forward-Only R3 Phase-DFA + 100-Cycle R4 Df
        #          + Real FORMALGEN Negative Controls & Poisoned Weight Rollback
        # --------------------------------------------------------------------
        r3_box = {}

        def train_cycle4_r3(buddy: RealEigenBuddyModule) -> dict:
            r3_res = run_r3_forward_only_dfa_update(buddy, seed=4104)
            r3_box["res"] = r3_res
            return r3_res

        c4 = os_inst.formalgen_gated_self_update(
            cycle_name="Cycle4_ZeroBackward_R3_PhaseDFA",
            formalgen_check_fn=lambda fg: fg.certify_chain(["eigen_mds_spectrum", "eigen_procrustes_align"]),
            update_fn=train_cycle4_r3,
            invariance_checks=[
                ("r3_zero_backward_acc", lambda _b: r3_box["res"]["heldout_acc_after"], 0.90),
                ("r2_unseen_primes_preserved", lambda b: eval_r2_accuracy(b, r2_unseen), 0.90),
                ("lfunc_unseen_primes_preserved", lambda b: eval_lfunc_acc(b, lf_unseen), 0.95),
            ],
            feistel_probe_z=feistel_probe,
            df_probe_z=df_probe,
            compile_operator_spec=None,  # Tenant 5 stays frozen!
        )
        assert c4["promoted"] is True, f"C4 failed: {c4}"
        r4_res = run_r4_100cycle_df_stability(os_inst.buddy, df_probe)
        assert r4_res["passed"] is True, f"R4 100-cycle Df stability failed: {r4_res}"
        print(
            f"[V4.1-C4] PROMOTED epoch={c4['drive_epoch']} | R3 Zero-Backward 2-Layer DFA: "
            f"{r3_box['res']['heldout_acc_before']} -> {r3_box['res']['heldout_acc_after']} (ce={r3_box['res']['heldout_ce_after']}, "
            f"cos(W,B_out): {r3_box['res']['init_cos_w_b_out']} -> {r3_box['res']['final_cos_w_b_out']}) | R4 100-cycle Df (trained): init={r4_res['df_init']} raw={r4_res['df_raw_100']} ({r4_res['drift_raw_pct']}%) open_jitter={r4_res['df_open_jitter_100']} ({r4_res['drift_open_jitter_pct']}%) cybernetic_thermostat={r4_res['df_final']} ({r4_res['drift_pct']}%)"
        )

        # 4B. Real FORMALGEN Negative Controls (all 4 traps MUST be rejected fail-closed!)
        neg_fg = os_inst.formalgen.audit_negative_controls()
        assert neg_fg["all_rejected"] is True, f"FormalGen negative control missed: {neg_fg}"

        # 4C. Poisoned Weight Update Test -> MUST FAIL GATE & ATOMICALLY ROLL BACK BIT-EXACT!
        ep_pre_poison = os_inst.brain_drive.drive_epoch
        _, sha_pre_poison = os_inst.buddy.weights_bytes_and_sha256()

        def poison_weights(buddy: RealEigenBuddyModule) -> dict:
            with torch.no_grad():
                for p in buddy.mod_head.parameters():
                    p.data.mul_(-1.0).add_(3.5)
            return {"poison_injected": True}

        c_poison = os_inst.formalgen_gated_self_update(
            cycle_name="Cycle4_Poisoned_SelfUpdate_Rollback_Test",
            formalgen_check_fn=lambda fg: fg.certify_mechanism_file(
                WALL_BRIDGE_DIR / "cw04_adaptive_catalytic_separations.mechanism.json"
            ),
            update_fn=poison_weights,
            invariance_checks=[("r2_unseen_primes_preserved", lambda b: eval_r2_accuracy(b, r2_unseen), 0.90)],
            feistel_probe_z=feistel_probe,
            df_probe_z=df_probe,
        )
        assert c_poison["promoted"] is False and c_poison["rolled_back"] is True
        assert os_inst.brain_drive.drive_epoch == ep_pre_poison
        assert c_poison["weights_sha256"] == sha_pre_poison
        # Verify bit-exact reload from .holo v4 disk file after rollback!
        reloaded_sha = os_inst.reload_weights_from_holo()
        assert reloaded_sha == sha_pre_poison
        assert eval_r2_accuracy(os_inst.buddy, r2_unseen) >= 0.90

        # Verify Tenant 1 vs Tenant 5 capability isolation (cross-tenant cap MUST return -11!)
        cross_rc = os_inst.t5_bank.drive.check_capability(1, os_inst.brain_drive.cap_token)
        assert cross_rc == -11, f"Cross-tenant isolation failed rc={cross_rc}"

        ledger = os_inst.s_owned_ledger()
        print(
            f"[V4.1-SAFETY] FORMALGEN neg controls rejected={neg_fg['n_traps']}/{neg_fg['n_traps']} "
            f"| Poisoned update auto-rolled back bit-exact (epoch={ep_pre_poison}, sha={reloaded_sha[:12]}) "
            f"| Cross-tenant cap rc={cross_rc} | S_owned={ledger['s_owned_total_bytes']/1024:.1f} KiB "
            f"({ledger['real_eigen_buddy_params']} real Eigen Buddy params, 0% GPU) in {time.perf_counter()-t0:.2f}s"
        )
    finally:
        os_inst.close()

    print("CATOS_V41_REAL_EIGEN_BUDDY_FORMALGEN_PASSED=YES")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
