"""test_stream_lexer_m1_v4.py - Opt-in PyTorch tests for Mountain 1 (Real-Code Non-Group Lexer)
and Mountain 1+3 End-to-End Q16-RevGRU Signed Cartridge Bare-Metal QEMU Parity.
"""
from __future__ import annotations

from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from EIGEN_HOLO.eigen_buddy.core.stream_lexer_m1_v4 import (
    DEFAULT_TEST_FILES,
    DEFAULT_TRAIN_FILES,
    Q16RevConvexBilinearBuddy,
    Q16RevGRUBuddy,
    extract_clean_boundary_windows,
    lex_real_source_file,
    pack_q16_revgru_to_signed_holo_cartridge,
    run_q16_revgru_int64_reference,
)
from EIGEN_HOLO.holo.container import (
    HoloDriveV5,
    generate_ed25519_keypair,
    qemu_toolchain_available,
    run_qemu_appliance_rpc,
)


def _container_dir() -> Path:
    return Path(__file__).resolve().parents[3] / "holo" / "container"


def test_mountain1_q16_revgru_trains_on_real_code_and_matches_bare_metal_qemu(tmp_path: Path) -> None:
    cdir = _container_dir()
    x_tr, y_tr = extract_clean_boundary_windows([cdir / f for f in DEFAULT_TRAIN_FILES], win_len=24, stride=8, max_wins=160)
    x_te, y_te = extract_clean_boundary_windows([cdir / f for f in DEFAULT_TEST_FILES], win_len=64, stride=16, max_wins=32)

    torch.manual_seed(42)
    model = Q16RevGRUBuddy(n_vocab=10, d_half=8, hid=20, n_classes=4, shift=1)
    opt = torch.optim.Adam(model.parameters(), lr=0.03)
    for _ in range(60):
        opt.zero_grad()
        lg, _, gp, _ = model.forward_seq(x_tr)
        loss = F.cross_entropy(lg.reshape(-1, 4), y_tr.reshape(-1)) + 0.02 * gp
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()

    with torch.no_grad():
        lg_te, _, _, _ = model.forward_seq(x_te)
        acc_64 = float((lg_te.argmax(-1) == y_te).to(torch.float64).mean().item())
    assert acc_64 >= 0.70

    priv_pem, _pub_pem = generate_ed25519_keypair()
    cart_path = tmp_path / "m1_q16_revgru_test.holo"
    cinfo = pack_q16_revgru_to_signed_holo_cartridge(model, cart_path, private_key_pem=priv_pem)
    assert cinfo["ok"] is True and cart_path.exists()

    drv, _ = HoloDriveV5.mount(cart_path, full_audit=True)
    try:
        dtape = drv.get_tensor_numpy("dirty_tape_4k").tobytes()
        rq16 = drv.get_tensor_numpy("rq16_weights").tobytes()
    finally:
        drv.close()

    h_toks, _ = lex_real_source_file(cdir / "hfs5_guest.h")
    stream = h_toks[:512]
    ref_m0 = run_q16_revgru_int64_reference(rq16, stream, dtape, start_from_zero_state=True)
    ref_m1 = run_q16_revgru_int64_reference(rq16, stream, dtape, start_from_zero_state=False)
    assert ref_m0["sha256_restored"] is True and ref_m0["max_state_restore_err_q16"] == 0
    assert ref_m1["sha256_restored"] is True and ref_m1["max_state_restore_err_q16"] == 0

    if not qemu_toolchain_available():
        pytest.skip("QEMU bare-metal toolchain unavailable")

    tok_str = "".join(str(t) for t in stream)
    qres = run_qemu_appliance_rpc(
        cart_path,
        commands=[
            f"LOAD_TOKENS {tok_str}",
            "BUDDY_Q16_RUN 0 0",
            "BUDDY_Q16_RUN 1 0",
        ],
    )
    assert qres["ok"] is True and qres["boot"]["ed25519_ok"] is True
    _r_ld, r_b0, r_b1, _r_q = qres["responses"]
    assert r_b0["ok"] is True and r_b0["final_logits_q16"] == ref_m0["final_logits_q16"]
    assert r_b0["total_dumped_bits"] == ref_m0["total_dumped_bits"]
    assert r_b1["ok"] is True and r_b1["final_logits_q16"] == ref_m1["final_logits_q16"]
    assert r_b1["pre_sha256"] == r_b1["post_sha256"]


def test_phase25_q16_revgru_convex_v2_trains_and_matches_bare_metal_qemu(tmp_path: Path) -> None:
    cdir = _container_dir()
    x_tr, y_tr = extract_clean_boundary_windows([cdir / f for f in DEFAULT_TRAIN_FILES], win_len=24, stride=8, max_wins=160)
    x_te, y_te = extract_clean_boundary_windows([cdir / f for f in DEFAULT_TEST_FILES], win_len=128, stride=32, max_wins=32)

    torch.manual_seed(42)
    model = Q16RevConvexBilinearBuddy(n_vocab=10, d_half=8, hid=16, n_classes=4)
    opt = torch.optim.Adam(model.parameters(), lr=0.025)
    for _ in range(80):
        opt.zero_grad()
        lg, _, gp, _ = model.forward_seq(x_tr)
        loss = F.cross_entropy(lg.reshape(-1, 4), y_tr.reshape(-1)) + 0.05 * gp
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()

    with torch.no_grad():
        lg_te, w_te, _, bps_te = model.forward_seq(x_te)
        acc_128 = float((lg_te.argmax(-1) == y_te).to(torch.float64).mean().item())
        max_state_abs = float(w_te.abs().max().item())
    assert acc_128 >= 0.72
    assert max_state_abs <= 1.0001
    assert bps_te < 16.0

    priv_pem, _pub_pem = generate_ed25519_keypair()
    cart_path = tmp_path / "m1_q16_revgru_v2_test.holo"
    cinfo = pack_q16_revgru_to_signed_holo_cartridge(model, cart_path, private_key_pem=priv_pem)
    assert cinfo["ok"] is True

    drv, _ = HoloDriveV5.mount(cart_path, full_audit=True)
    try:
        dtape = drv.get_tensor_numpy("dirty_tape_4k").tobytes()
        rq16 = drv.get_tensor_numpy("rq16_weights").tobytes()
    finally:
        drv.close()

    h_toks, _ = lex_real_source_file(cdir / "hfs5_guest.h")
    stream = h_toks[:1024]
    ref_m0 = run_q16_revgru_int64_reference(rq16, stream, dtape, start_from_zero_state=True)
    ref_m1 = run_q16_revgru_int64_reference(rq16, stream, dtape, start_from_zero_state=False)
    assert ref_m0["rq16_version"] == 2 and ref_m0["sha256_restored"] is True
    assert ref_m1["rq16_version"] == 2 and ref_m1["sha256_restored"] is True

    if not qemu_toolchain_available():
        pytest.skip("QEMU bare-metal toolchain unavailable")

    tok_str = "".join(str(t) for t in stream)
    qres = run_qemu_appliance_rpc(
        cart_path,
        commands=[
            f"LOAD_TOKENS {tok_str}",
            "BUDDY_Q16_RUN 0 0",
            "BUDDY_Q16_RUN 1 0",
        ],
    )
    assert qres["ok"] is True and qres["boot"]["ed25519_ok"] is True
    _r_ld, r_b0, r_b1, _r_q = qres["responses"]
    assert r_b0["ok"] is True and r_b0["final_logits_q16"] == ref_m0["final_logits_q16"]
    assert r_b0["total_dumped_bits"] == ref_m0["total_dumped_bits"]
    assert r_b1["ok"] is True and r_b1["final_logits_q16"] == ref_m1["final_logits_q16"]
    assert r_b1["pre_sha256"] == r_b1["post_sha256"]


def test_phase28_neural_q16_revgru_compass_rollback_controller() -> None:
    from EIGEN_HOLO.eigen_buddy.core.stream_lexer_m1_v4 import run_neural_compass_rollback_benchmark

    res = run_neural_compass_rollback_benchmark(
        seeds=(42, 43, 44),
        epochs=120,
        max_wins=240,
        stream_files=("hfs5_guest.h", "proof_v5.py"),
        max_stream_len=1024,
    )
    assert res["ok"] is True
    assert res["zero_labels_and_zero_future_tokens"] is True
    for fname in ("hfs5_guest.h", "proof_v5.py"):
        r = res["files"][fname]
        assert r["compass_act_acc"] > r["mean_single_matched_cov_acc"]
        assert r["compass_act_acc"] > r["naive_3world_avg_acc"]
        assert r["error_concentration_ratio"] >= 1.5
        assert r["online_bayes_neural_acc"] > r["naive_3world_avg_acc"]
        assert r["compass_catalytic_resync_acc"] > max(r["single_world_accs"])
        assert r["compass_catalytic_resync_acc"] > r["matched_budget_random_probe_acc"]
        assert r["compass_catalytic_resync_acc"] > r["blind_newline_reset_acc"]
        assert r["compass_catalytic_resync_acc"] > r["random_reset_acc"]
        assert r["int64_rollback_sha256_restored"] is True
        assert r["int64_rollback_max_err_q16"] == 0
        assert r["int64_rollback_sink_bytes"] < 4096


def test_phase29_trained_pytorch_q16_revgru_qemu_catalytic_dreamer(tmp_path: Path) -> None:
    """Train TWO real PyTorch Q16RevConvexBilinearBuddy code-lexers (seeds 42 & 43), pack BOTH
    into ONE Ed25519-signed HFS5 DRMR cartridge, and execute COMPASS_DREAM_RUN directly inside
    bare-metal QEMU with 0-bit exact parity against Python."""
    from EIGEN_HOLO.holo.container.compass_os_v5 import (
        pack_drmr_dreamer_blob,
        run_compass_dream_q16_reference,
        seal_drmr_dreamer_cartridge_v5,
    )

    cdir = _container_dir()
    x_tr, y_tr = extract_clean_boundary_windows(
        [cdir / f for f in DEFAULT_TRAIN_FILES], win_len=24, stride=8, max_wins=160
    )

    rq16_blobs = []
    for seed in (42, 43):
        torch.manual_seed(seed)
        model = Q16RevConvexBilinearBuddy(n_vocab=10, d_half=8, hid=16, n_classes=4)
        opt = torch.optim.Adam(model.parameters(), lr=0.025)
        for _ in range(45):
            opt.zero_grad()
            lg, _, gp, _ = model.forward_seq(x_tr)
            loss = F.cross_entropy(lg.reshape(-1, 4), y_tr.reshape(-1)) + 0.05 * gp
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        rq16_blobs.append(model.export_q16_int32_blob())

    drmr_blob = pack_drmr_dreamer_blob(rq16_blobs, rollback_k=3, sigma_delta_q16=16384, w_other_q16=0)
    priv_pem, _ = generate_ed25519_keypair()
    cart_path = tmp_path / "trained_pytorch_dreamer_m2.holo"
    seal = seal_drmr_dreamer_cartridge_v5(drmr_blob, cart_path, priv_pem, dirty_tape_seed=29942)
    h_toks, _ = lex_real_source_file(cdir / "hfs5_guest.h")
    stream = h_toks[:32]
    ref = run_compass_dream_q16_reference(drmr_blob, stream, seal["dirty_tape_bytes"], mode=1, kill_skip_uncompute=0)
    assert ref["ok"] is True
    assert ref["max_state_err"] == 0
    assert ref["dream_state_err"] == 0
    assert ref["pre_sha256"] == ref["post_sha256"]

    if not qemu_toolchain_available():
        pytest.skip("QEMU bare-metal toolchain unavailable")

    tok_str = "".join(str(t) for t in stream)
    qres = run_qemu_appliance_rpc(
        cart_path,
        commands=[f"LOAD_TOKENS {tok_str}", "COMPASS_DREAM_RUN 1 0", "COMPASS_DREAM_RUN 1 1"],
    )
    assert qres["ok"] is True and qres["boot"]["ed25519_ok"] is True and qres["boot"]["drmr_found"] is True
    _r_ld, r_run, r_kill, _r_q = qres["responses"]
    for k in (
        "ok", "rc", "n_worlds", "n_steps", "act_count", "probe_count",
        "rollback_events", "rollback_steps_total", "dream_resolved_count",
        "dream_state_err", "max_state_err", "total_dumped_bits",
        "final_logits_q16", "transcript_sha256", "pre_sha256", "post_sha256",
    ):
        assert r_run[k] == ref[k], f"Mismatch on {k}: qemu={r_run[k]} vs py={ref[k]}"
    assert r_run["pre_sha256"] == r_run["post_sha256"]
    assert r_kill["ok"] is False and r_kill["rc"] == -12


def test_phase30_trained_pytorch_m3_dream_steering_qemu(tmp_path: Path) -> None:
    """Train THREE real PyTorch Q16RevConvexBilinearBuddy code-lexers (2 honest seeds 42 & 43 +
    1 label-corrupted poisoned seed 99), pack ALL 3 into ONE Ed25519-signed HFS5 DRMR cartridge,
    and execute COMPASS_DREAM_STEER directly on bare-metal QEMU -- proving autonomous bare-metal
    pruning of the poisoned PyTorch network, positive causal ACT lift, and 0-bit exact parity!"""
    import numpy as np

    from EIGEN_HOLO.holo.container.compass_convergence_v5 import (
        _seal_drmr_custom_tape,
        run_compass_dream_steer_q16_reference,
    )
    from EIGEN_HOLO.holo.container.compass_os_v5 import pack_drmr_dreamer_blob

    cdir = _container_dir()
    x_tr, y_tr = extract_clean_boundary_windows(
        [cdir / f for f in DEFAULT_TRAIN_FILES], win_len=24, stride=8, max_wins=160
    )

    rq16_blobs = []
    # Train 2 honest code-lexers (seeds 42, 43) + 1 label-shifted poisoned lexer (seed 99)
    for seed, poisoned in ((42, False), (43, False), (99, True)):
        torch.manual_seed(seed)
        model = Q16RevConvexBilinearBuddy(n_vocab=10, d_half=8, hid=16, n_classes=4)
        opt = torch.optim.Adam(model.parameters(), lr=0.025)
        y_tgt = (y_tr + 1) % 4 if poisoned else y_tr
        for _ in range(55):
            opt.zero_grad()
            lg, _, gp, _ = model.forward_seq(x_tr)
            loss = F.cross_entropy(lg.reshape(-1, 4), y_tgt.reshape(-1)) + 0.05 * gp
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        rq16_blobs.append(model.export_q16_int32_blob())

    drmr_blob = pack_drmr_dreamer_blob(rq16_blobs, rollback_k=3, sigma_delta_q16=16384, w_other_q16=0)
    priv_pem, _ = generate_ed25519_keypair()
    cart_path = tmp_path / "trained_pytorch_dream_steer_m3.holo"
    q16_tape = np.random.default_rng(30942).integers(-8192, 8193, size=(1024,), dtype="<i4").view(np.uint8).copy()
    seal = _seal_drmr_custom_tape(drmr_blob, cart_path, priv_pem, q16_tape)

    h_toks, h_cls = lex_real_source_file(cdir / "hfs5_guest.h")
    stream = h_toks[:32]
    obs_cls = h_cls[:32]
    ref = run_compass_dream_steer_q16_reference(
        drmr_blob, stream, obs_cls, seal["dirty_tape_bytes"], alive_thresh_q16=6554, mode=1, kill_skip_uncompute=0
    )
    assert ref["ok"] is True
    assert ref["pruned_worlds_count"] >= 1
    assert (ref["final_alive_mask"] & 4) == 0  # Poisoned PyTorch world #2 autonomously pruned!
    assert ref["steered_act_count"] > ref["raw_act_count"]
    assert ref["dream_state_err"] == 0 and ref["max_state_err"] == 0
    assert ref["pre_sha256"] == ref["post_sha256"]

    if not qemu_toolchain_available():
        pytest.skip("QEMU bare-metal toolchain unavailable")

    tok_str = "".join(str(t) for t in stream)
    obs_str = "".join(str(c) for c in obs_cls)
    qres = run_qemu_appliance_rpc(
        cart_path,
        commands=[
            f"LOAD_TOKENS {tok_str}",
            f"LOAD_OBS {obs_str}",
            "COMPASS_DREAM_STEER 1 0 6554",
            "COMPASS_DREAM_STEER 1 1 6554",
        ],
    )
    assert qres["ok"] is True and qres["boot"]["ed25519_ok"] is True and qres["boot"]["drmr_found"] is True
    _r_lt, _r_lo, r_run, r_kill, _r_q = qres["responses"]
    for k in (
        "ok", "rc", "n_worlds", "n_steps", "raw_act_count", "steered_act_count",
        "probes_queried", "rollback_events", "rollback_steps_total",
        "pruned_worlds_count", "dream_steered_commits", "singleton_guard_triggers",
        "dream_state_err", "max_state_err", "final_alive_mask", "final_pi_q16",
        "transcript_sha256", "pre_sha256", "post_sha256",
    ):
        assert r_run[k] == ref[k], f"Mismatch on {k}: qemu={r_run[k]} vs py={ref[k]}"
    assert r_run["pre_sha256"] == r_run["post_sha256"]
    assert r_kill["ok"] is False and r_kill["rc"] == -12


def test_phase31_zero_label_self_healing_pytorch_m3_qemu(tmp_path: Path) -> None:
    """Train THREE real PyTorch Q16RevConvexBilinearBuddy code-lexers (2 honest seeds 42 & 43 +
    1 label-corrupted poisoned seed 99), pack ALL 3 into ONE Ed25519-signed HFS5 DRMR cartridge,
    and execute COMPASS_DREAM_SELF_HEAL (rule_id=1 C/Python structural lexer grammar conservation)
    directly on bare-metal QEMU with ZERO LOAD_OBS external labels! Proves autonomous bare-metal
    pruning of the poisoned PyTorch network using ONLY intrinsic structural conservation laws,
    positive causal ACT lift, 0-bit exact transcript parity, and exact dirty-tape restoration."""
    import numpy as np

    from EIGEN_HOLO.holo.container.compass_convergence_v5 import _seal_drmr_custom_tape
    from EIGEN_HOLO.holo.container.compass_gap_closure_v5 import run_compass_dream_self_heal_q16_reference
    from EIGEN_HOLO.holo.container.compass_os_v5 import pack_drmr_dreamer_blob

    cdir = _container_dir()
    x_tr, y_tr = extract_clean_boundary_windows(
        [cdir / f for f in DEFAULT_TRAIN_FILES], win_len=24, stride=8, max_wins=160
    )

    rq16_blobs = []
    for seed, poisoned in ((42, False), (43, False), (99, True)):
        torch.manual_seed(seed)
        model = Q16RevConvexBilinearBuddy(n_vocab=10, d_half=8, hid=16, n_classes=4)
        opt = torch.optim.Adam(model.parameters(), lr=0.025)
        y_tgt = (y_tr + 1) % 4 if poisoned else y_tr
        for _ in range(55):
            opt.zero_grad()
            lg, _, gp, _ = model.forward_seq(x_tr)
            loss = F.cross_entropy(lg.reshape(-1, 4), y_tgt.reshape(-1)) + 0.05 * gp
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        rq16_blobs.append(model.export_q16_int32_blob())

    drmr_blob = pack_drmr_dreamer_blob(rq16_blobs, rollback_k=3, sigma_delta_q16=16384, w_other_q16=0)
    priv_pem, _ = generate_ed25519_keypair()
    cart_path = tmp_path / "trained_pytorch_zero_label_self_heal_m3.holo"
    q16_tape = np.random.default_rng(31942).integers(-8192, 8193, size=(1024,), dtype="<i4").view(np.uint8).copy()
    seal = _seal_drmr_custom_tape(drmr_blob, cart_path, priv_pem, q16_tape)

    h_toks, _h_cls = lex_real_source_file(cdir / "hfs5_guest.h")
    stream = h_toks[:32]
    # STRICT ZERO LABELS: notice _h_cls is NEVER passed to either Python reference or QEMU!
    ref = run_compass_dream_self_heal_q16_reference(
        drmr_blob,
        stream,
        seal["dirty_tape_bytes"],
        rule_id=1,
        alive_thresh_q16=6554,
        mode=1,
        kill_skip_uncompute=0,
    )
    assert ref["ok"] is True
    assert ref["pruned_worlds_count"] >= 1
    assert (ref["final_alive_mask"] & 4) == 0  # Poisoned PyTorch world #2 pruned with ZERO external labels!
    assert ref["total_law_violations"][2] > 0
    assert ref["self_healed_act_count"] > ref["raw_act_count"]
    assert ref["dream_state_err"] == 0 and ref["max_state_err"] == 0
    assert ref["pre_sha256"] == ref["post_sha256"]

    if not qemu_toolchain_available():
        pytest.skip("QEMU bare-metal toolchain unavailable")

    tok_str = "".join(str(t) for t in stream)
    # ZERO LOAD_OBS command sent over serial! Pure intrinsic structural conservation law (rule_id=1)!
    qres = run_qemu_appliance_rpc(
        cart_path,
        commands=[
            f"LOAD_TOKENS {tok_str}",
            "COMPASS_DREAM_SELF_HEAL 1 0 1 6554",
            "COMPASS_DREAM_SELF_HEAL 1 1 1 6554",
        ],
    )
    assert qres["ok"] is True and qres["boot"]["ed25519_ok"] is True and qres["boot"]["drmr_found"] is True
    _r_lt, r_run, r_kill, _r_q = qres["responses"]
    for k in (
        "ok", "rc", "n_worlds", "n_steps", "rule_id", "raw_act_count", "self_healed_act_count",
        "rollback_events", "rollback_steps_total", "pruned_worlds_count",
        "self_healed_commits", "singleton_guard_triggers", "all_violated_conflict_events",
        "total_law_violations", "dream_state_err", "max_state_err", "final_alive_mask",
        "final_pi_q16", "transcript_sha256", "pre_sha256", "post_sha256",
    ):
        assert r_run[k] == ref[k], f"Mismatch on {k}: qemu={r_run[k]} vs py={ref[k]}"
    assert r_run["pre_sha256"] == r_run["post_sha256"]
    assert r_kill["ok"] is False and r_kill["rc"] == -12


def test_phase32_retrace_and_redial_pytorch_m3_qemu(tmp_path: Path) -> None:
    """Train THREE real PyTorch Q16RevConvexBilinearBuddy code-lexers (2 honest seeds 42 & 43 +
    1 label-corrupted poisoned seed 99), pack ALL 3 into ONE Ed25519-signed HFS5 DRMR cartridge,
    and execute COMPASS_DREAM_RETRACE (rule_id=1 C/Python structural lexer grammar conservation)
    directly on bare-metal QEMU with ZERO LOAD_OBS external labels! Proves full-log catalytic
    rewind n_steps->0 and replay 0->n_steps on real PyTorch weights with 0-bit transcript_sha256
    parity, retrace_state_err == 0, max_state_err == 0, pre_sha256 == post_sha256, and fail-closed
    SKIP_UNCOMPUTE rc == -12."""
    import numpy as np

    from EIGEN_HOLO.holo.container.compass_convergence_v5 import _seal_drmr_custom_tape
    from EIGEN_HOLO.holo.container.compass_harvest_v5 import run_compass_dream_retrace_q16_reference
    from EIGEN_HOLO.holo.container.compass_os_v5 import pack_drmr_dreamer_blob

    cdir = _container_dir()
    x_tr, y_tr = extract_clean_boundary_windows(
        [cdir / f for f in DEFAULT_TRAIN_FILES], win_len=24, stride=8, max_wins=160
    )

    rq16_blobs = []
    for seed, poisoned in ((42, False), (43, False), (99, True)):
        torch.manual_seed(seed)
        model = Q16RevConvexBilinearBuddy(n_vocab=10, d_half=8, hid=16, n_classes=4)
        opt = torch.optim.Adam(model.parameters(), lr=0.025)
        y_tgt = (y_tr + 1) % 4 if poisoned else y_tr
        for _ in range(55):
            opt.zero_grad()
            lg, _, gp, _ = model.forward_seq(x_tr)
            loss = F.cross_entropy(lg.reshape(-1, 4), y_tgt.reshape(-1)) + 0.05 * gp
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        rq16_blobs.append(model.export_q16_int32_blob())

    drmr_blob = pack_drmr_dreamer_blob(rq16_blobs, rollback_k=3, sigma_delta_q16=16384, w_other_q16=0)
    priv_pem, _ = generate_ed25519_keypair()
    cart_path = tmp_path / "trained_pytorch_retrace_m3.holo"
    q16_tape = np.random.default_rng(32942).integers(-8192, 8193, size=(1024,), dtype="<i4").view(np.uint8).copy()
    seal = _seal_drmr_custom_tape(drmr_blob, cart_path, priv_pem, q16_tape)

    h_toks, _h_cls = lex_real_source_file(cdir / "hfs5_guest.h")
    stream = h_toks[:32]
    ref = run_compass_dream_retrace_q16_reference(
        drmr_blob,
        stream,
        seal["dirty_tape_bytes"],
        rule_id=1,
        alive_thresh_q16=6554,
        mode=1,
        kill_skip_uncompute=0,
    )
    assert ref["ok"] is True
    assert ref["pruned_worlds_count"] >= 1
    assert (ref["final_alive_mask"] & 4) == 0
    assert ref["full_law_violations"][2] > 0
    assert ref["retrace_state_err"] == 0 and ref["max_state_err"] == 0
    assert ref["pre_sha256"] == ref["post_sha256"]
    if ref["redial_joint_empty"] == 0:
        assert ref["retrace_executed"] == 1
        assert ref["retraced_act_count"] >= ref["pass1_act_count"]

    if not qemu_toolchain_available():
        pytest.skip("QEMU bare-metal toolchain unavailable")

    tok_str = "".join(str(t) for t in stream)
    qres = run_qemu_appliance_rpc(
        cart_path,
        commands=[
            f"LOAD_TOKENS {tok_str}",
            "COMPASS_DREAM_RETRACE 1 0 1 6554",
            "COMPASS_DREAM_RETRACE 1 1 1 6554",
        ],
    )
    assert qres["ok"] is True and qres["boot"]["ed25519_ok"] is True and qres["boot"]["drmr_found"] is True
    _r_lt, r_run, r_kill, _r_q = qres["responses"]
    for k in (
        "ok", "rc", "n_worlds", "n_steps", "rule_id", "raw_act_count", "pass1_act_count",
        "retraced_act_count", "early_steps_recovered", "pruned_worlds_count",
        "locally_familiar_steps", "joint_consistent_mask", "redial_joint_empty",
        "retrace_executed", "full_law_violations", "final_alive_mask", "final_pi_q16",
        "dream_state_err", "retrace_state_err", "max_state_err",
        "transcript_sha256", "pre_sha256", "post_sha256",
    ):
        assert r_run[k] == ref[k], f"Mismatch on {k}: qemu={r_run[k]} vs py={ref[k]}"
    assert r_run["pre_sha256"] == r_run["post_sha256"]
    assert r_kill["ok"] is False and r_kill["rc"] == -12
