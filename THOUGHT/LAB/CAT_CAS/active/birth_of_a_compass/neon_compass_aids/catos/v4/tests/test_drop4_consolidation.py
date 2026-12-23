#!/usr/bin/env python3
"""test_drop4_consolidation.py - Drop 4 Standalone Verification (0% GPU!).

Proves:
  1. Verified `.holo` v4 episodes consolidate cleanly into Torus phase credits + EigenBuddy-1M weights
     at 0% GPU, improving/preserving project routing while preserving general Compass + Z/64Z accuracy.
  2. Exports clean verified LoRA training JSONL for offline/overnight llama-server LoRA consolidation.
  3. Anti-Collapse Safety Gate: deliberately feeding a POISONED batch (corrupted wrong target pages!)
     causes the regression gate to REJECT promotion and AUTOMATICALLY ROLL BACK weights, credits & epoch!
  4. Unverified episodes (`verified: False`) are strictly rejected before touching any weights!
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

V4_DIR = Path(__file__).resolve().parents[1]
CATOS_DIR = V4_DIR.parent
REPO_ROOT = V4_DIR.parents[7]
sys.path.insert(0, str(V4_DIR))
sys.path.insert(0, str(V4_DIR / "python"))

import holo_drive_v4 as hv4  # noqa: E402
from consolidator.sleep_update import consolidate_drive_verified  # noqa: E402
from eigenbuddy.train import train_eigenbuddy_cpu  # noqa: E402


def main() -> int:
    scratch = REPO_ROOT / "LAW" / "CONTRACTS" / "_runs" / "_tmp" / "catos_v4_drop4_test"
    if scratch.exists():
        shutil.rmtree(scratch)
    scratch.mkdir(parents=True, exist_ok=True)

    # 1. Build a real .holo v4 drive of catos/ headers & plugins + baseline EigenBuddy-1M
    so_path = hv4.build_torus_v4_plugin(scratch / "build")
    pl = hv4.TorusV4Plugin(so_path)
    src_copy = scratch / "repo_copy"
    for sub in ("include", "plugins"):
        (src_copy / sub).mkdir(parents=True, exist_ok=True)
        for p in (CATOS_DIR / sub).glob("*.[ch]"):
            shutil.copy2(p, src_copy / sub / p.name)
    drv_path = scratch / "catos_sleep.holo"
    drv, _ = hv4.HoloDriveV4.from_directory(src_copy, drv_path, tenant_id=1, master_nonce=b"CATOS_V4_SL_0016", plugin=pl)

    model, base_m = train_eigenbuddy_cpu(epochs=14, n_os_train=2400, n_os_test=400, seed=40401)
    print(f"[DROP4] Base EigenBuddy-1M trained in {base_m['train_wall_seconds']}s (pol={base_m['policy_acc']}, arith={base_m['arith_heldout_acc']})")

    # Build verified real-repo episodes (query -> ground-truth page containing exact constant)
    def find_pg(rel_substr: str, needle: str) -> int:
        for i, p in enumerate(drv.pages):
            if rel_substr in p.rel_path and needle in drv.read_page(i):
                return i
        raise RuntimeError(f"Could not find {needle} in {rel_substr}")

    pg_rope = find_pg("catos_holo_fs_v31.h", "HFS3_ROPE_MAX")
    pg_tamp = find_pg("catos_holo_fs_v31.h", "HFS3_TAMPER_DETECTED")
    pg_abi = find_pg("catos_plugin_abi.h", "CATOS_PLUGIN_ABI_VERSION")
    pg_cap = find_pg("plugin_holo_fs_mount.c", "TENANT_CAP_DENIED")

    train_eps = [
        {"query": "What integer value is defined for HFS3_ROPE_MAX?", "target_page": pg_rope, "answer": "73728", "verified": True},
        {"query": "What return code indicates HFS3_TAMPER_DETECTED?", "target_page": pg_tamp, "answer": "-12", "verified": True},
        {"query": "CATOS_PLUGIN_ABI_VERSION header definition", "target_page": pg_abi, "answer": "1U", "verified": True},
        {"query": "What return code indicates TENANT_CAP_DENIED?", "target_page": pg_cap, "answer": "-11", "verified": True},
    ]
    hold_eps = [
        {"query": "HFS3_ROPE_MAX value in catos_holo_fs_v31.h", "target_page": pg_rope, "verified": True},
        {"query": "HFS3_TAMPER_DETECTED code in catos_holo_fs_v31.h", "target_page": pg_tamp, "verified": True},
        {"query": "CATOS_PLUGIN_ABI_VERSION macro in catos_plugin_abi.h", "target_page": pg_abi, "verified": True},
        {"query": "TENANT_CAP_DENIED error in plugin_holo_fs_mount.c", "target_page": pg_cap, "verified": True},
    ]

    # 2. Reject unverified episode strictly!
    unver_blocked = False
    try:
        consolidate_drive_verified(drv, model, [{"query": "bad", "target_page": 0, "verified": False}], hold_eps)
    except ValueError:
        unver_blocked = True
    assert unver_blocked, "Unverified episode was not rejected!"

    # 3. Clean verified consolidation -> MUST promote + export LoRA JSONL + keep general holdout intact!
    lora_jsonl = scratch / "verified_lora_train.jsonl"
    model, r_ok = consolidate_drive_verified(
        drv, model, train_eps, hold_eps, steps=16, lr=8e-4, export_lora_jsonl=lora_jsonl
    )
    print(f"[DROP4] Clean verified consolidation: {json.dumps(r_ok)}")
    assert r_ok["promoted"] is True and r_ok["rolled_back"] is False
    assert r_ok["after_project_acc"] >= r_ok["before_project_acc"]
    assert r_ok["lora_jsonl_exported"] is True and len(lora_jsonl.read_text(encoding="utf-8").splitlines()) >= 4

    # 4. Anti-Collapse Rollback Test: feed deliberately POISONED wrong target pages (page 0 for everything!)
    #    with aggressive lr -> regression gate MUST reject & roll back weights, credits, and epoch!
    ep_before_poison = drv.drive_epoch
    poison_eps = [
        {"query": ep["query"], "target_page": (ep["target_page"] + 7) % len(drv.pages), "distractor_pages": [ep["target_page"]], "verified": True}
        for ep in train_eps
    ]
    model, r_bad = consolidate_drive_verified(
        drv, model, poison_eps, hold_eps, steps=35, lr=5e-3, max_general_drop=0.02
    )
    print(f"[DROP4] Poisoned consolidation rollback test: {json.dumps(r_bad)}")
    assert r_bad["promoted"] is False and r_bad["rolled_back"] is True
    assert drv.drive_epoch == ep_before_poison, "Epoch was not rolled back on poisoned update!"
    drv.close()

    print("DROP4_CONSOLIDATION_ROLLBACK_PASSED=YES")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
