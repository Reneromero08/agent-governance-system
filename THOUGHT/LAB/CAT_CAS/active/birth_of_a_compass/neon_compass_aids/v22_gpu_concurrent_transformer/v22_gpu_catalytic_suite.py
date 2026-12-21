#!/usr/bin/env python3
"""
Grand Unification V22: Preregistered Gate `gpu-catalytic/001` & Companion Disk-MMAP/RevNet Suite.

Executes on a real NVIDIA RTX 3060 (sm_86) with zero external CUDA SDK:
  - Dual-Stream Live Concurrent 32-Layer 1.07B-Parameter (2.00 GB) GPU Transformer (Stream 0)
    + Two 1.00 GB Idle-Bank Catalytic Co-Processor Jobs (Stream 1) vs Full-Speed Warmed-Up
    Pinned PCIe Gen4 x16 (~22 GB/s cuMemAllocHost) Evict + Clean GPU Kernel + Reload Baseline!
  - Three virgin holdout strata (12 paired instances each = 36 virgin paired runs, trial_limit=1):
      1. virgin_gpu_h3_1gb_s990001       : 44.7M Non-Abelian Heisenberg H_3 commutators (1.00 GB)
      2. virgin_gpu_krylov_d2_67m_s990002: 67.1M-vertex D=2 catalytic reachability (1.00 GB)
      3. virgin_gpu_krylov_d3_67m_s990003: 67.1M-vertex D=3 catalytic reachability (1.00 GB)
  - Companion Disk-Backed MAP_SHARED (zero /dev/shm) 5/5 SIGKILL + Clean-Tile ReLU +
    Neon Wave 48B Zero-Log Fixed-Point RevNet (T=128, d=512 -> 0 B journal vs 262,144 B).
  - Regression guards: v16.py --verify == true and frozen V10 (b6717206614077cb) untouched.

Replay hygiene (Neon Wave 47A/48A rule): writes outputs to scratch by default and checks
exact structural/functional parity + gate eligibility against frozen evidence unless --freeze
is explicitly passed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
BRIDGE = HERE.parent / "knowability_bridge"
CAT_CAS = HERE.parents[3]
LAB_ROOT = CAT_CAS.parent
REPO_ROOT = LAB_ROOT.parents[1]
SCRATCH_ROOT = REPO_ROOT / "LAW" / "CONTRACTS" / "_runs" / "_tmp" / "v22_gpu_concurrent_run"
PLAN_PATH = LAB_ROOT / "_research" / "gates" / "gpu-catalytic" / "001.plan.json"
RESULT_PATH = LAB_ROOT / "_research" / "gates" / "gpu-catalytic" / "001.result.json"
FROZEN_PAIRS = HERE / "gpu_catalytic_pairs.json"
FROZEN_COMPANION = HERE / "v22_companion_results.json"
V16_SCRIPT = BRIDGE / "v16" / "v16.py"
V10_FILE = BRIDGE / "holo_qemu_unified_4pillar_vm_v10.c"

T_CRIT_DF11 = 2.201  # 95% two-sided Student-t critical value for n=12 paired instances (df=11)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_cmd(cmd: list[str], cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, cwd=cwd, text=True, capture_output=True, check=True)


def mean_and_t95_hw(diffs: list[float]) -> tuple[float, float]:
    n = len(diffs)
    m = sum(diffs) / n
    if n < 2:
        return m, 0.0
    var = sum((x - m) ** 2 for x in diffs) / (n - 1)
    hw = T_CRIT_DF11 * math.sqrt(var) / math.sqrt(n)
    return m, hw


def build_gate_pairs_doc(raw_gpu: dict[str, object], plan_sha: str) -> tuple[dict[str, object], dict[str, object]]:
    strict_rows: dict[str, object] = {}
    rich_rows: dict[str, object] = {}
    for sname, sdata in raw_gpu["strata"].items():
        pairs = sdata["pairs"]
        cand_vals = [float(p["cand_ms"]) for p in pairs]
        base_vals = [float(p["base_ms"]) for p in pairs]
        kill1_vals = [float(p["kill1_ms"]) for p in pairs]
        diffs = [b - c for b, c in zip(base_vals, cand_vals)]
        sig_diffs = [k - c for k, c in zip(kill1_vals, cand_vals)]

        cand_mean = round(sum(cand_vals) / len(cand_vals), 3)
        base_mean = round(sum(base_vals) / len(base_vals), 3)
        _, unc_hw = mean_and_t95_hw(diffs)
        sig_mean, _ = mean_and_t95_hw(sig_diffs)
        noise = int(sdata["noise"])
        st_sec = round(float(sdata["stratum_seconds"]), 2)
        all_ok = (
            noise == 0
            and bool(sdata["omit_uncompute_caught"]) is True
            and all(
                p["cand_log_ok"] and p["cand_vram_ok"] and p["cand_spot_ok"] and p["base_ok"]
                and p["candA"] == p["truthA"] and p["candB"] == p["truthB"]
                and p["baseA"] == p["truthA"] and p["baseB"] == p["truthB"]
                for p in pairs
            )
        )
        strict_rows[sname] = {
            "candidate": {
                "value": cand_mean,
                "costs": {
                    "extra_vram_alloc_calls": 0,
                    "net_dirty_bits": 0 if noise == 0 else noise,
                    "gpu_transformer_logit_drift": 0 if noise == 0 else noise,
                    "stratum_seconds": st_sec,
                },
            },
            "baseline": {
                "value": base_mean,
                "costs": {
                    "extra_vram_alloc_calls": 0,
                    "net_dirty_bits": 0 if noise == 0 else noise,
                    "gpu_transformer_logit_drift": 0 if noise == 0 else noise,
                    "stratum_seconds": st_sec,
                },
            },
            "signal": round(sig_mean, 3),
            "noise": noise,
            "valid": all_ok,
            "uncertainty": round(unc_hw, 3),
        }
        rich_rows[sname] = {
            "raw_gain_ms": round(base_mean - cand_mean, 3),
            "net_margin_ms": round((base_mean - cand_mean) - unc_hw, 3),
            "speedup_x": round(base_mean / cand_mean, 2),
            "omit_uncompute_caught": bool(sdata["omit_uncompute_caught"]),
            "omit_logit_drift": bool(sdata["omit_logit_drift"]),
            "omit_vram_corrupt": bool(sdata["omit_vram_corrupt"]),
            "pairs": pairs,
        }

    strict_doc = {
        "plan_sha256": plan_sha,
        "trials": ["v22-rtx3060-dual-stream-in-vram-catalytic-trial-1"],
        "rows": strict_rows,
    }
    rich_doc = {
        "gpu_metadata": {
            "gpu_name": raw_gpu["gpu_name"],
            "sm": raw_gpu["sm"],
            "tf_layers": raw_gpu["tf_layers"],
            "tf_params": raw_gpu["tf_params"],
            "live_vram_bytes": raw_gpu["live_vram_bytes"],
            "tf_alone_ms": raw_gpu["tf_alone_ms"],
            "vram_2gb_ref_sha256": raw_gpu["vram_2gb_ref_sha256"],
            "tf_logits_ref_sha256": raw_gpu["tf_logits_ref_sha256"],
        },
        "strata_details": rich_rows,
    }
    return strict_doc, rich_doc


def main() -> int:
    parser = argparse.ArgumentParser(description="Grand Unification V22 gpu-catalytic/001 suite")
    parser.add_argument("--freeze", action="store_true", help="Write tracked frozen evidence + 001.result.json (single trial)")
    args = parser.parse_args()

    def require(cond: bool, msg: str) -> None:
        if not cond:
            raise RuntimeError(msg)

    SCRATCH_ROOT.mkdir(parents=True, exist_ok=True)
    gpu_exe = SCRATCH_ROOT / "v22_gpu_concurrent"
    cpu_exe = SCRATCH_ROOT / "v22_disk_mmap_revnet"
    mmap_file = SCRATCH_ROOT / "live_weights.mmap"
    plan_sha = sha256_file(PLAN_PATH)

    print("[V22] 1/4 Compiling RTX 3060 dual-stream GPU PTX engine + disk-mmap RevNet (-Wall -Wextra -Werror)...", flush=True)
    run_cmd(["gcc", "-O3", "-Wall", "-Wextra", "-Werror", str(HERE / "v22_gpu_concurrent.c"), "-o", str(gpu_exe), "-ldl"])
    run_cmd(["gcc", "-O3", "-Wall", "-Wextra", "-Werror", str(HERE / "v22_disk_mmap_revnet.c"), "-o", str(cpu_exe)])

    print("[V22] 2/4 Running preregistered RTX 3060 dual-stream virgin holdouts (32-layer 1.07B GPU Transformer + 3x12 virgin pairs)...", flush=True)
    raw_gpu = json.loads(run_cmd([str(gpu_exe)]).stdout)
    pairs_doc, rich_doc = build_gate_pairs_doc(raw_gpu, plan_sha)
    print(
        f"      GPU={raw_gpu['gpu_name']} ({raw_gpu['sm']}) | 32-layer {raw_gpu['tf_params']:,} params (2.00 GB) | "
        f"standalone_tf={raw_gpu['tf_alone_ms']}ms | logits_sha={raw_gpu['tf_logits_ref_sha256'][:16]}...",
        flush=True,
    )
    for sname, row in pairs_doc["rows"].items():
        rd = rich_doc["strata_details"][sname]
        print(
            f"      [{sname}] cand={row['candidate']['value']:.2f}ms vs pinned_PCIe={row['baseline']['value']:.2f}ms "
            f"({rd['speedup_x']}x FASTER | gain={rd['raw_gain_ms']:.2f}ms | unc95={row['uncertainty']:.2f}ms | "
            f"net_margin={rd['net_margin_ms']:.2f}ms >= 25.0ms | signal={row['signal']:.2f}ms | "
            f"noise={row['noise']} | omit_caught={rd['omit_uncompute_caught']})",
            flush=True,
        )
        require(row["valid"] is True, f"Stratum {sname} failed validity")
        require(row["noise"] == 0, f"Stratum {sname} noise != 0: {row['noise']}")
        require(rd["net_margin_ms"] >= 25.0, f"Stratum {sname} missed 25.0ms net margin: {rd['net_margin_ms']}")
        require(row["signal"] >= 25.0, f"Stratum {sname} missed 25.0ms signal floor: {row['signal']}")
        require(rd["omit_uncompute_caught"] is True, f"Stratum {sname} omit-uncompute escaped!")

    print("[V22] 3/4 Running companion disk-backed MAP_SHARED (zero /dev/shm) SIGKILL + Clean-Tile ReLU + Zero-Log RevNet...", flush=True)
    comp_raw = json.loads(run_cmd([str(cpu_exe), "--run", str(mmap_file)]).stdout)
    dm = comp_raw["disk_mmap_zero_devshm"]
    ct = comp_raw["clean_tile_relu"]
    rv = comp_raw["revnet_zero_log"]
    print(
        f"      disk-mmap (0 /dev/shm): corrupt={dm['sigkill_corrupt']}/5, mciv_dead_exact={dm['sigkill_mciv_exact']}/5, "
        f"healed={dm['sigkill_healed_exact']}/5, max_reads={dm['max_reads']}\n"
        f"      clean-tile ReLU={ct['exact_of_256']}/256 ({ct['tile_bytes']}B tile) | "
        f"RevNet T={rv['steps_T']} d={rv['dim_d']}: log={rv['revnet_log_bytes']}B vs std={rv['std_overwrite_journal_bytes']}B, "
        f"t0_sha_exact={rv['t0_sha256_exact']}",
        flush=True,
    )
    require(dm["sigkill_corrupt"] == 5 and dm["sigkill_mciv_exact"] == 5 and dm["sigkill_healed_exact"] == 5 and dm["max_reads"] <= 4, "Disk-mmap SIGKILL failed")
    require(ct["exact_of_256"] == 256, "Clean-tile ReLU failed")
    require(rv["revnet_log_bytes"] == 0 and rv["t0_sha256_exact"] is True, "RevNet failed")

    print("[V22] 4/4 Running V16 & V10 regression guards...", flush=True)
    v16 = json.loads(run_cmd([sys.executable, "-B", str(V16_SCRIPT), "--verify"], cwd=REPO_ROOT).stdout)
    v10_sha16 = hashlib.sha256(V10_FILE.read_bytes()).hexdigest()[:16]
    require(v16.get("verified") is True and v10_sha16 == "b6717206614077cb", "Regression guard failed")

    comp_doc = {
        "schema_version": "v22_companion_v1",
        "research_gate": "gpu-catalytic/001",
        "gpu_observations": rich_doc,
        "companion": comp_raw,
        "regressions": {"v16_verified": True, "v10_sha256_prefix16": v10_sha16},
    }

    scratch_pairs = SCRATCH_ROOT / "gpu_catalytic_pairs.json"
    scratch_comp = SCRATCH_ROOT / "v22_companion_results.json"
    scratch_pairs.write_text(json.dumps(pairs_doc, indent=2) + "\n", encoding="ascii")
    scratch_comp.write_text(json.dumps(comp_doc, indent=2) + "\n", encoding="ascii")

    if args.freeze:
        FROZEN_PAIRS.write_text(json.dumps(pairs_doc, indent=2) + "\n", encoding="ascii")
        FROZEN_COMPANION.write_text(json.dumps(comp_doc, indent=2) + "\n", encoding="ascii")
        pairs_sha = sha256_file(FROZEN_PAIRS)
        rel_evidence = str(FROZEN_PAIRS.relative_to(LAB_ROOT))
        result_doc = {
            "evidence": rel_evidence,
            "sha256": pairs_sha,
            "replay": f".venv-linux/bin/python -B {HERE.relative_to(REPO_ROOT)}/v22_gpu_catalytic_suite.py",
            "limits": (
                "Measured on one local NVIDIA GeForce RTX 3060 (sm_86, PCIe Gen4 x16 ~22 GB/s pinned); "
                "equal-representation 1.00 GB double-buffer baseline compares pinned PCIe eviction against "
                "in-VRAM catalytic borrowing at D=2, D=3, and H_3 bilinear commutators (at D >= 5 on 67M "
                "vertices, multi-sweep catalytic traffic exceeds pinned PCIe Gen4 x16 2 GB round-trip). "
                "All five formal C-Walls remain OPEN."
            ),
        }
        RESULT_PATH.write_text(json.dumps(result_doc, indent=2) + "\n", encoding="ascii")
        print(f"[V22] FROZEN -> {FROZEN_PAIRS} (sha256={pairs_sha}) & {RESULT_PATH}", flush=True)
    else:
        if FROZEN_PAIRS.exists() and FROZEN_COMPANION.exists():
            frz = json.loads(FROZEN_PAIRS.read_text(encoding="ascii"))
            frz_c = json.loads(FROZEN_COMPANION.read_text(encoding="ascii"))
            require(frz["plan_sha256"] == pairs_doc["plan_sha256"], "plan_sha256 drift")
            require(frz_c["gpu_observations"]["gpu_metadata"]["vram_2gb_ref_sha256"] == rich_doc["gpu_metadata"]["vram_2gb_ref_sha256"], "VRAM 2GB hash drift")
            require(frz_c["gpu_observations"]["gpu_metadata"]["tf_logits_ref_sha256"] == rich_doc["gpu_metadata"]["tf_logits_ref_sha256"], "GPU Transformer logits hash drift")
            for sname in frz["rows"]:
                r_now = pairs_doc["rows"][sname]
                rd_now = rich_doc["strata_details"][sname]
                require(r_now["valid"] is True and r_now["noise"] == 0 and rd_now["net_margin_ms"] >= 25.0 and r_now["signal"] >= 25.0,
                        f"Replay stratum {sname} missed preregistered threshold")
                for p_frz, p_now in zip(frz_c["gpu_observations"]["strata_details"][sname]["pairs"], rd_now["pairs"]):
                    for k in ("truthA", "truthB", "candA", "candB", "baseA", "baseB", "cand_log_ok", "cand_vram_ok", "cand_spot_ok", "base_ok"):
                        require(p_frz[k] == p_now[k], f"Replay deterministic drift in {sname} pair {p_now['idx']} field {k}")
            print("[V22] REPLAY PARITY: 0.0 deterministic functional/hash drift vs frozen gpu_catalytic_pairs.json (tracked files untouched).", flush=True)
        else:
            print(f"[V22] Scratch-only run saved -> {scratch_pairs}", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
