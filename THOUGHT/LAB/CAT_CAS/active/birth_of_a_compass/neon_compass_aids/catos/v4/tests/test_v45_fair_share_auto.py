#!/usr/bin/env python3
"""test_v45_fair_share_auto.py - Real Multi-Process Verification for Self-Aware `--gear auto`.

Verifies all 4 self-aware fair-share guarantees using REAL concurrent OS processes:
  - V45-G0: Live 1 -> 2 -> 3 -> 1 dynamic fair-share scaling (100% -> 50% -> 33% -> 100%
            of the desktop-safe CPU & VRAM ceiling, always keeping >= 1.5 GiB display VRAM).
  - V45-G1: Hard crash (`SIGKILL` / kill -9) auto-recovery: dead peer PID is pruned
            immediately via `os.kill(pid, 0)` and surviving instance reclaims 100% ceiling.
  - V45-G2: 3 concurrent OS processes simultaneously running 16 MiB CPU OpenMP + 64 MiB
            RTX 3060 PTX catalytic roundtrips under `--gear auto`: proves 0-bit exact restore,
            sum(cpu_threads) <= desktop ceiling, and strict zero-overlap GPU turn-taking!
  - V45-G3: Heavy external CPU load + tight VRAM CPU fallback + CPU-only fallback +
            manual gear overrides + default `--gear auto` CLI smoke + live cycle + lease cleanup
            + pure 7-bit ASCII + `py_compile` + untouched pinned `catos_v34_pairs.json`.
"""
from __future__ import annotations

import hashlib
import json
import os
import py_compile
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

V4_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = V4_DIR.parents[7]
TMP_DIR = REPO_ROOT / "LAW" / "CONTRACTS" / "_runs" / "_tmp" / "catos_v45_test"
V34_PAIRS = V4_DIR.parent / "catos_v34_pairs.json"
V34_EXPECTED_SHA = "075bebf88c115b9cad8d911aa01df9633a43076815cd27e3bf09ef27bb2620c2"

if str(V4_DIR / "python") not in sys.path:
    sys.path.insert(0, str(V4_DIR / "python"))

import resource_gears_v4 as rg4  # noqa: E402


def _spawn_lease_holder(
    reg_path: Path,
    ready_file: Path,
    stop_file: Path,
    out_file: Path,
) -> subprocess.Popen[str]:
    """Launch a real OS subprocess that holds a FairShareGovernorV4(`auto`) lease until stop_file appears."""
    code = f"""
import json, sys, time
from pathlib import Path
sys.path.insert(0, {str(V4_DIR / "python")!r})
import resource_gears_v4 as rg4

reg = Path({str(reg_path)!r})
ready = Path({str(ready_file)!r})
stop = Path({str(stop_file)!r})
out = Path({str(out_file)!r})

with rg4.FairShareGovernorV4(gear="auto", registry_path=reg) as gov:
    samples = [gov.last_info]
    ready.write_text("READY", encoding="ascii")
    while not stop.exists():
        time.sleep(0.05)
        samples.append(gov.rebalance())
    out.write_text(json.dumps({{"samples": samples}}, indent=2), encoding="ascii")
"""
    return subprocess.Popen(
        [sys.executable, "-B", "-O", "-c", code],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )


def _wait_for_file(path: Path, timeout_s: float = 15.0) -> None:
    deadline = time.monotonic() + timeout_s
    while not path.exists():
        if time.monotonic() >= deadline:
            raise TimeoutError(f"Timed out waiting for {path}")
        time.sleep(0.02)


def _run_g0_dynamic_1_2_3_1() -> Dict[str, Any]:
    reg = TMP_DIR / "g0_leases.json"
    r2, s2, o2 = TMP_DIR / "p2.ready", TMP_DIR / "p2.stop", TMP_DIR / "p2.json"
    r3, s3, o3 = TMP_DIR / "p3.ready", TMP_DIR / "p3.stop", TMP_DIR / "p3.json"

    with rg4.FairShareGovernorV4(gear="auto", registry_path=reg) as gov1:
        st1 = gov1.rebalance()
        ceil_cpu = st1["fair_share"]["desktop_cpu_ceiling"]
        eff_cpu = st1["fair_share"]["effective_cpu_total"]

        # Spawn peer #2 -> both should split 1/2
        p2 = _spawn_lease_holder(reg, r2, s2, o2)
        try:
            _wait_for_file(r2)
            st2 = gov1.rebalance()

            # Spawn peer #3 -> all three should split 1/3
            p3 = _spawn_lease_holder(reg, r3, s3, o3)
            try:
                _wait_for_file(r3)
                time.sleep(0.15)  # Allow peer #2 and #3 heartbeats to see N=3 too
                st3 = gov1.rebalance()
            finally:
                s3.write_text("STOP", encoding="ascii")
                p3.communicate(timeout=15)
        finally:
            s2.write_text("STOP", encoding="ascii")
            p2.communicate(timeout=15)

        # Both peers exited -> Instance #1 must automatically reclaim 100% of safe ceiling!
        st_back = gov1.rebalance()

    p2_data = json.loads(o2.read_text(encoding="ascii"))["samples"]
    p3_data = json.loads(o3.read_text(encoding="ascii"))["samples"]
    p2_saw_3 = any(s["fair_share"]["active_peers"] == 3 for s in p2_data)
    p3_saw_3 = any(s["fair_share"]["active_peers"] == 3 for s in p3_data)

    c1 = st1["gear"]["cpu_threads"]
    c2 = st2["gear"]["cpu_threads"]
    c3 = st3["gear"]["cpu_threads"]
    c_back = st_back["gear"]["cpu_threads"]

    v1 = st1["granted_vram_mib"]
    v2 = st2["granted_vram_mib"]
    v3 = st3["granted_vram_mib"]
    v_back = st_back["granted_vram_mib"]

    gpu_avail = st1["gpu_probe"]["available"]
    vram_ok = True
    if gpu_avail:
        # 1/2 and 1/3 shares must shrink strictly and reserve >= DISPLAY_RESERVE_MIB
        vram_ok = bool(
            v1 > v2 > v3 > 0
            and abs(v2 - v1 // 2) <= 256
            and abs(v3 - v1 // 3) <= 256
            and abs(v_back - v1) <= 256
            and v1 <= st1["gpu_probe"]["free_mib"] - rg4.DISPLAY_RESERVE_MIB
        )

    passed = bool(
        st1["fair_share"]["active_peers"] == 1
        and st2["fair_share"]["active_peers"] == 2
        and st3["fair_share"]["active_peers"] == 3
        and st_back["fair_share"]["active_peers"] == 1
        and c1 == eff_cpu
        and c2 == max(1, st2["fair_share"]["effective_cpu_total"] // 2)
        and c3 == max(1, st3["fair_share"]["effective_cpu_total"] // 3)
        and c_back == st_back["fair_share"]["effective_cpu_total"]
        and p2_saw_3
        and p3_saw_3
        and vram_ok
    )
    return {
        "passed": passed,
        "desktop_cpu_ceiling": ceil_cpu,
        "cpu_threads_1_2_3_back": [c1, c2, c3, c_back],
        "vram_mib_1_2_3_back": [v1, v2, v3, v_back],
        "peers_1_2_3_back": [
            st1["fair_share"]["active_peers"],
            st2["fair_share"]["active_peers"],
            st3["fair_share"]["active_peers"],
            st_back["fair_share"]["active_peers"],
        ],
        "peer2_observed_n3": p2_saw_3,
        "peer3_observed_n3": p3_saw_3,
    }


def _run_g1_sigkill_recovery() -> Dict[str, Any]:
    reg = TMP_DIR / "g1_crash_leases.json"
    ready = TMP_DIR / "crash.ready"
    stop = TMP_DIR / "crash.stop"
    out = TMP_DIR / "crash.json"

    with rg4.FairShareGovernorV4(gear="auto", registry_path=reg) as gov1:
        st_solo = gov1.rebalance()
        victim = _spawn_lease_holder(reg, ready, stop, out)
        _wait_for_file(ready)
        st_with_victim = gov1.rebalance()
        # Hard SIGKILL (-9): victim cannot run atexit or release()!
        victim.kill()
        victim.wait(timeout=10)
        if victim.stdout is not None:
            victim.stdout.close()
        if victim.stderr is not None:
            victim.stderr.close()
        st_after_kill = gov1.rebalance()

    passed = bool(
        st_solo["fair_share"]["active_peers"] == 1
        and st_with_victim["fair_share"]["active_peers"] == 2
        and st_after_kill["fair_share"]["active_peers"] == 1
        and st_after_kill["gear"]["cpu_threads"] == st_after_kill["fair_share"]["effective_cpu_total"]
    )
    return {
        "passed": passed,
        "peers_solo_victim_after_sigkill": [
            st_solo["fair_share"]["active_peers"],
            st_with_victim["fair_share"]["active_peers"],
            st_after_kill["fair_share"]["active_peers"],
        ],
        "cpu_solo_victim_after_sigkill": [
            st_solo["gear"]["cpu_threads"],
            st_with_victim["gear"]["cpu_threads"],
            st_after_kill["gear"]["cpu_threads"],
        ],
    }


def _run_g2_3proc_concurrent_gpu_and_cpu() -> Dict[str, Any]:
    reg = TMP_DIR / "g2_concurrent_leases.json"
    barrier_dir = TMP_DIR / "g2_barrier"
    barrier_dir.mkdir(parents=True, exist_ok=True)

    worker_script = f"""
import json, sys, time
from pathlib import Path
import numpy as np

sys.path.insert(0, {str(V4_DIR / "python")!r})
import catalytic_ram_v4 as cr4

wid = int(sys.argv[1])
reg = Path({str(reg)!r})
bdir = Path({str(barrier_dir)!r})

with cr4.CatalyticRamEngineV4(gear="auto", registry_path=reg) as ram:
    (bdir / f"ready_{{wid}}").write_text("1", encoding="ascii")
    # Barrier: wait until all 3 real OS processes hold active leases simultaneously!
    deadline = time.monotonic() + 20.0
    while len(list(bdir.glob("ready_*"))) < 3:
        if time.monotonic() >= deadline:
            raise TimeoutError("Barrier timeout")
        time.sleep(0.02)

    info = ram.rebalance()
    rng = np.random.default_rng(4500 + wid)
    keys = np.array([(0x517CC1B7 ^ (t * 0x9E3779B9)) & 0xFFFFFFFF for t in range(16)], dtype=np.uint32)

    # 1. 16 MiB CPU OpenMP fair-share roundtrip
    n_pairs_cpu = (16 * 1024 * 1024) // 8
    orig_c = rng.integers(0, 2**32, size=(2 * n_pairs_cpu,), dtype=np.uint32)
    wc = orig_c.copy()
    cpu_ms, cpu_ok = ram.run_cpu_roundtrip(wc, keys)
    cpu_exact = bool(cpu_ok and np.array_equal(orig_c, wc))

    # 2. Two 64 MiB RTX 3060 GPU PTX roundtrips via turn-taking lock
    gpu_windows = []
    gpu_exact_all = True
    gpu_kernel_ms_list = []
    if info["gpu_active"]:
        n_pairs_gpu = (64 * 1024 * 1024) // 8
        orig_g = rng.integers(0, 2**32, size=(2 * n_pairs_gpu,), dtype=np.uint32)
        for _ in range(2):
            wg = orig_g.copy()
            rc, tot_ms, k_ms = ram.run_gpu_roundtrip(wg, keys, gpu_turn_timeout_s=10.0)
            if rc != 0 or not np.array_equal(orig_g, wg):
                gpu_exact_all = False
            gpu_windows.append(list(ram.last_gpu_turn_window))
            gpu_kernel_ms_list.append(round(k_ms, 2))

    # Stay registered briefly so peers finish rebalance at N=3 cleanly
    (bdir / f"done_{{wid}}").write_text("1", encoding="ascii")
    deadline = time.monotonic() + 20.0
    while len(list(bdir.glob("done_*"))) < 3:
        if time.monotonic() >= deadline:
            break
        time.sleep(0.02)

    print(json.dumps({{
        "wid": wid,
        "active_peers": info["fair_share"]["active_peers"],
        "desktop_cpu_ceiling": info["fair_share"]["desktop_cpu_ceiling"],
        "cpu_threads": info["gear"]["cpu_threads"],
        "omp_sweep_threads": info["gear"]["omp_sweep_threads"],
        "granted_vram_mib": info["granted_vram_mib"],
        "gpu_active": info["gpu_active"],
        "cpu_ms": round(cpu_ms, 2),
        "cpu_exact": cpu_exact,
        "gpu_exact_all": gpu_exact_all,
        "gpu_kernel_ms": gpu_kernel_ms_list,
        "gpu_windows": gpu_windows,
    }}))
"""
    t0 = time.perf_counter()
    procs = [
        subprocess.Popen(
            [sys.executable, "-B", "-O", "-c", worker_script, str(i)],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        for i in range(3)
    ]
    results: List[Dict[str, Any]] = []
    for p in procs:
        out, err = p.communicate(timeout=45)
        if p.returncode != 0:
            raise RuntimeError(f"Concurrent worker failed (rc={p.returncode}):\n{err}")
        results.append(json.loads(out.strip().splitlines()[-1]))
    wall_s = round(time.perf_counter() - t0, 3)

    # Check strict zero-overlap mutual exclusion across all GPU turn windows!
    all_windows: List[Tuple[float, float, int]] = []
    for r in results:
        for w in r["gpu_windows"]:
            all_windows.append((float(w[0]), float(w[1]), int(r["wid"])))
    all_windows.sort(key=lambda x: x[0])
    gpu_overlaps = 0
    for i in range(len(all_windows) - 1):
        if all_windows[i][1] > all_windows[i + 1][0] + 1e-6:
            gpu_overlaps += 1

    total_cpu_used = sum(r["cpu_threads"] for r in results)
    ceiling = results[0]["desktop_cpu_ceiling"]
    all_saw_3 = all(r["active_peers"] == 3 for r in results)
    all_exact = all(r["cpu_exact"] and r["gpu_exact_all"] for r in results)

    # Confirm all leases cleaned up after all 3 exited!
    rem_leases = json.loads(reg.read_text(encoding="ascii"))["leases"] if reg.is_file() else {}
    passed = bool(
        all_saw_3
        and total_cpu_used <= ceiling
        and all_exact
        and gpu_overlaps == 0
        and len(rem_leases) == 0
    )
    return {
        "passed": passed,
        "wall_sec": wall_s,
        "all_saw_3_peers": all_saw_3,
        "sum_cpu_threads": total_cpu_used,
        "desktop_cpu_ceiling": ceiling,
        "all_cpu_and_gpu_zero_bit_exact": all_exact,
        "gpu_turn_intervals_checked": len(all_windows),
        "gpu_turn_overlaps": gpu_overlaps,
        "remaining_leases_after_exit": len(rem_leases),
        "workers": [
            {
                "wid": r["wid"],
                "peers": r["active_peers"],
                "cpu_threads": r["cpu_threads"],
                "vram_mib": r["granted_vram_mib"],
                "cpu_ms": r["cpu_ms"],
                "gpu_kernel_ms": r["gpu_kernel_ms"],
            }
            for r in results
        ],
    }


def _run_g3_edge_cases_cli_and_hygiene() -> Dict[str, Any]:
    # 1. Heavy external CPU load trimming
    gpu_ok = {"available": True, "name": "RTX 3060", "free_mib": 10000, "total_mib": 12000}
    cfg_calm, meta_calm = rg4.compute_auto_fair_share(active_peers=1, ncpu=24, host_load_1m=3.0, gpu_probe=gpu_ok)
    cfg_busy, meta_busy = rg4.compute_auto_fair_share(active_peers=1, ncpu=24, host_load_1m=22.0, gpu_probe=gpu_ok)
    ext_load_ok = bool(
        cfg_calm.cpu_threads == 18
        and cfg_busy.cpu_threads < cfg_calm.cpu_threads
        and cfg_busy.cpu_threads >= 6
        and meta_busy["external_load_trimmed_threads"] > 0
    )

    # 2. Tight VRAM fallback (free <= reserve + 64 MiB -> GPU disabled, CPU OpenMP stays active)
    gpu_tight = {"available": True, "name": "RTX 3060", "free_mib": 1600, "total_mib": 12000}
    cfg_tight, _ = rg4.compute_auto_fair_share(active_peers=2, ncpu=24, host_load_1m=2.0, gpu_probe=gpu_tight)
    tight_vram_ok = bool((not cfg_tight.gpu_enabled) and cfg_tight.cpu_threads == 9)

    # 3. CPU-only host (Phenom) fallback
    gpu_none = {"available": False, "name": "cpu_only_host", "free_mib": 0, "total_mib": 0}
    cfg_phenom, _ = rg4.compute_auto_fair_share(active_peers=2, ncpu=4, host_load_1m=1.0, gpu_probe=gpu_none)
    cpu_only_ok = bool((not cfg_phenom.gpu_enabled) and cfg_phenom.cpu_threads == 1)

    # 4. Default CLI (`--status` defaults to `--gear auto`!) + live cycle (`--gear auto --cycles 1 --skip-frontiers`)
    cli_st = subprocess.run(
        [sys.executable, "-B", "-O", "-W", "error", str(V4_DIR / "python" / "catos_v4_engine.py"), "--status"],
        stdin=subprocess.DEVNULL, capture_output=True, text=True, check=False,
    )
    st_json = json.loads(cli_st.stdout) if cli_st.returncode == 0 else {}
    cli_auto_status_ok = bool(
        cli_st.returncode == 0
        and st_json.get("status", {}).get("governor_mode") == "auto"
        and st_json.get("status", {}).get("catos_version") == "4.4"
        and st_json.get("status", {}).get("gear_status", {}).get("fair_share", {}).get("active_peers", 0) >= 1
    )

    cli_cyc = subprocess.run(
        [
            sys.executable, "-B", "-O", "-W", "error",
            str(V4_DIR / "python" / "catos_v4_engine.py"),
            "--gear", "auto", "--cycles", "1", "--skip-frontiers",
            "--drive", str(TMP_DIR / "auto_cycle.holo"),
        ],
        stdin=subprocess.DEVNULL, capture_output=True, text=True, check=False,
    )
    cyc_json = json.loads(cli_cyc.stdout) if cli_cyc.returncode == 0 else {}
    cli_auto_cycle_ok = bool(
        cli_cyc.returncode == 0
        and len(cyc_json.get("cycles", [])) == 1
        and cyc_json["cycles"][0].get("passed") is True
        and cyc_json["cycles"][0].get("gear") == "auto"
    )

    # 5. Manual overrides still work (`eco` = 0% GPU)
    eco_info = rg4.apply_gear("eco")
    eco_ok = bool((not eco_info["gpu_active"]) and eco_info["granted_vram_mib"] == 0 and eco_info["gear"]["cpu_threads"] <= 4)

    # 6. Pure 7-bit ASCII, py_compile, & pinned catos_v34_pairs.json SHA-256
    files = [
        V4_DIR / "python" / "resource_gears_v4.py",
        V4_DIR / "python" / "catalytic_ram_v4.py",
        V4_DIR / "python" / "catos_v4_engine.py",
        V4_DIR / "tests" / "test_v45_fair_share_auto.py",
    ]
    non_ascii = 0
    for f in files:
        non_ascii += sum(1 for b in f.read_bytes() if b >= 128)
        py_compile.compile(str(f), doraise=True)
    v34_sha_ok = hashlib.sha256(V34_PAIRS.read_bytes()).hexdigest() == V34_EXPECTED_SHA

    passed = bool(
        ext_load_ok
        and tight_vram_ok
        and cpu_only_ok
        and cli_auto_status_ok
        and cli_auto_cycle_ok
        and eco_ok
        and non_ascii == 0
        and v34_sha_ok
    )
    return {
        "passed": passed,
        "external_load_trim_ok": ext_load_ok,
        "calm_vs_busy_cpu": [cfg_calm.cpu_threads, cfg_busy.cpu_threads],
        "tight_vram_cpu_fallback_ok": tight_vram_ok,
        "cpu_only_phenom_fallback_ok": cpu_only_ok,
        "cli_auto_status_ok": cli_auto_status_ok,
        "cli_auto_cycle_ok": cli_auto_cycle_ok,
        "manual_eco_override_ok": eco_ok,
        "non_ascii_total": non_ascii,
        "v34_pairs_sha_exact": v34_sha_ok,
    }


def main() -> int:
    t0 = time.perf_counter()
    if TMP_DIR.exists():
        shutil.rmtree(TMP_DIR)
    TMP_DIR.mkdir(parents=True, exist_ok=True)

    print("[V45-G0] Testing live multi-process 1 -> 2 -> 3 -> 1 fair-share scaling...", flush=True)
    g0 = _run_g0_dynamic_1_2_3_1()
    print(f"  -> G0 passed={g0['passed']} (cpu={g0['cpu_threads_1_2_3_back']}, vram={g0['vram_mib_1_2_3_back']})", flush=True)

    print("[V45-G1] Testing SIGKILL (kill -9) crashed-peer auto-recovery...", flush=True)
    g1 = _run_g1_sigkill_recovery()
    print(f"  -> G1 passed={g1['passed']} (peers={g1['peers_solo_victim_after_sigkill']}, cpu={g1['cpu_solo_victim_after_sigkill']})", flush=True)

    print("[V45-G2] Testing 3 concurrent OS processes on 16 MiB CPU OpenMP + 64 MiB RTX 3060 GPU turn lock...", flush=True)
    g2 = _run_g2_3proc_concurrent_gpu_and_cpu()
    print(
        f"  -> G2 passed={g2['passed']} (sum_cpu={g2['sum_cpu_threads']}/{g2['desktop_cpu_ceiling']}, "
        f"exact={g2['all_cpu_and_gpu_zero_bit_exact']}, gpu_overlaps={g2['gpu_turn_overlaps']}/{g2['gpu_turn_intervals_checked']})",
        flush=True,
    )

    print("[V45-G3] Testing external-load trim, tight-VRAM fallback, CLI --gear auto, & hygiene...", flush=True)
    g3 = _run_g3_edge_cases_cli_and_hygiene()
    print(
        f"  -> G3 passed={g3['passed']} (ext_load={g3['calm_vs_busy_cpu']}, tight_vram={g3['tight_vram_cpu_fallback_ok']}, "
        f"cli_auto={g3['cli_auto_status_ok'] and g3['cli_auto_cycle_ok']}, ascii={g3['non_ascii_total'] == 0})",
        flush=True,
    )

    all_passed = bool(g0["passed"] and g1["passed"] and g2["passed"] and g3["passed"])
    report = {
        "V45_G0_dynamic_1_2_3_1": g0,
        "V45_G1_sigkill_recovery": g1,
        "V45_G2_3proc_concurrent_gpu_cpu": g2,
        "V45_G3_edge_cases_cli_hygiene": g3,
        "total_elapsed_sec": round(time.perf_counter() - t0, 2),
        "all_passed": all_passed,
    }
    out_json = TMP_DIR / "catos_v45_report.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="ascii")
    print(json.dumps({
        "V45_G0": g0["passed"],
        "V45_G1": g1["passed"],
        "V45_G2": g2["passed"],
        "V45_G3": g3["passed"],
        "total_elapsed_sec": report["total_elapsed_sec"],
        "report_json": str(out_json),
    }, indent=2))
    print(f"CATOS_V45_FAIR_SHARE_AUTO_PASSED={'YES' if all_passed else 'NO'}")
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
