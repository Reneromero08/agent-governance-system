#!/usr/bin/env python3
"""
run_t0_benchmark.py

Stage N10 Track T0 -- Head-to-Head Calibration Harness:
  Unmodified GEN5_UNIFIED (./gen5_cli) vs Real Kissat 4.0.4 (/tmp/opencode/kissat-build/build/kissat)
  on 50 blind, deterministic SAT Competition 2024 Main Track instances.

Strict protocol:
  - Wall-clock timeout: 300.0s per instance per solver (configurable via --timeout)
  - Strict concurrency cap: <= 4 simultaneous single-threaded solver processes total
  - Per-worker RLIMIT_AS: 6 GiB (prevents OOM runaway; recorded honestly as CRASH/OOM if triggered)
  - Exact per-process wait4 rusage (max_rss_kb, user_sec, sys_sec, signal/exit status)
  - Incremental JSONL checkpointing (resumable if interrupted)
  - Zero witness cheating: raw stdout saved to logs/runs/ and verified independently by verify_t0.py
"""

import argparse
import concurrent.futures
import json
import os
import resource
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
MANIFEST_PATH = BASE_DIR / "manifest_satcomp50.json"
LOGS_DIR = BASE_DIR / "logs"
RUNS_DIR = LOGS_DIR / "runs"
STREAM_PATH = LOGS_DIR / "t0_results_stream.jsonl"
RAW_RESULTS_PATH = LOGS_DIR / "t0_raw_results.json"

_KISSAT_PRIMARY = "/tmp/opencode/kissat-build/build/kissat"
_KISSAT_LOCAL = str(LOGS_DIR / "kissat-4.0.4" / "build" / "kissat")
KISSAT_BIN = _KISSAT_PRIMARY if os.path.exists(_KISSAT_PRIMARY) else _KISSAT_LOCAL
GEN5_BIN = str(BASE_DIR / "gen5_cli")

MAX_MEM_BYTES = 6 * 1024 * 1024 * 1024  # 6 GiB per worker (4 workers <= 24 GiB < 30 GiB RAM)
WRITE_LOCK = threading.Lock()


def parse_solver_output(stdout_path: Path):
    """Extract DIMACS status line and any solver c-comment diagnostics."""
    status = "UNKNOWN"
    gen5_meta = {}
    has_v_line = False
    try:
        with open(stdout_path, "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                if line.startswith("s "):
                    tok = line[2:].strip().split()[0] if line[2:].strip() else "UNKNOWN"
                    if tok in ("SATISFIABLE", "UNSATISFIABLE", "UNKNOWN"):
                        status = tok
                elif line.startswith("v "):
                    has_v_line = True
                elif line.startswith("c struct ") or line.startswith("c solve_sec=") or line.startswith("c cnf "):
                    for part in line[2:].strip().split():
                        if "=" in part:
                            k, v = part.split("=", 1)
                            gen5_meta[k] = v
    except OSError:
        pass
    return status, has_v_line, gen5_meta


def run_single(entry: dict, solver: str, timeout_sec: float, grace_sec: float = 8.0) -> dict:
    cnf_path = BASE_DIR / entry["local_cnf"]
    inst_id = entry["id"]
    stdout_path = RUNS_DIR / f"{inst_id}__{solver}.stdout"
    stderr_path = RUNS_DIR / f"{inst_id}__{solver}.stderr"

    if solver == "kissat":
        inner_cmd = [KISSAT_BIN, f"--time={int(round(timeout_sec))}", str(cnf_path)]
    elif solver == "gen5":
        inner_cmd = [GEN5_BIN, "--time", f"{timeout_sec:.3f}", str(cnf_path)]
    else:
        raise ValueError(f"Unknown solver: {solver}")

    cmd = ["/usr/bin/prlimit", f"--as={MAX_MEM_BYTES}", "--"] + inner_cmd

    t0 = time.monotonic()
    timed_out_hard = False

    with open(stdout_path, "wb") as fout, open(stderr_path, "wb") as ferr:
        proc = subprocess.Popen(
            cmd,
            stdout=fout,
            stderr=ferr,
            start_new_session=True,
            close_fds=True,
        )
        pgid = proc.pid
        killed_event = threading.Event()

        def _watchdog():
            nonlocal timed_out_hard
            # Wait up to timeout_sec + grace_sec before sending SIGTERM
            if not killed_event.wait(timeout_sec + grace_sec):
                timed_out_hard = True
                try:
                    os.killpg(pgid, signal.SIGTERM)
                except ProcessLookupError:
                    return
                if not killed_event.wait(4.0):
                    try:
                        os.killpg(pgid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass

        wd = threading.Thread(target=_watchdog, daemon=True)
        wd.start()

        # Reap exact child via os.wait4 to collect exact rusage (maxrss, utime, stime)
        _, wait_status, rusage = os.wait4(proc.pid, 0)
        wall_sec = time.monotonic() - t0
        killed_event.set()
        wd.join(timeout=1.0)
        # Prevent subprocess.Popen.__del__ warnings by syncing returncode
        if os.WIFEXITED(wait_status):
            exit_code = os.WEXITSTATUS(wait_status)
            term_sig = 0
            proc.returncode = exit_code
        elif os.WIFSIGNALED(wait_status):
            term_sig = os.WTERMSIG(wait_status)
            exit_code = -term_sig
            proc.returncode = exit_code
        else:
            exit_code = -999
            term_sig = 0
            proc.returncode = exit_code

    raw_status, has_v_line, diag_meta = parse_solver_output(stdout_path)
    stderr_tail = ""
    try:
        err_bytes = stderr_path.read_bytes()
        if err_bytes:
            stderr_tail = err_bytes[-1000:].decode("utf-8", errors="replace").strip()
    except OSError:
        pass

    max_rss_kb = int(rusage.ru_maxrss)
    user_sec = float(rusage.ru_utime)
    sys_sec = float(rusage.ru_stime)

    # Classify outcome strictly & honestly
    failure_mode = None
    outcome = "TIMEOUT"
    if timed_out_hard:
        outcome = "TIMEOUT"
        failure_mode = "hard_wall_kill_stuck"
    elif term_sig != 0:
        sig_name = signal.Signals(term_sig).name if term_sig in signal.Signals._value2member_map_ else f"SIG{term_sig}"
        outcome = "CRASH"
        # Detect likely OOM when RSS nears limit or stderr reports alloc failure
        if max_rss_kb >= int(MAX_MEM_BYTES * 0.85 / 1024) or "alloc" in stderr_tail.lower() or "out of memory" in stderr_tail.lower():
            failure_mode = f"OOM_{sig_name}"
        else:
            failure_mode = f"SIGNAL_{sig_name}"
    elif raw_status in ("SATISFIABLE", "UNSATISFIABLE") and wall_sec <= timeout_sec:
        outcome = "SAT" if raw_status == "SATISFIABLE" else "UNSAT"
    elif raw_status in ("SATISFIABLE", "UNSATISFIABLE") and wall_sec > timeout_sec:
        # Strict 300.0s wall-clock cutoff!
        outcome = "TIMEOUT"
        failure_mode = f"over_timeout_{raw_status.lower()}_at_{wall_sec:.2f}s"
    elif exit_code not in (0, 10, 20):
        outcome = "CRASH"
        if "alloc" in stderr_tail.lower() or "oom" in stderr_tail.lower() or "memory" in stderr_tail.lower():
            failure_mode = f"OOM_EXIT_{exit_code}"
        else:
            failure_mode = f"ERROR_EXIT_{exit_code}"
    else:
        outcome = "TIMEOUT"
        if wall_sec < timeout_sec * 0.90:
            failure_mode = f"early_unknown_exit_{exit_code}"

    solved = outcome in ("SAT", "UNSAT")
    par2 = wall_sec if solved else (2.0 * timeout_sec)

    rec = {
        "index": entry["index"],
        "id": inst_id,
        "gbd_hash": entry["gbd_hash"],
        "family": entry["family"],
        "vars": entry["gbd_vars"],
        "clauses": entry["gbd_clauses"],
        "cnf_bytes": entry["cnf_bytes"],
        "gbd_recorded_result": entry.get("gbd_recorded_result", "unknown"),
        "solver": solver,
        "timeout_sec": timeout_sec,
        "outcome": outcome,
        "raw_status": raw_status,
        "solved": solved,
        "wall_sec": round(wall_sec, 6),
        "user_sec": round(user_sec, 6),
        "sys_sec": round(sys_sec, 6),
        "par2_sec": round(par2, 6),
        "max_rss_kb": max_rss_kb,
        "exit_code": exit_code,
        "term_sig": term_sig,
        "has_v_line": has_v_line,
        "failure_mode": failure_mode,
        "stderr_tail": stderr_tail[:400],
        "diag_meta": diag_meta,
        "stdout_file": str(stdout_path.relative_to(BASE_DIR)),
        "stderr_file": str(stderr_path.relative_to(BASE_DIR)),
    }
    return rec


def load_completed(stream_path: Path, timeout_sec: float):
    done = {}
    if not stream_path.exists():
        return done
    with open(stream_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
                if abs(float(r.get("timeout_sec", -1)) - timeout_sec) < 1e-6:
                    done[(r["id"], r["solver"])] = r
            except json.JSONDecodeError:
                pass
    return done


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--timeout", type=float, default=300.0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0, help="If >0, run only first N instances (for smoke test)")
    ap.add_argument("--fresh", action="store_true", help="Ignore prior checkpoint stream")
    args = ap.parse_args()

    if args.workers > 4 or args.workers < 1:
        raise ValueError(f"Concurrency strictly capped to 1..4 (got {args.workers})")

    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
        manifest = json.load(f)
    instances = manifest["instances"]
    if args.limit > 0:
        instances = instances[: args.limit]

    if args.fresh and STREAM_PATH.exists():
        STREAM_PATH.unlink()

    completed = load_completed(STREAM_PATH, args.timeout)
    jobs = []
    for entry in instances:
        for solver in ("kissat", "gen5"):
            if (entry["id"], solver) not in completed:
                jobs.append((entry, solver))

    total_jobs = len(instances) * 2
    print(
        f"[T0-BENCH] timeout={args.timeout:.1f}s workers={args.workers} "
        f"instances={len(instances)} total_jobs={total_jobs} "
        f"resumed={len(completed)} remaining={len(jobs)}",
        flush=True,
    )

    t_start = time.monotonic()
    done_cnt = len(completed)
    kissat_solved = sum(1 for (i, s), r in completed.items() if s == "kissat" and r["solved"])
    gen5_solved = sum(1 for (i, s), r in completed.items() if s == "gen5" and r["solved"])

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        fut_to_job = {
            ex.submit(run_single, entry, solver, args.timeout): (entry, solver)
            for entry, solver in jobs
        }
        for fut in concurrent.futures.as_completed(fut_to_job):
            rec = fut.result()
            with WRITE_LOCK:
                with open(STREAM_PATH, "a", encoding="utf-8") as sf:
                    sf.write(json.dumps(rec) + "\n")
                    sf.flush()
                completed[(rec["id"], rec["solver"])] = rec
                done_cnt += 1
                if rec["solver"] == "kissat" and rec["solved"]:
                    kissat_solved += 1
                elif rec["solver"] == "gen5" and rec["solved"]:
                    gen5_solved += 1
                fm = f" fail={rec['failure_mode']}" if rec["failure_mode"] else ""
                print(
                    f"  [{done_cnt:03d}/{total_jobs:03d}] {rec['id']} {rec['solver']:6s} "
                    f"-> {rec['outcome']:7s} t={rec['wall_sec']:7.2f}s "
                    f"rss={rec['max_rss_kb']/1024:6.1f}MB fam={rec['family']}{fm} "
                    f"| score K={kissat_solved} G={gen5_solved}",
                    flush=True,
                )

    # Emit consolidated ordered JSON
    ordered = []
    for entry in instances:
        for solver in ("kissat", "gen5"):
            ordered.append(completed[(entry["id"], solver)])

    payload = {
        "timeout_sec": args.timeout,
        "workers": args.workers,
        "mem_limit_bytes": MAX_MEM_BYTES,
        "kissat_bin": KISSAT_BIN,
        "gen5_bin": GEN5_BIN,
        "elapsed_wall_sec": round(time.monotonic() - t_start, 3),
        "n_instances": len(instances),
        "runs": ordered,
    }
    with open(RAW_RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(
        f"[T0-BENCH] Finished {total_jobs} runs in {time.monotonic() - t_start:.1f}s | "
        f"Kissat solved={kissat_solved}/{len(instances)}, GEN5 solved={gen5_solved}/{len(instances)}",
        flush=True,
    )


if __name__ == "__main__":
    main()
