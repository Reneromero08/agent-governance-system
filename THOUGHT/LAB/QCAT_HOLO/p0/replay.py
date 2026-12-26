"""Replay the five frozen QCH components and cross-check their shared fixtures."""

import json
from pathlib import Path
import subprocess
import sys


HERE = Path(__file__).resolve().parent
STAGES = ("geometry", "history", "observer", "runtime", "accounting")


def load(stage, kind="receipt"):
    return json.loads((HERE / f"{stage}_{kind}.json").read_bytes())


def reconcile():
    main = load("accounting")
    observer, runtime, history = load("observer"), load("runtime"), load("history")
    assert main["regression"] == history["regression"]
    assert len(main["wall"]) == 8
    total = 0
    for m, o, r, h in zip(main["wall"], observer["wall"], runtime["wall"],
                          history["core_cases"], strict=True):
        assert m["width"] == o["width"] == r["width"] == h["width"]
        assert m["horizon"] == o["horizon"] == r["horizon"] == h["steps"]
        assert o["answer"] == r["both"] == m["both"]["answer"]
        assert m["low"]["answer"] == [o["answer"][0]]
        expected = {k: h[k] for k in m["both"]["mass"]}
        assert m["both"]["mass"] == expected == m["low"]["mass"]
        for service in ("both", "low"):
            work = m[service]["service"]
            assert work["selected_probes"] == o["probes"][2 if service == "both" else 0]
            assert work["edge_writes"] == work["corners"] == 4*work["terms"]
            assert work["offers"] >= h["proposal"]["offers"]
            assert work["packed_reads"] == h["verifier"]["packed_reads"]
            total += m[service]["blocks"]
        # Scoring changes only the probability product slots.
        for key in set(r["service"]) | set(m["both"]["service"]):
            if key not in ("mass_peak_bits", "mass_product_slots"):
                assert r["service"].get(key) == m["both"]["service"].get(key), key
    assert set(load("accounting", "host")["workers"]) == {
        "packed_low", "packed_both", "byte_low", "byte_both",
        "projected_low", "projected_both", "lookup_low", "lookup_both",
        "active_low", "active_both", "scored_both"}
    for group in main["fresh"]:
        for item in group["cases"]:
            total += item["low"]["blocks"] + item["both"]["blocks"]
    assert total == 13256
    print(f"Agreed across all stages. {total} integrated block checks on coupled and held-out inputs.")


def main():
    if not __debug__ or sys.argv[1:] not in ([], ["--receipts"]):
        raise SystemExit("use python3 -B replay.py [--receipts]")
    quick = sys.argv[1:] == ["--receipts"]
    for stage in STAGES:
        commands = [("cost_" + stage, "--check")]
        if not quick:
            commands.insert(0, ("check_" + stage, "--check"))
            if stage == "geometry":
                commands.append(("audit_geometry",))
        for name, *args in commands:
            print(f"Running {name}", flush=True)
            subprocess.run([sys.executable, "-B", "-W", "error",
                            str(HERE / f"{name}.py"), *args], check=True)
    reconcile()


if __name__ == "__main__":
    main()
