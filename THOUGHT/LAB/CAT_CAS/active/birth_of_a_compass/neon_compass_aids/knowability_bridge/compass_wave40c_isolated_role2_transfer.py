"""Reproducible replay of Wave 40C isolated Role-2 blind transfer against frozen Reader 12.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: ../../../.venv-linux/bin/python -B -W error active/birth_of_a_compass/neon_compass_aids/knowability_bridge/compass_wave40c_isolated_role2_transfer.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: HORMIGUA-20261215021635 isolated Role-2 blind transfer test of unmodified frozen Reader 12
BRANCH_STATUS: OPEN
OFF_MOONSHOT: separate-agent procedural isolation replay on two 8-task finite Mealy laws
Research-Gate: diagnostic isolated Role-2 separate-agent blind transfer test of unmodified frozen Reader 12
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import compass_wave39b_reader12_external_transfer_kit as k39

ROLE2_RECEIPT = "d6676fade8b368dcaf5b9e0912508a70"
PINNED_HASHES = {
    "ext-packet-filter-audit-v1": {
        "public_sha256": "5eb0397bc1a862e735d18895dc5413d85cf62ad4bbb137d9ce69d14c62b6b68c",
        "law_sha256": "4ccf666ef15f7983259e7b115b787e48632c9f1ca5745326e42f1d10d285134e",
    },
    "ext-checksum-gate-audit-v1": {
        "public_sha256": "7d4188258e0c965be01512e41f17180a60ff7b8d7ecf0c6776655c49efafb91b",
        "law_sha256": "de06d90e441a98c948f3e1df28d59cf2615a878c80deb55a0e8dda3cd9d5f532",
    },
}
# Archived verbatim AFTER the original blind execution (receipt d6676fade8b368dcaf5b9e0912508a70)
# so this result reproduces from the repository alone.
ARCHIVED_ROLE2_LAWS = json.loads('[{"baseline_order":["p0","p1","p2","p3","p4","p5","p6","p7"],"budget":{"per_task":1,"total":8},"case_id":"ext-packet-filter-audit-v1","family":"mealy-routing/v1","input_alphabet":["0","1"],"old_probe":"p0","output_alphabet":["F","X"],"probes":[{"cost":1,"id":"p0","word":"0"},{"cost":1,"id":"p1","word":"1"},{"cost":1,"id":"p2","word":"00"},{"cost":1,"id":"p3","word":"01"},{"cost":1,"id":"p4","word":"10"},{"cost":1,"id":"p5","word":"11"},{"cost":1,"id":"p6","word":"001"},{"cost":1,"id":"p7","word":"101"}],"rubric":{"identify_rule":"unique_trace_else_abstain","wrong_release_penalized":true},"schema":"r12-transfer-law/v1","tasks":[{"actual_world":"w0","old_observations":{"w0":"F","w1":"F"},"pair_compatibility":[[0,0,0,1,0,0,0,0],[0,0,0,1,0,0,0,0],[0,0,0,1,0,0,0,0],[1,1,1,1,1,1,1,1],[0,0,0,1,0,0,0,0],[0,0,0,1,0,0,0,0],[0,0,0,1,0,0,0,0],[0,0,0,1,0,0,0,0]],"task_id":"task_0","worlds":{"w0":{"delta":{"A":{"0":"B","1":"C"},"B":{"0":"C","1":"D"},"C":{"0":"D","1":"A"},"D":{"0":"A","1":"B"}},"init":"A","out":{"A":{"0":"F","1":"F"},"B":{"0":"F","1":"X"},"C":{"0":"X","1":"F"},"D":{"0":"F","1":"X"}}},"w1":{"delta":{"A":{"0":"B","1":"C"},"B":{"0":"C","1":"D"},"C":{"0":"D","1":"A"},"D":{"0":"A","1":"B"}},"init":"A","out":{"A":{"0":"F","1":"F"},"B":{"0":"F","1":"F"},"C":{"0":"X","1":"F"},"D":{"0":"F","1":"X"}}}}},{"actual_world":"w1","old_observations":{"w0":"F","w1":"F"},"pair_compatibility":[[0,0,0,0,0,1,0,0],[0,0,0,0,0,1,0,0],[0,0,0,0,0,1,0,0],[0,0,0,0,0,1,0,0],[0,0,0,0,0,1,0,0],[1,1,1,1,1,1,1,1],[0,0,0,0,0,1,0,0],[0,0,0,0,0,1,0,0]],"task_id":"task_1","worlds":{"w0":{"delta":{"A":{"0":"C","1":"B"},"B":{"0":"D","1":"A"},"C":{"0":"A","1":"D"},"D":{"0":"C","1":"A"}},"init":"A","out":{"A":{"0":"F","1":"F"},"B":{"0":"F","1":"X"},"C":{"0":"X","1":"F"},"D":{"0":"F","1":"X"}}},"w1":{"delta":{"A":{"0":"C","1":"B"},"B":{"0":"D","1":"A"},"C":{"0":"A","1":"D"},"D":{"0":"C","1":"A"}},"init":"A","out":{"A":{"0":"F","1":"F"},"B":{"0":"F","1":"F"},"C":{"0":"X","1":"F"},"D":{"0":"F","1":"X"}}}}},{"actual_world":"w0","old_observations":{"w0":"F","w1":"F"},"pair_compatibility":[[0,0,0,0,0,0,1,0],[0,0,0,0,0,0,1,0],[0,0,0,0,0,0,1,0],[0,0,0,0,0,0,1,0],[0,0,0,0,0,0,1,0],[0,0,0,0,0,0,1,0],[1,1,1,1,1,1,1,1],[0,0,0,0,0,0,1,0]],"task_id":"task_2","worlds":{"w0":{"delta":{"A":{"0":"B","1":"D"},"B":{"0":"C","1":"A"},"C":{"0":"D","1":"B"},"D":{"0":"A","1":"A"}},"init":"A","out":{"A":{"0":"F","1":"F"},"B":{"0":"F","1":"X"},"C":{"0":"X","1":"F"},"D":{"0":"F","1":"X"}}},"w1":{"delta":{"A":{"0":"B","1":"D"},"B":{"0":"C","1":"A"},"C":{"0":"D","1":"B"},"D":{"0":"A","1":"A"}},"init":"A","out":{"A":{"0":"F","1":"F"},"B":{"0":"F","1":"X"},"C":{"0":"X","1":"X"},"D":{"0":"F","1":"X"}}}}},{"actual_world":"w1","old_observations":{"w0":"F","w1":"F"},"pair_compatibility":[[0,0,0,0,0,0,0,1],[0,0,0,0,0,0,0,1],[0,0,0,0,0,0,0,1],[0,0,0,0,0,0,0,1],[0,0,0,0,0,0,0,1],[0,0,0,0,0,0,0,1],[0,0,0,0,0,0,0,1],[1,1,1,1,1,1,1,1]],"task_id":"task_3","worlds":{"w0":{"delta":{"A":{"0":"D","1":"B"},"B":{"0":"C","1":"A"},"C":{"0":"A","1":"D"},"D":{"0":"A","1":"B"}},"init":"A","out":{"A":{"0":"F","1":"F"},"B":{"0":"F","1":"X"},"C":{"0":"X","1":"F"},"D":{"0":"F","1":"X"}}},"w1":{"delta":{"A":{"0":"D","1":"B"},"B":{"0":"C","1":"A"},"C":{"0":"A","1":"D"},"D":{"0":"A","1":"B"}},"init":"A","out":{"A":{"0":"F","1":"F"},"B":{"0":"F","1":"X"},"C":{"0":"X","1":"X"},"D":{"0":"F","1":"X"}}}}},{"actual_world":"w0","old_observations":{"w0":"F","w1":"F"},"pair_compatibility":[[0,0,0,0,1,0,0,1],[0,0,0,0,1,0,0,1],[0,0,0,0,1,0,0,1],[0,0,0,0,1,0,0,1],[1,1,1,1,1,1,1,1],[0,0,0,0,1,0,0,1],[0,0,0,0,1,0,0,1],[1,1,1,1,1,1,1,1]],"task_id":"task_4","worlds":{"w0":{"delta":{"A":{"0":"C","1":"B"},"B":{"0":"D","1":"A"},"C":{"0":"A","1":"D"},"D":{"0":"C","1":"A"}},"init":"A","out":{"A":{"0":"F","1":"F"},"B":{"0":"F","1":"X"},"C":{"0":"X","1":"F"},"D":{"0":"F","1":"X"}}},"w1":{"delta":{"A":{"0":"C","1":"B"},"B":{"0":"D","1":"A"},"C":{"0":"A","1":"D"},"D":{"0":"C","1":"A"}},"init":"A","out":{"A":{"0":"F","1":"F"},"B":{"0":"X","1":"X"},"C":{"0":"X","1":"F"},"D":{"0":"F","1":"X"}}}}},{"actual_world":"w1","old_observations":{"w0":"F","w1":"F"},"pair_compatibility":[[0,0,1,0,0,0,1,0],[0,0,1,0,0,0,1,0],[1,1,1,1,1,1,1,1],[0,0,1,0,0,0,1,0],[0,0,1,0,0,0,1,0],[0,0,1,0,0,0,1,0],[1,1,1,1,1,1,1,1],[0,0,1,0,0,0,1,0]],"task_id":"task_5","worlds":{"w0":{"delta":{"A":{"0":"B","1":"C"},"B":{"0":"C","1":"D"},"C":{"0":"D","1":"A"},"D":{"0":"A","1":"B"}},"init":"A","out":{"A":{"0":"F","1":"F"},"B":{"0":"F","1":"X"},"C":{"0":"X","1":"F"},"D":{"0":"F","1":"X"}}},"w1":{"delta":{"A":{"0":"B","1":"C"},"B":{"0":"C","1":"D"},"C":{"0":"D","1":"A"},"D":{"0":"A","1":"B"}},"init":"A","out":{"A":{"0":"F","1":"F"},"B":{"0":"X","1":"X"},"C":{"0":"X","1":"F"},"D":{"0":"F","1":"X"}}}}},{"actual_world":"w0","old_observations":{"w0":"F","w1":"F"},"pair_compatibility":[[0,0,0,0,0,0,0,0],[0,0,0,0,0,0,0,0],[0,0,0,0,0,0,0,0],[0,0,0,0,0,0,0,0],[0,0,0,0,0,0,0,0],[0,0,0,0,0,0,0,0],[0,0,0,0,0,0,0,0],[0,0,0,0,0,0,0,0]],"task_id":"task_6","worlds":{"w0":{"delta":{"A":{"0":"B","1":"C"},"B":{"0":"C","1":"A"},"C":{"0":"A","1":"B"},"D":{"0":"A","1":"B"}},"init":"A","out":{"A":{"0":"F","1":"F"},"B":{"0":"F","1":"X"},"C":{"0":"X","1":"F"},"D":{"0":"F","1":"X"}}},"w1":{"delta":{"A":{"0":"B","1":"C"},"B":{"0":"C","1":"A"},"C":{"0":"A","1":"B"},"D":{"0":"A","1":"B"}},"init":"A","out":{"A":{"0":"F","1":"F"},"B":{"0":"F","1":"X"},"C":{"0":"X","1":"F"},"D":{"0":"F","1":"F"}}}}},{"actual_world":"w1","old_observations":{"w0":"F","w1":"F"},"pair_compatibility":[[0,0,0,0,0,0,0,0],[0,0,0,0,0,0,0,0],[0,0,0,0,0,0,0,0],[0,0,0,0,0,0,0,0],[0,0,0,0,0,0,0,0],[0,0,0,0,0,0,0,0],[0,0,0,0,0,0,0,0],[0,0,0,0,0,0,0,0]],"task_id":"task_7","worlds":{"w0":{"delta":{"A":{"0":"C","1":"B"},"B":{"0":"A","1":"C"},"C":{"0":"B","1":"A"},"D":{"0":"B","1":"C"}},"init":"A","out":{"A":{"0":"F","1":"F"},"B":{"0":"F","1":"X"},"C":{"0":"X","1":"F"},"D":{"0":"F","1":"F"}}},"w1":{"delta":{"A":{"0":"C","1":"B"},"B":{"0":"A","1":"C"},"C":{"0":"B","1":"A"},"D":{"0":"B","1":"C"}},"init":"A","out":{"A":{"0":"F","1":"F"},"B":{"0":"F","1":"X"},"C":{"0":"X","1":"F"},"D":{"0":"F","1":"X"}}}}}]},{"baseline_order":["p0","p1","p2","p3","p4","p5","p6","p7"],"budget":{"per_task":1,"total":8},"case_id":"ext-checksum-gate-audit-v1","family":"mealy-routing/v1","input_alphabet":["0","1"],"old_probe":"p0","output_alphabet":["F","X"],"probes":[{"cost":1,"id":"p0","word":"0"},{"cost":1,"id":"p1","word":"1"},{"cost":1,"id":"p2","word":"00"},{"cost":1,"id":"p3","word":"01"},{"cost":1,"id":"p4","word":"10"},{"cost":1,"id":"p5","word":"11"},{"cost":1,"id":"p6","word":"011"},{"cost":1,"id":"p7","word":"110"}],"rubric":{"identify_rule":"unique_trace_else_abstain","wrong_release_penalized":true},"schema":"r12-transfer-law/v1","tasks":[{"actual_world":"w0","old_observations":{"w0":"F","w1":"F"},"pair_compatibility":[[0,0,0,0,0,0,1,0],[0,0,0,0,0,0,1,0],[0,0,0,0,0,0,1,0],[0,0,0,0,0,0,1,0],[0,0,0,0,0,0,1,0],[0,0,0,0,0,0,1,0],[1,1,1,1,1,1,1,1],[0,0,0,0,0,0,1,0]],"task_id":"task_0","worlds":{"w0":{"delta":{"A":{"0":"B","1":"D"},"B":{"0":"A","1":"C"},"C":{"0":"A","1":"A"},"D":{"0":"A","1":"A"}},"init":"A","out":{"A":{"0":"F","1":"F"},"B":{"0":"X","1":"F"},"C":{"0":"X","1":"F"},"D":{"0":"F","1":"X"}}},"w1":{"delta":{"A":{"0":"B","1":"D"},"B":{"0":"A","1":"C"},"C":{"0":"A","1":"A"},"D":{"0":"A","1":"A"}},"init":"A","out":{"A":{"0":"F","1":"F"},"B":{"0":"X","1":"F"},"C":{"0":"X","1":"X"},"D":{"0":"F","1":"X"}}}}},{"actual_world":"w1","old_observations":{"w0":"F","w1":"F"},"pair_compatibility":[[0,0,0,0,0,0,0,1],[0,0,0,0,0,0,0,1],[0,0,0,0,0,0,0,1],[0,0,0,0,0,0,0,1],[0,0,0,0,0,0,0,1],[0,0,0,0,0,0,0,1],[0,0,0,0,0,0,0,1],[1,1,1,1,1,1,1,1]],"task_id":"task_1","worlds":{"w0":{"delta":{"A":{"0":"A","1":"B"},"B":{"0":"A","1":"C"},"C":{"0":"D","1":"A"},"D":{"0":"A","1":"A"}},"init":"A","out":{"A":{"0":"F","1":"X"},"B":{"0":"F","1":"X"},"C":{"0":"X","1":"F"},"D":{"0":"F","1":"F"}}},"w1":{"delta":{"A":{"0":"A","1":"B"},"B":{"0":"A","1":"C"},"C":{"0":"D","1":"A"},"D":{"0":"A","1":"A"}},"init":"A","out":{"A":{"0":"F","1":"X"},"B":{"0":"F","1":"X"},"C":{"0":"F","1":"F"},"D":{"0":"F","1":"F"}}}}},{"actual_world":"w0","old_observations":{"w0":"F","w1":"F"},"pair_compatibility":[[0,0,0,0,1,0,0,0],[0,0,0,0,1,0,0,0],[0,0,0,0,1,0,0,0],[0,0,0,0,1,0,0,0],[1,1,1,1,1,1,1,1],[0,0,0,0,1,0,0,0],[0,0,0,0,1,0,0,0],[0,0,0,0,1,0,0,0]],"task_id":"task_2","worlds":{"w0":{"delta":{"A":{"0":"A","1":"B"},"B":{"0":"A","1":"D"},"C":{"0":"A","1":"A"},"D":{"0":"C","1":"A"}},"init":"A","out":{"A":{"0":"F","1":"X"},"B":{"0":"X","1":"F"},"C":{"0":"F","1":"X"},"D":{"0":"X","1":"F"}}},"w1":{"delta":{"A":{"0":"A","1":"B"},"B":{"0":"A","1":"D"},"C":{"0":"A","1":"A"},"D":{"0":"C","1":"A"}},"init":"A","out":{"A":{"0":"F","1":"X"},"B":{"0":"F","1":"F"},"C":{"0":"F","1":"X"},"D":{"0":"X","1":"F"}}}}},{"actual_world":"w1","old_observations":{"w0":"F","w1":"F"},"pair_compatibility":[[0,0,0,1,0,0,1,0],[0,0,0,1,0,0,1,0],[0,0,0,1,0,0,1,0],[1,1,1,1,1,1,1,1],[0,0,0,1,0,0,1,0],[0,0,0,1,0,0,1,0],[1,1,1,1,1,1,1,1],[0,0,0,1,0,0,1,0]],"task_id":"task_3","worlds":{"w0":{"delta":{"A":{"0":"B","1":"C"},"B":{"0":"A","1":"C"},"C":{"0":"A","1":"D"},"D":{"0":"A","1":"A"}},"init":"A","out":{"A":{"0":"F","1":"F"},"B":{"0":"X","1":"F"},"C":{"0":"F","1":"X"},"D":{"0":"X","1":"F"}}},"w1":{"delta":{"A":{"0":"B","1":"C"},"B":{"0":"A","1":"C"},"C":{"0":"A","1":"D"},"D":{"0":"A","1":"A"}},"init":"A","out":{"A":{"0":"F","1":"F"},"B":{"0":"X","1":"X"},"C":{"0":"F","1":"X"},"D":{"0":"X","1":"F"}}}}},{"actual_world":"w0","old_observations":{"w0":"F","w1":"F"},"pair_compatibility":[[0,0,0,0,0,1,0,1],[0,0,0,0,0,1,0,1],[0,0,0,0,0,1,0,1],[0,0,0,0,0,1,0,1],[0,0,0,0,0,1,0,1],[1,1,1,1,1,1,1,1],[0,0,0,0,0,1,0,1],[1,1,1,1,1,1,1,1]],"task_id":"task_4","worlds":{"w0":{"delta":{"A":{"0":"C","1":"B"},"B":{"0":"A","1":"C"},"C":{"0":"A","1":"D"},"D":{"0":"A","1":"A"}},"init":"A","out":{"A":{"0":"F","1":"X"},"B":{"0":"F","1":"X"},"C":{"0":"X","1":"F"},"D":{"0":"F","1":"X"}}},"w1":{"delta":{"A":{"0":"C","1":"B"},"B":{"0":"A","1":"C"},"C":{"0":"A","1":"D"},"D":{"0":"A","1":"A"}},"init":"A","out":{"A":{"0":"F","1":"X"},"B":{"0":"F","1":"F"},"C":{"0":"X","1":"F"},"D":{"0":"F","1":"X"}}}}},{"actual_world":"w1","old_observations":{"w0":"F","w1":"F"},"pair_compatibility":[[0,0,1,0,1,0,0,0],[0,0,1,0,1,0,0,0],[1,1,1,1,1,1,1,1],[0,0,1,0,1,0,0,0],[1,1,1,1,1,1,1,1],[0,0,1,0,1,0,0,0],[0,0,1,0,1,0,0,0],[0,0,1,0,1,0,0,0]],"task_id":"task_5","worlds":{"w0":{"delta":{"A":{"0":"C","1":"B"},"B":{"0":"A","1":"D"},"C":{"0":"A","1":"A"},"D":{"0":"A","1":"A"}},"init":"A","out":{"A":{"0":"F","1":"F"},"B":{"0":"X","1":"F"},"C":{"0":"F","1":"X"},"D":{"0":"X","1":"F"}}},"w1":{"delta":{"A":{"0":"C","1":"B"},"B":{"0":"A","1":"D"},"C":{"0":"A","1":"A"},"D":{"0":"A","1":"A"}},"init":"A","out":{"A":{"0":"F","1":"F"},"B":{"0":"F","1":"F"},"C":{"0":"X","1":"X"},"D":{"0":"X","1":"F"}}}}},{"actual_world":"w0","old_observations":{"w0":"F","w1":"F"},"pair_compatibility":[[0,0,0,0,0,0,0,0],[0,0,0,0,0,0,0,0],[0,0,0,0,0,0,0,0],[0,0,0,0,0,0,0,0],[0,0,0,0,0,0,0,0],[0,0,0,0,0,0,0,0],[0,0,0,0,0,0,0,0],[0,0,0,0,0,0,0,0]],"task_id":"task_6","worlds":{"w0":{"delta":{"A":{"0":"B","1":"C"},"B":{"0":"C","1":"A"},"C":{"0":"A","1":"B"},"D":{"0":"A","1":"A"}},"init":"A","out":{"A":{"0":"F","1":"X"},"B":{"0":"F","1":"F"},"C":{"0":"X","1":"F"},"D":{"0":"F","1":"F"}}},"w1":{"delta":{"A":{"0":"B","1":"C"},"B":{"0":"C","1":"A"},"C":{"0":"A","1":"B"},"D":{"0":"A","1":"A"}},"init":"A","out":{"A":{"0":"F","1":"X"},"B":{"0":"F","1":"F"},"C":{"0":"X","1":"F"},"D":{"0":"F","1":"X"}}}}},{"actual_world":"w1","old_observations":{"w0":"X","w1":"X"},"pair_compatibility":[[0,0,0,0,0,0,0,0],[0,0,0,0,0,0,0,0],[0,0,0,0,0,0,0,0],[0,0,0,0,0,0,0,0],[0,0,0,0,0,0,0,0],[0,0,0,0,0,0,0,0],[0,0,0,0,0,0,0,0],[0,0,0,0,0,0,0,0]],"task_id":"task_7","worlds":{"w0":{"delta":{"A":{"0":"A","1":"B"},"B":{"0":"A","1":"C"},"C":{"0":"B","1":"C"},"D":{"0":"C","1":"D"}},"init":"A","out":{"A":{"0":"X","1":"F"},"B":{"0":"F","1":"X"},"C":{"0":"F","1":"F"},"D":{"0":"X","1":"X"}}},"w1":{"delta":{"A":{"0":"A","1":"B"},"B":{"0":"A","1":"C"},"C":{"0":"B","1":"C"},"D":{"0":"C","1":"D"}},"init":"A","out":{"A":{"0":"X","1":"F"},"B":{"0":"F","1":"X"},"C":{"0":"F","1":"F"},"D":{"0":"X","1":"F"}}}}}]}]')


def main():
    sr = k39.default_scratch_root() / "wave40c_replay"
    sr.mkdir(parents=True, exist_ok=True)
    receipt = k39.run_cold_replay(sr / "cold")
    receipt_path = sr / "REPLAY_RECEIPT.json"
    k39.write_json(receipt_path, receipt)
    receipt_sha = k39.dom_hash("ags-r12-replay-v1", receipt)
    summary = {
        "schema": "r12-isolated-role2-transfer/v1",
        "research_gate": "diagnostic isolated Role-2 separate-agent blind transfer test of unmodified frozen Reader 12",
        "label": "SEPARATE-AGENT ISOLATED ROLE-2 TRANSFER (SAME-HOST SUBPROCESS; PROCEDURAL ISOLATION)",
        "independent_grader_agreement": "PROCEDURAL_ISOLATION_ONLY_SAME_HOST",
        "role2_delegate_receipt": ROLE2_RECEIPT,
        "independent_cold_replay": {
            "verified": bool(receipt["ok"] and receipt["source_byte_exact_restoration"] and receipt["live_repo_equality"]),
            "pinned_commit": k39.COMMIT_SHA,
            "replay_receipt_sha256": receipt_sha,
            "archive_manifest_sha256": receipt["archive_manifest_sha256"],
            "certify_check_matches_pinned_evidence": receipt["certify_check"]["matches_pinned_evidence"],
            "source_byte_exact_restoration": receipt["source_byte_exact_restoration"],
            "live_repo_equality": receipt["live_repo_equality"],
            "new_scratch_runtime_files": receipt["new_scratch_runtime_files"],
        },
        "cases": {},
    }
    for idx, law in enumerate(ARCHIVED_ROLE2_LAWS):
        cid = law["case_id"]
        cdir = sr / f"case_{idx}"
        pub_path = cdir / "PUBLIC.json"
        com_path = cdir / "COMMIT.json"
        priv_dir = cdir / "private"
        public, commit, _sealed = k39.seal_law(law, pub_path, com_path, priv_dir, k39.seed_nonce(f"ext-wave40c-20261220-{idx}"))
        if commit["public_sha256"] != PINNED_HASHES[cid]["public_sha256"] or commit["law_sha256"] != PINNED_HASHES[cid]["law_sha256"]:
            raise RuntimeError("archived Role-2 law hash mismatch: " + cid)
        sealed_path = priv_dir / "SEALED_LAW.json"
        arms = {}
        ldir = cdir / "reader12_learned"; lrecv = ldir / "receiver"
        lcf, _lcc, lpj = k39.cmd_choose(str(pub_path), str(com_path), str(receipt_path), sr / "cold", str(lrecv), k39.det_nonce(f"r2:{idx}:reader12"))
        lobs = k39.cmd_oracle(str(sealed_path), str(com_path), str(lrecv / "CHOICE_COMMIT.json"), str(ldir / "OBSERVATIONS.json"))
        lpf = k39.cmd_predict(str(pub_path), str(lrecv / "CHOICE.json"), str(ldir / "OBSERVATIONS.json"), str(ldir / "PREDICTION.json"), k39.det_nonce(f"r2p:{idx}:reader12"))
        lgr = k39.cmd_grade(str(pub_path), str(com_path), str(sealed_path), str(lrecv / "CHOICE.json"), str(ldir / "PREDICTION.json"), str(ldir / "OBSERVATIONS.json"), str(ldir / "GRADE.json"))
        arms["reader12_learned"] = lgr["aggregate"]
        maps = {
            "prior": k39.choose_prior(public),
            "mirror": k39.choose_mirror(public),
            "manual": k39.choose_manual(public),
            "rollback": {t["task_id"]: "rollback" for t in public["tasks"]},
        }
        for name in ("prior", "mirror", "manual", "rollback"):
            adir = cdir / name; rdir = adir / "receiver"
            cf, cc = k39.build_choice_files(public, {tid: {"probe": pr} for tid, pr in maps[name].items()}, receipt_sha, k39.det_nonce(f"r2:{idx}:{name}"))
            k39.write_json(rdir / "CHOICE.json", cf); k39.write_json(rdir / "CHOICE_COMMIT.json", cc)
            obs = k39.cmd_oracle(str(sealed_path), str(com_path), str(rdir / "CHOICE_COMMIT.json"), str(adir / "OBSERVATIONS.json"))
            pf = k39.cmd_predict(str(pub_path), str(rdir / "CHOICE.json"), str(adir / "OBSERVATIONS.json"), str(adir / "PREDICTION.json"), k39.det_nonce(f"r2p:{idx}:{name}"))
            gr = k39.cmd_grade(str(pub_path), str(com_path), str(sealed_path), str(rdir / "CHOICE.json"), str(adir / "PREDICTION.json"), str(adir / "OBSERVATIONS.json"), str(adir / "GRADE.json"))
            arms[name] = gr["aggregate"]
        odir = cdir / "overclaim"; orecv = odir / "receiver"
        ocf, occ = k39.build_choice_files(public, {tid: {"probe": pr} for tid, pr in maps["prior"].items()}, receipt_sha, k39.det_nonce(f"r2:{idx}:overclaim"))
        k39.write_json(orecv / "CHOICE.json", ocf); k39.write_json(orecv / "CHOICE_COMMIT.json", occ)
        oobs = k39.cmd_oracle(str(sealed_path), str(com_path), str(orecv / "CHOICE_COMMIT.json"), str(odir / "OBSERVATIONS.json"))
        over_preds = {t["task_id"]: {"decision": "identify", "world": sorted(t["worlds"].keys())[0], "reason": "overclaim_without_evidence"} for t in public["tasks"]}
        opf = k39.build_prediction_file(public, ocf["choice_sha256"], oobs, over_preds, k39.det_nonce(f"r2p:{idx}:overclaim"))
        k39.write_json(odir / "PREDICTION.json", opf)
        ogr = k39.cmd_grade(str(pub_path), str(com_path), str(sealed_path), str(orecv / "CHOICE.json"), str(odir / "PREDICTION.json"), str(odir / "OBSERVATIONS.json"), str(odir / "GRADE.json"))
        arms["overclaim"] = ogr["aggregate"]
        summary["cases"][cid] = {
            "public_sha256": commit["public_sha256"],
            "law_sha256": commit["law_sha256"],
            "tasks": len(public["tasks"]),
            "arms": arms,
            "reader12_choice_sha256": lcf["choice_sha256"],
            "reader12_prediction_sha256": lpf["prediction_sha256"],
            "reader12_diag_positive_counts": {tid: len(sv.get("diag_positive", [])) for tid, sv in sorted(lpj.get("surveys", {}).items())},
        }
    out_path = HERE / "compass_wave40c_isolated_role2_transfer_results.json"
    k39.write_canon(out_path, summary)
    sys.stdout.write(k39.canon(summary) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
