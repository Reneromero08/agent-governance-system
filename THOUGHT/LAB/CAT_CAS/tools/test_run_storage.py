"""Offline storage checks. No experiment, model, VM or delegate is launched."""
from pathlib import Path
import subprocess
import unittest


CAT = Path(__file__).resolve().parents[1]
ROOT = CAT.parents[2]
SCRATCH = CAT / "experiments/_scratch"
GUEST = (CAT / "active/birth_of_a_compass/neon_compass_aids/knowability_bridge"
         / "qemu_wave37_primon267_vm.c")
GENERATED = SCRATCH / "wave37_primon267_qemu" / GUEST.name


class RunStorageTests(unittest.TestCase):
    def test_run_and_evidence_visibility(self):
        runs = ROOT / "LAW/CONTRACTS/_runs"
        private = [
            runs / "delegate/delegate-probe.json",
            runs / "delegate/result-probe.json",
            runs / "delegate/report-probe.json",
            runs / "delegate/legacy/wave37_delegate/session.json",
            runs / "_tmp/delegate/cache/worker.out",
            SCRATCH / "i7_strike/test_solver",
            SCRATCH / "wave37_primon267_qemu/wave37_primon267_mode1.elf",
            GENERATED,
        ]
        visible = [
            runs / "README.md", GUEST,
            CAT / "experiments/agent_reviews/wave37/ORIGINS.tsv",
            CAT.parent / "_archive/2026-12-19_lab_private_runs.sha256",
            SCRATCH / "wave37_primon267_qemu/other.c",
            SCRATCH / "i7_strike/test_solver.c",
            SCRATCH / "i7_strike/test_solver2.receipt.json",
        ]
        for folder in ("delegate_wave36", "wave37_delegate/reviews", "new_study"):
            for name in ("results.json", "receipt.jsonl", "proof.md", "serial.log",
                         "input.bin", "data.csv", "scores.npz", "probe.out",
                         "trial.err", "inputs.dat", "measurement.raw"):
                visible.append(SCRATCH / folder / name)
        paths = [str(p.relative_to(ROOT)) for p in private + visible]
        ignored = subprocess.run(
            ["git", "check-ignore", "--no-index", "--stdin"], cwd=ROOT,
            input="".join(p + "\n" for p in paths), text=True,
            capture_output=True, check=True,
        ).stdout.splitlines()
        self.assertCountEqual(ignored, paths[:len(private)])

    def test_generated_guest_is_only_a_copy(self):
        self.assertFalse(GENERATED.is_symlink())
        if GENERATED.exists():
            self.assertEqual(GENERATED.read_bytes(), GUEST.read_bytes(),
                             "Preserve and review the divergent guest before rerunning the port")


if __name__ == "__main__":
    unittest.main()
