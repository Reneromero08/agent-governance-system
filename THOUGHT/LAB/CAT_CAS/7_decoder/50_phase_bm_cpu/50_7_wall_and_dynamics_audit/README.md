# 2026_11_29_wall_and_dynamics

Cross-track claim audit. It spans the Wall (readout versus preparation), the orientation
trichotomy, the update-rule obstruction in a continuous 2-XOR relaxation, and the
27-claim falsification record.

Start with `STATE_OF_KNOWLEDGE.md`. It is the working memory: established facts, open
questions, conventions, traps, and next actions.

## Layout

```text
papers/       the three deliverables, the Wall report, the two-paper split, QEC disposition
goals/        goal documents and pre-registrations
reports/      batch results, ablations, coupling README
experiments/  every harness and its JSON output; sibling imports are intentional
gates/        six-checks, citation gate, reference verifier and their logs
```

The paper appendixes name result files without a folder; those files are in
`experiments/`. The only files that live at the root are this README, the memory
document, and a live partial while a job is still running.

## Gates

```text
cd gates
python3 check_citations.py      every reference is cited, every citation resolves
python3 test_six_checks.py      the 12/27 figure is produced by the table, not asserted
python3 verify_references.py    Crossref verification; writes REFERENCE_LOG.json
```

## Running an experiment

```text
cd experiments
python E5_3BODY_horizon.py --n 126 --sweeps 40000
python E6_4BODY_horizon.py --chains 200 --sweeps 20000
python E7_gaussian_horizon.py --chains 200 --sweeps 40000
python E8_4BODY_gaussian.py --chains 200 --sweeps 20000
python E9_move_repair.py --arm block8 --chains 400 --sweeps 20000
```

Harnesses use `Path(__file__).resolve().parent` for outputs and compute the repo root as
`HERE.parents[4]`, so the folder can be moved without editing them again.

## Claim discipline

Every number is tied to a file that produced it. A withdrawn claim stays in the table.
The horizon control of 2026-12-01 is the current example: the 5,000-sweep arity and size
ladder measured mixing time, not a capability boundary, and the "8x per arity / 10x per
doubling" reading is suspended pending the 4-body control.
