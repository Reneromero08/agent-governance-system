# Study 248. What I would change in delegate

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh -m unittest -q test_248 test_flash248
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 independent evidence in a coordinated experiment
BRANCH_STATUS: OPEN
OFF_MOONSHOT: review of a research workflow
OFF-FRAME: six verified language model sessions and a separate numerical replay

**Keep Directed mode for experiments with a private answer key.** It worked
well for [the Compass experiment](SWARM248.md). Managed mode in the
[updated skill](../../../../../.agents/skills/delegate/SKILL.md) fits
iterative corrections on known tracked files. This run needed new files
and a separate scorer. I reviewed Managed mode in source only.

## What actually ran

Both calls used the bundled dispatcher from the same Lab root and disk
Scratch allocation. Three OpenCode Go sessions independently checked the
raw evidence, the direction of a reversal and the selection of historical
wirings. Codex checked those reports against the full files and specified
the proof obligations, protocol, new predicates and test interfaces. Three
fresh work sessions supplied [candidate groups](design248.py),
[the packet merger](join248.py) and [synthetic tests](test_flash248.py).
All six used `opencode-go/deepseek-v4.1-flash`. No nested helpers ran.
The workers had text-only access. None received the new archive scores.
Codex integrated the files, wrote the selector, independent grader, repair
experiments, further tests and charts, and ran all checks.

Two worker details needed correction. The exploration associated one
specific helpful spare with the wrong sign of a change. In the actual
example it clears a warning and an additional active control brings it
back. A proposed test took the union of fault families to mean a Boolean
OR of several simultaneous faults. I replaced it with separate allowed
gates. I also corrected a duplicate-reading test from seven presses to
six. The independent grader enumerated all covering edges of the relevant
four- or five-bit response table, including the cases the explorers
did not see. My first necessity test also had a gap. Adding a clean rule
that accepts either other active control tested the three missing endpoints.

The dispatcher changed during the study. Version 1.0.0 launched these
sessions. I rechecked them read-only with the 1.1.0 dispatcher, including
the route, parent, directory, phase, prompts, distinct assignments and
coordinator synthesis. The [local record](delegate248.json) separates
source and answer hashes from the integrated file hashes. It is a compact
audit trail. Rechecking model sessions requires the local OpenCode store.
The numerical results replay entirely from the Lab.

## Suggested changes, in order

1. **Resume just the unfinished jobs.** In Directed mode, store a verified
   receipt and answer atomically for each completed job. Stream job status
   and elapsed time as jobs finish. Preserve the all-reports barrier before
   synthesis. In 247 a deadline arrived after the tests passed. In 248
   two explorers had already stopped while the dispatcher still had no
   report to return. A late failure currently discards the batch output.
   Test with three jobs where the third fails once. Resuming should make
   just one new model call. Give progress and cancellation controls
   without an arbitrary research deadline.
2. **Allow private context per assignment.** The Directed dispatcher
   supplies the same context to every worker in a phase. Add an optional
   per-job excerpt field and digest. Give the implementation worker the
   interface, the test author an independent specification and the critic
   the proposed patch and failure criteria. Keep held-out outcomes with
   the coordinator. Test with a unique harmless marker per job and verify
   exactly one session contains each marker.
3. **Record which proposal survived review.** Give Directed work the
   useful review history already present in Managed mode. Include the
   dispatcher version, goal and synthesis hashes, raw answer hashes,
   integrated hashes, corrections and executed test results. A rerun should
   flag a stale proposal after either the file or the brief changes. This
   would have caught the skill update and distinguished the two corrected
   test expectations from the original Flash answer automatically.

For open-ended research I would add one optional independent challenge
after implementation. Give the critic a concrete deliverable, such as
one smallest falsifying input and its expected outputs. In 247 this was
the step that revealed the hidden pair. Keep the scorer independent and
record a null result when no counterexample survives.

carrier: catalytic_tape
geometry: complementary evidence under fixed raw comparison rules
tape-native loop: the linked experiment restores and checks the borrowed wave tape
repro: bash ../compass_cpu.sh -m unittest -q test_248 test_flash248
hardware dependency: none
