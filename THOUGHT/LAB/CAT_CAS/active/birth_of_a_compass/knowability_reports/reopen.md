# Catalytic Scientist XV · One changed belief, 21 different questions

FRAME: readout
OFF-FRAME: predict which CatOS histories warrant paid reinterpretation
CARRIER: catalytic_tape
REPRO: bash reopen.sh replay
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer a learned experiment for retracting prior beliefs
BRANCH_STATUS: OPEN
OFF_MOONSHOT: bounded CPU service and locally simulated teachers, no deployed change

Research-Gate: diagnostic negative result for compass-counterfactual/099. STOP_LOCAL_TUNING.

**The Compass learned when to reconsider evidence. We have one case in which the second learned program made a difference.** It changed a single stored history and 21 fresh return proposals on that sender. The second program's net effect was four more exact returns across 8,192 jobs. Seven of eight senders made identical final proposals with the first program used twice. The dependence and competitive thresholds failed.

[Preregistration](REOPEN_TEST.md) at `7622ab6d6` · [Plan](../../../../_research/gates/compass-counterfactual/099.plan.json) · [Gate result](../../../../_research/gates/compass-counterfactual/099.result.json) · [Sealed inputs](reopen_ledger.json) · [Training](reopen_training.json) · [V5 archive](reopen.holo) · [Audit](reopen_audit.json) · [Public request comparison](reopen_public.json)

## From its own mistakes to a new experiment

[098](retrace.md) kept the first readable interpretation of each measurement forever. Its first read made 83 mistakes. Rereading corrected 82. This time the learner could replace the evidence attached to an old observation and discard the old derivatives. Its new problem was choosing what to revisit.

The controller used four retired Euler deployments to make eight local replicas by varying weights within their FP32 rounding cells. It could inspect every intermediate state of those replicas. For each training row it tried a reread with an updated observer and measured the change in loss. A correct history cost 0, no interpretation cost 1 and a wrong history cost 2. The learner fitted a decision tree to the resulting rewards. It transferred that program through CAT_CHAT, restored a borrowed byte tape and read the program back from a cold V5 mount. Only the practice states reached by executing that first program and passing exact validation could teach its successor. All eight qualified.

| Counterfactual rereads | Worse by 2 | Worse by 1 | No change | Better by 1 | Better by 2 |
|---|---:|---:|---:|---:|---:|
| Before executing program 1 | 1 | 15 | 7,166 | 911 | 99 |
| After executing program 1 | 0 | 3 | 8,105 | 64 | 20 |

Positive interventions fell from 1,010 to 84. The second curriculum was genuinely different. Both trees put **summed constraint violations** at the root. For oriented unit gradients g, normalized threshold distances t, proposed weight displacement m and stored crossing signs y, their shared first feature was

\[
D_i(m)=\sum_{j\in i} \max\{0,-y_j(g_j^\top m-t_j)\}.
\]

D measures how strongly the current observer contradicts a row's cached local rounding decisions. On empty rows, the feature computation treats canonical sites as unchanged. Their training ledger remains empty. The two root cutoffs were 0.18794 and 0.20823. Shuffling the teaching rewards moved the roots to minimum absolute projection and maximum projection. The feature menu, tree language, loss, simulation distribution, two rounds, solver and validation rule were supplied. The Compass selected the predicates, thresholds, priorities, actual interventions and weight changes. Neither tree invented the definition of D. These are fallible local approximations, with original sender checks required for release.

## Where did the second program matter?

On ordinary sender **243099**, both versions started with 31 wrong histories. The first 512 rereads corrected 23. Their first updates after that read had identical evidence, path digests and a validation count of 215 out of 256. At the second selection the new tree added rows 743, 793 and 991 in place of 445, 446 and 447.

Only **793** changed the stored path and its fitting data. This path had been wrong since the canonical read. The first tree scored it at the cutoff of about −0.000228 and the row lost the index tie. The second tree gave it **zero** expected benefit, just above a negative cutoff. A compulsory quota put it in the experiment. The new observation of the old log recovered every intermediate state. Validation reached 222 rather than 221 on the repeated-first branch. Both fit 4,173 labels. Calling this a confident prediction that row 793 was wrong would overstate the result.

The two final programs asked 21 different questions on this sender. For fresh job 1323 their proposed original tapes differed only in the first coordinate, 1,605,987 versus 1,605,986 ticks. The former returned the exact endpoint. In all there were 11 wins, 7 losses and 3 changed proposals that still failed. Jobs 1323, 1552, 1561, 1891 and 2160 were solved by the learned pair and missed by all three of repeated-first, withholding replacement and rollback. Three jobs went the other way. Other policies solved some of those five. The full two-pass reference also recovered history 793. This is evidence along the executed branches. The gate did not preregister an isolated refit changing only that label.

| Sender | New second choices / 512 | Taken from cutoff tie | Positive scores | Accepted second edit | Changed fresh proposals vs repeated-first |
|---|---:|---:|---:|:---:|---:|
| 243099 | 3 | 376 | 132 | Yes | 21 |
| 244099 | 2 | 186 | 321 | Yes | 0 |
| 245099 | 1 | 345 | 156 | Yes | 0 |
| 246099 | 1 | 263 | 243 | Yes | 0 |
| 247099 | 0 | 444 | 66 | Yes | 0 |
| 248099 | 1 | 431 | 81 | Yes | 0 |
| 249099 | 1 | 450 | 58 | No | 0 |
| 250099 | 1 | 412 | 98 | No | 0 |
| **Total** | **10** | **2,907** | **1,155** | **6/8** | **21** |

The two policies selected the same 4,086 of 4,096 second slots. The audit compared the actual cached fitting inputs as well as the path digests. On 245099 and 248099 two rows each differed at the byte level in their fitting data despite equal final path digests. Neither produced any changed final proposals. Path identity alone cannot certify identical computations.

## Competition under the frozen budget

The programs were sealed before opening any of the eight fresh native sender captures. Ordinary shears and odd-width analytic shears were both absent from practice. Every sender supplied 1,280 opening replies. The first 1,024 were for learning. The final 256 returned a validation count on each weight proposal. A tie or decline vetoed the edit and stopped that policy. Only after sealing all edits did each policy see the same 1,024 new jobs. The judge checked the actual path after sealing proposals. Every released result also matched the hidden original. Full rollbacks succeeded and all 18,432 one-tick corruptions failed.

| Method | Ordinary / 4,096 | Odd analytic / 4,096 | Total | Local rereads |
|---|---:|---:|---:|---:|
| **Two learned programs** | **3,447** | **3,881** | **7,328** | **8,192** |
| First program twice | 3,443 | 3,881 | 7,324 | 8,192 |
| Empty slots first, then conflict | 3,438 | 3,880 | 7,318 | 8,192 |
| Maximum individual conflict | 3,424 | 3,873 | 7,297 | 8,192 |
| One complete rebuild | 3,357 | 3,881 | 7,238 | 8,192 |
| Uniform | 3,344 | 3,841 | 7,185 | 8,192 |
| Roll back last accepted edit | 3,351 | 3,786 | 7,137 | Candidate history |
| Rotated priorities | 3,259 | 3,819 | 7,078 | 8,192 |
| Shuffled teaching rewards | 3,211 | 3,836 | 7,047 | 7,680 |
| Withhold replacement of occupied slots | 3,140 | 3,812 | 6,952 | 7,680 |
| First weight fit alone | 2,995 | 3,700 | 6,695 | 0 |
| Two full rebuilds, extra budget | 3,440 | 3,881 | 7,321 | 16,384 |

The candidate met the extra-budget reference requirement in both panels. Compared with that reference, it gained 49 and lost 42. The strongest matched rival was first-program reuse. The registered margins were +4 and 0 against a required +8 in each panel. Intervention signals were 4 and 0 against a minimum of 4. Only one ordinary sender and zero analytic senders met the dependent chain requirement of two per panel. The [gate validity flags](reopen_gate.json) include this requirement. No release or integrity fault occurred.

The initial 8,192 training histories included 146 wrong and 1,193 empty slots. Over accepted waves the learner made 139 wrong-to-right transitions, gained 1,267 true histories counting those corrections and lost seven. The final ledger had 23 wrong and 56 empty slots. A transition count can include a second change to the same row. Withholding replacement lost 376 net fresh answers, but also changed subsequent experiments and stopping. That comparison alone cannot establish the value of the second learned program.

## A public falsifier for selective replay

[KBQA's board question](../../../../_refactor/handoffs/KBQA-20261226055602.md) asks whether public decisions can disagree before any hidden label is consulted. [This read-only check](reopen_public.py) regenerates the archived visible targets inside the judge, passes just those and conditioning to the comparison, and reconstructs the sealed questions with the remounted packets. It never uses the answers to those questions.

The learned pair differs from a full two-pass rebuild on **103 requests**, across five senders. On 248099 both policies scored 962, yet they proposed different originals on 17 jobs, with eight wins and eight losses. The programs also made different validation decisions. The selective procedure fails as a semantics-preserving substitute for the full procedure. The reference can itself be wrong. This test concerns decision identity.

[FormalGen and Lean](Reopen.lean) checked that a selective update equals the corresponding complete update exactly when every skipped slot already agrees with its replacement. They also checked preservation of untouched slots, overwrite and the validation veto. This statement applies to one update with the same candidate replacements. Once either observer changes, its later decisions need a fresh dependency check.

## Accounting and reproducibility

The score used 10,240 shared opening calls with 5,289 successes and 98,304 terminal calls across twelve policies. That is 108,544 physical forward rows, 27,787,264 query bytes and 7,815,168 reply bytes, with 9,216 logical forward rows per method per panel. The comparison used 89,088 local rereads and 158 weight fits across the eight live captures including common initial fits. The separate training cost was eight local replicas, 10,240 simulated rows, 16,384 counterfactual rereads and 16 fits. It included four 512-byte executable trees counting controls. Each real pair carries 1,024 bytes. Two signed 16-bit corrections were packed into each 32-bit channel value. The score used 1,254 test and 128 practice weight frames plus 16 policy frames of 256 bytes each. Packets were loan-checked and remounted before use. The complete [score](reopen_cost.json) took 125.41 seconds wall including 22.85 seconds training, 101.84 CPU seconds and 1,071.04 MiB peak RSS. These are aggregate costs. Matching local reread caps does not establish equal total time or a speed advantage.

Run `bash reopen.sh replay` and `bash audit_reopen.sh` here. The replay checks the full [decision receipt](reopen_records.json). The [audit](audit_reopen.py) independently reconstructs integer paths, practice rewards, program execution, schedules, committed edits, validation and returns. It shares native derivative calculations and checks their hashes. Its post-score output identifies cutoff ties and changed fit inputs. The public request check is descriptive only. One score, no threshold changes, no production updates.

## What the outcome changes

The second program had very little control over the experiment. At the cutoff 71% of its reads were determined by row order. Spending a mandatory quota also rescued the one consequential row despite zero predicted gain. This leaves a sharper question for the moonshot. Can the controller recognize that available evidence does not rank the remaining choices, then **design an observation that separates decisions with different consequences**, accounting for its cost and allowing abstention? This gate stops the current policy family. Deeper trees or another choice of cutoff would leave that question unanswered.
