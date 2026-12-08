# Cross-Lab Claim & Project Status Vocabulary (`THOUGHT/LAB/_schemas/CLAIM_STATUS.md`)

## Project Lifecycle Statuses (`PROJECT_CARD.json`)
- `ANCHOR_ACTIVE` -- primary active research engine (e.g. `CAT_CAS/`)
- `ACTIVE_FRONTIER` -- active campaign with open pre-registered targets (e.g. `FORMULA/`, `ORACLE/`)
- `DORMANT_GOLD` -- verified valuable research paused pending trigger (e.g. `EIGEN_HOLO/`, `COMMONSENSE/`)
- `FUNCTIONAL_PROTOTYPE` -- working code with documented open limitations (e.g. `AGENTS/feral_resident/`, `AGENTS/cat_chat/`)
- `VERIFIED_BASELINE` -- reference harness / empirical baseline (e.g. `AGENTS/model_tests/`)
- `APPLIED_EXPERIMENT` -- downstream application experiment (e.g. `AGENTS/market_bot/`)
- `ARCHIVE_HISTORY_ONLY` -- superseded or zero-code stub (`THOUGHT/LAB/_archive/`)

## Claim Discipline Rules
1. Never promote a test count (e.g. "739 tests pass") into a physics or math claim.
2. Never cite a superseded baseline (`FORMULA` `v1`/`v2_2` `8e` constant, `HOLO` stale `ROADMAP_2.md`, `MODEL_TESTS` `q51` old README) over its newer honest audit.
3. Every `PROJECT_CARD.json` must declare explicit `honest_limitations` and `do_not_cite` lists.
