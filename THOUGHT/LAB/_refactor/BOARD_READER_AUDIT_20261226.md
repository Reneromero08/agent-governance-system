# Handoff data in research samples · 26 December 2026

## Confirmed inclusion

Wave 53c's [saved result](../CAT_CAS/active/birth_of_a_compass/neon_compass_aids/neo_catalytic_bridge/compass_wave53c_v27_redteam_and_fair_qwen_gpu_results.json)
records 16 queries. Its eight disclosed filenames include `FOLLOW_UPS.md`
in position 1 and `README.md` in position 3. One is a generated index and
one is documentation. At least two selected inputs were outside the
individual handoff cards. The other eight filenames are unavailable in
that list. The record does not establish the effect on scores.

The [selector](../CAT_CAS/active/birth_of_a_compass/neon_compass_aids/neo_catalytic_bridge/compass_wave53c_v27_redteam_and_fair_qwen_gpu.py)
at commit `2225885ee` takes `*.md`, screens by content and saves only
`chosen[:8]`. The current `LATEST.md` also meets the initial filename and
line-count criteria. It was introduced later in `1bd7ac590`.

Replay the filename check from the Lab root without running the experiment.

```sh
python3 -B - <<'PY'
import json, re, subprocess
path = ("THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/neon_compass_aids/"
        "neo_catalytic_bridge/compass_wave53c_v27_redteam_and_fair_qwen_gpu_results.json")
raw = subprocess.check_output(["git", "show", "2225885ee:" + path])
sample = json.loads(raw)["part2_matched_norm_corpus"]
names = sample["selected_cards"]
print(sample["n_queries"], len(names))
print([(i, n) for i, n in enumerate(names, 1)
       if not re.fullmatch(r"[A-Z][A-Z0-9]*-[0-9]+\.md", n)])
PY
```

## Other readers

- [Wave 51a](../CAT_CAS/active/birth_of_a_compass/knowability_bridge/compass_wave51a_v24_v25_redteam_and_v26_csr_rag.py)
  filters stems by card ID. [QCAT's historical sample](../QCAT_HOLO/wave7_storage/evidence.py)
  filters named Git blobs at a fixed revision. Both exclude the companion files.
- The [CatOS corpus](../CAT_CAS/active/birth_of_a_compass/neon_compass_aids/catos/python/catos_corpus.py),
  [v28](../CAT_CAS/active/birth_of_a_compass/neon_compass_aids/v28_catos_v1_full_vram/catos_core/python/catos_sdk.py)
  and [v29](../CAT_CAS/active/birth_of_a_compass/neon_compass_aids/v29_catos_v1_1_self_catalytic/catos_core/python/catos_v29_cognitive.py)
  scan Lab Markdown broadly. Their ID maps filter card filenames. The broader
  document pools can include generated views, and path-based handoff buckets
  can include non-cards. This is an exposure in the selectors. It does not
  establish which files appeared in any saved sample.

The audit checked the selectors above and searched visible JSON, JSONL,
CSV and TSV files up to 20 MiB for literal generated filenames. Binary
datasets and unrecorded selections remain unverified. Existing inputs,
scores and historical evidence were left intact. For future card-only
samples, filter regular files by ID before ranking, validate the matching
header and retain every selected ID and revision.
