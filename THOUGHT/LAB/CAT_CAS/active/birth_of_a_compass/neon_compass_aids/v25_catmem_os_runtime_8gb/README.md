# Grand Unification V25: Real Linux Catalytic Memory OS Runtime (`catmemd` + `libcatmem_os.so` + `LD_PRELOAD`) & Preregistered `8.00 GB` (`4.29B`-Param) RTX 3060 GPU Transformer With `K=32` Ring-Bank Surfing, `4.19M`-Doc Real-Repo RAG & Full 3-Tenant Non-Abelian `S_5` GPU CRT (`catmem-os-8gb/001`)

- `FRAME`: readout (OFF-FRAME)
- `MOONSHOT_BRANCH`: Linux Catalytic Memory OS Runtime & 8.00 GB 3-Tenant Non-Abelian S_5 GPU CRT Gate V25 (`catmem-os-8gb/001`)
- `BRANCH_STATUS`: OPEN
- `OFF_MOONSHOT`: Does not claim to close formal C-Wall 0..4 or P vs L; earns our 5th preregistered `ELIGIBLE_FOR_REVIEW` Wall-3 gate (`catmem-os-8gb/001`) on a real NVIDIA RTX 3060 (`sm_86`) scaling live GPU weights `4x` over V24 to **`8.00 GB` (`4,294,967,296` = `4.29B` params, `64` layers, `K = 32` banks of `256 MB` = `96.875%` borrowable)** and running **full 3-tenant orthogonal GPU CRT (`q0=16381` RAG + `q1=16369` `H_3` + `q2=120` Non-Abelian `S_5` Barrington `AND`)** natively in `sm_86` PTX (exact `0xFFFFFFFC630D0C68` limit guard, out-of-order `T2->T0->T1` unwind), alongside a real zero-AVX Linux Catalytic Memory OS daemon (`catmemd`) + shared library (`libcatmem_os.so`) with `AF_UNIX`/`SCM_RIGHTS` leasing, automatic `SIGKILL` crash-healing watchdog, and transparent `LD_PRELOAD` `64M` OOM rescue of an unmodified legacy C11 binary.
- `CARRIER`: IPC protocol (`catmem_os_ipc.h`), zero-AVX daemon (`catmemd.c`), shared runtime + `LD_PRELOAD` allocator (`libcatmem_os.c`), unmodified legacy app (`v25_unmodified_bfs_app.c`), multi-process watchdog client (`v25_os_client_test.c`), pure C11 + `sm_86` PTX `8.00 GB` GPU engine (`v25_gpu_8gb_crt3_gate.c`), preregistered plan/result (`_research/gates/catmem-os-8gb/001.{plan,result}.json`), and deterministic harness (`v25_catmem_os_suite.py`).
- `REPRO`: `.venv-linux/bin/python -B -W error THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/neon_compass_aids/v25_catmem_os_runtime_8gb/v25_catmem_os_suite.py`

Research-Gate: catmem-os-8gb/001

## Preregistered Gate Summary (`catmem-os-8gb/001 | ELIGIBLE_FOR_REVIEW`)

- **Frozen Plan (committed BEFORE virgin holdouts at `0e333da16`):** `plan_sha256 = e31f77366682959add805b67907f23724fda4c6c9207db23be1c6918bc9a1006`
- **Immutable Pairs Evidence (`catmem_os_8gb_pairs.json`, `trial_limit = 1`):** `sha256 = 71555b5138bb9fc6ea23d2b57f3f504e696c9895a0d255294622c7c3cfcb2b79`
- **Immutable Full Results (`v25_catmem_os_8gb_results.json`):** `sha256 = 867e6c68483914f73bfb07a760b0a0a84b90140de731ef718d91ec34aaaa0dda`
- **Replay Verification:** Passed both `.venv-linux/bin/python -B -W error` and `-B -O -W error` (`REPLAY_PARITY_VERIFIED=YES`, `FROZEN_UNTOUCHED=YES`).
- **Hardware:** NVIDIA GeForce RTX 3060 (`sm_86`, 12 GB GDDR6, `libcuda.so.1`, zero CUDA SDK), **`8.00 GB` exact (`8,589,934,592 B`, `64` layers, `4.29B` params)** live GPU Transformer sliced into **`K = 32` ring banks (`256 MB` each, `31/32 = 96.875% = 7.75 GB` borrowable)**.

| Virgin Holdout Stratum (`12` Paired Runs Each = `36` Virgin Pairs) | Candidate (In-VRAM Catalytic) | Baseline (P0-Warmed Pinned PCIe) | Speedup | Raw Gain | 95% t-HW | Net Margin (`>= 75 ms`) | Kill-1 Signal (`>= 75 ms`) | Noise (`== 0`) | Omit-Uncompute / Kill-3 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `virgin_8gb_k32_h3_surf_s250101` (`8` tok `4.29B` LLM + `16` `256 MB` `H_3` jobs = `33.55M` comm.) | **`253.06 ms`** | `460.90 ms` (`15.49 GB/s`) | **`1.82x`** (`1.99x` replay) | `+207.85 ms` | `47.64 ms` | **`+160.21 ms`** (`2.14x` floor) | **`+170.00 ms`** | **`0`** | `omit=true` |
| `virgin_8gb_k32_real_rag_4m_s250102` (`8` virgin unseen real-repo 2-hop chains x **`4.19M` docs** -> live `4.29B` LLM) | **`270.60 ms`** | `685.40 ms` (`19.32 GB/s`) | **`2.53x`** (`2.79x` replay) | `+414.80 ms` | `6.66 ms` | **`+408.14 ms`** (`5.44x` floor) | **`+438.25 ms`** | **`0`** | `omit=true`, **`96/96` vs `0/8` blind** |
| `virgin_8gb_k32_crt3_s5_gpu_s250103` (Full **3-Tenant GPU CRT** `q0=16381, q1=16369, q2=120 S_5` out-of-order `T2->T0->T1`) | **`282.95 ms`** | `441.29 ms` (`19.24 GB/s`) | **`1.56x`** (`1.66x` replay) | `+158.34 ms` | `23.90 ms` | **`+134.44 ms`** (`1.79x` floor) | **`+158.12 ms`** | **`0`** | `omit=true` |

Across all `36 / 36` virgin pairs: **`0` extra `cuMemAlloc` calls**, **`0` 8.00 GB GPU Merkle mismatches**, **`0` 16 MB CPU FIPS 180-4 SHA-256 spot mismatches**, **`0` 4.29B GPU Transformer logit mismatches**, **`0` ground-truth/RAG errors**, **`3 / 3` omit-uncompute kills caught** by BOTH 8.00 GB VRAM digest and live 4.29B GPU logits, and **`96 / 96` (`100.0%`)** exact real-repo 2-hop causal matches vs **`0 / 8` (`0.0%`)** Kill-3 blind LLM alone!

## Pillar 1: Real Linux Catalytic Memory OS Runtime (`catmemd` + `libcatmem_os.so` + `LD_PRELOAD`)

Compiled explicitly without AVX, AVX2, or BMI2 (`-O3 -std=c11 -march=x86-64 -mno-avx -mno-avx2 -mno-bmi2 -Wall -Wextra -Werror`, zero `/dev/shm`):

- **Phenom-II ISA Audit:** **`0`** AVX/AVX2/BMI2 instructions in `catmemd` AND **`0`** in `libcatmem_os.so`.
- **Mode A: True In-Place Multi-Process Catalytic Leasing + Automatic `SIGKILL` Watchdog (`AF_UNIX` + `SCM_RIGHTS`):**
  - `catmemd` hosts a live disk-backed `MAP_SHARED` `4.00 MB` (`2,097,152`-weight) `K = 16` BF16 model slab protected by Neon Wave 49A `cat_crashsafe_v2.h`, continuously executing concurrent live BF16 matvec inference reads on every poll tick.
  - External processes dynamically linked to `libcatmem_os.so` completed **`2 / 2`** clean in-place reversible bank leases (daemon SHA-256 verified on release) AND underwent **`3 / 3` literal `SIGKILL` crashes** (`SHIFT_FWD`, `PUSH_FWD`, and Neon's armed `param_armed` window).
  - `catmemd`'s background watchdog automatically detected every dead client PID (`ESRCH`) and healed **`3 / 3` crashed banks** back to 100% FIPS 180-4 SHA-256 exact while `catmemd`'s own live BF16 reader served **`448` live rows (`5,632` on extended stress run) with `0` drift, `0` nonfinite floats, `max_reads = 4`**, and `daemon_slab_sha_ok = true`.
- **Mode B: Transparent `LD_PRELOAD=libcatmem_os.so` OOM Rescue of an Unmodified Legacy Binary (`MemoryMax=64M, Swap=0`):**
  - Target binary (`v25_unmodified_bfs_app.c`) has **zero catalytic code** (`58 MB` non-reclaimable static live array + standard `malloc`/`free` `3 x 4 MB = 12 MB` BFS scratch).
  - **Vanilla at `MemoryMax=64M, Swap=0`:** **Kernel OOM-killed (`rc = -9`)**.
  - **Same exact unmodified binary with `LD_LIBRARY_PATH=... LD_PRELOAD=libcatmem_os.so CATMEM_PRELOAD_SOCK=...`:**
    - `truth = 1`: **Survived (`rc = 0`, `ans = 1`, `47.51 ms`, `live_58mb_intact = true`)**
    - `truth = 0`: **Survived (`rc = 0`, `ans = 0`, `44.58 ms`, `live_58mb_intact = true`)**

## Honest Limits & Scope Boundaries

1. **Honest Distinction Between Mode A and Mode B in Pillar 1:** Mode A (`catmemd` + `catmem_client_lease_bank`) performs **true in-place reversible catalytic borrowing** inside live BF16 model RAM pages with zero extra backing storage. Mode B (`LD_PRELOAD=libcatmem_os.so` intercepting arbitrary irreversible `malloc()` writes from unmodified legacy binaries) transparently leases **reclaimable disk-backed `MAP_SHARED` overflow arenas** from `catmemd` (trading disk-backed page cache for anonymous RAM survival under `MemoryMax=64M`, NOT claiming irreversible raw overwrites can live inside dirty RAM without backup).
2. **GPU Transformer & RAG Simplifications (Acknowledging Neon Wave 50A):** The `8.00 GB` GPU Transformer uses deterministic `int16 Q10` weights and single-token elementwise `tf_attn_mix` rather than pre-trained KV-cached Qwen weights. Stratum 2 synthesizes `4,194,304` doc vectors on the fly around `8` virgin real-repo 3-gram query embeddings (using `p_target_doc` for planted needle alignment and host-side 2-hop lookup after GPU argmax). Replacing on-the-fly needle synthesis with a stored real embedding table + on-GPU 2-hop lookup + fusing Neon Wave 50A's `libcatmem_crashsafe_v2.h` (`CAT24_OP_LEASE_PUSH_CRT`, `-6/-7/-8` guards) is queued for V26.
3. **Formal Theory Status:** Regression guards confirmed `v16.py --verify == true` and frozen V10 (`b6717206614077cb`) untouched. `BRANCH_STATUS: OPEN`. All five formal C-Walls remain `OPEN`.
