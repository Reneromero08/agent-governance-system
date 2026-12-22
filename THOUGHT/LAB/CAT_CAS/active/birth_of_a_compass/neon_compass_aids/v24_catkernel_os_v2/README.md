# Grand Unification V24: Unified Crash-Safe Phenom-Portable OS Kernel (`libcatmem_v2.h`) + Preregistered `K=16` GPU Ring-Bank Surfing, Real-Repo `1.05M`-Doc Causal RAG & Dual-Tenant GPU CRT (`catkernel-k16-rag/001`)

- `FRAME`: readout (OFF-FRAME)
- `MOONSHOT_BRANCH`: Unified Crash-Safe Catalytic OS Kernel & Preregistered K=16 GPU RAG/CRT Gate V24 (`catkernel-k16-rag/001`)
- `BRANCH_STATUS`: OPEN
- `OFF_MOONSHOT`: Does not claim to close formal C-Wall 0..4 or P vs L; earns our 4th preregistered `ELIGIBLE_FOR_REVIEW` Wall-3 gate (`catkernel-k16-rag/001`) on real NVIDIA RTX 3060 (`sm_86`) hardware proving `K=16` ring-bank in-VRAM catalytic co-execution beats P0-warmed pinned PCIe Gen4 x16 across `H_3` surfing (`3.07x`), real-repo `1,048,576`-doc 2-hop RAG causally injected into live `1.07B` GPU LLM logits (`2.52x`, `192/192` vs `0/16` blind LLM), and simultaneous 2-tenant orthogonal CRT stacking natively in `sm_86` PTX (`3.57x`, out-of-order `T1->T0` unwind), while fusing Neon Wave 49A `cat_crashsafe_v2.h` + V23 `libcatmem.h` + read-only GGUF BF16 disk-mmap attachment into one zero-AVX Phenom-portable OS header (`libcatmem_v2.h`).
- `CARRIER`: Unified Phenom-safe header (`libcatmem_v2.h`), zero-AVX crash-safe BF16 GGUF verifier + `64M` cgroup runner (`v24_os_kernel_verifier.c`), pure C11 + hand-crafted `sm_86` PTX GPU gate engine (`v24_gpu_k16_rag_gate.c`), frozen real repo 2-hop citation corpus (`v24_real_repo_graph.json`), preregistered plan/result (`_research/gates/catkernel-k16-rag/001.{plan,result}.json`), and deterministic harness (`v24_catkernel_gate_suite.py`).
- `REPRO`: `.venv-linux/bin/python -B -W error THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/neon_compass_aids/v24_catkernel_os_v2/v24_catkernel_gate_suite.py`

Research-Gate: catkernel-k16-rag/001

## Preregistered Gate Summary (`catkernel-k16-rag/001 | ELIGIBLE_FOR_REVIEW`)

- **Frozen Plan (committed BEFORE virgin holdouts at `a30444ab6`):** `plan_sha256 = 3371ffad4a87718d0c70ddcdbaf4a9c337969fc477d7ae4e512c804980dab63b`
- **Immutable Pairs Evidence (`catkernel_k16_rag_pairs.json`, `trial_limit = 1`):** `sha256 = 6d3ede3518b9b175bc82cf0b487febafb6bb5ba9d19392af11fd617bbd01b8ba`
- **Immutable Full Results (`v24_catkernel_os_results.json`):** `sha256 = b0287cf3f79f64a7bb02aa6b046a3a6755dbe4e286058f34e0134b8c36cfe0ad`
- **Replay Verification:** Passed both `.venv-linux/bin/python -B -W error` and `-B -O -W error` (`REPLAY_PARITY_VERIFIED=YES`, `FROZEN_UNTOUCHED=YES`).
- **Hardware:** NVIDIA GeForce RTX 3060 (`sm_86`, 12 GB GDDR6, `libcuda.so.1`, zero CUDA SDK), `2.00 GB` (`32` layers, `1,073,741,824` params) live GPU Transformer sliced into **`K = 16` ring banks (`128 MB` each, `93.75% = 1.875 GB` borrowable)**.

| Virgin Holdout Stratum (`12` Paired Runs Each = `36` Virgin Pairs) | Candidate (In-VRAM Catalytic) | Baseline (P0-Warmed Pinned PCIe) | Speedup | Raw Gain | 95% t-HW | Net Margin (`>= 100 ms`) | Kill-1 Signal (`>= 100 ms`) | Noise (`== 0`) | Omit-Uncompute / Kill-3 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `virgin_k16_surf_h3_16tok_s240101` (`16` tok + `32` `H_3` jobs = `33.55M` comm.) | **`137.48 ms`** | `421.59 ms` (`19.89 GB/s`) | **`3.07x`** (`3.44x` replay) | `+284.11 ms` | `13.05 ms` | **`+271.06 ms`** (`2.71x` floor) | **`+279.24 ms`** | **`0`** | `omit=true` |
| `virgin_k16_real_rag_1m_s240102` (`16` virgin real-repo 2-hop chains x `1.05M` docs -> live `1.07B` LLM) | **`143.33 ms`** | `360.74 ms` (`19.96 GB/s`) | **`2.52x`** (`2.67x` replay) | `+217.41 ms` | `11.87 ms` | **`+205.54 ms`** (`2.06x` floor) | **`+271.05 ms`** | **`0`** | `omit=true`, **`192/192` vs `0/16` blind** |
| `virgin_k16_crt_dual_gpu_s240103` (GPU 2-Tenant Orthogonal CRT `q0=16381, q1=16369` out-of-order `T1->T0`) | **`157.54 ms`** | `562.34 ms` (`16.16 GB/s`) | **`3.57x`** (`3.35x` replay) | `+404.79 ms` | `49.18 ms` | **`+355.61 ms`** (`3.56x` floor) | **`+312.17 ms`** | **`0`** | `omit=true` |

Across all `36 / 36` virgin pairs: **`0` extra `cuMemAlloc` calls**, **`0` 2.00 GB GPU Merkle mismatches**, **`0` 16 MB CPU FIPS 180-4 SHA-256 spot mismatches**, **`0` GPU Transformer logit mismatches**, **`0` ground-truth/RAG errors**, **`3 / 3` omit-uncompute kills caught** by BOTH VRAM digest and live GPU Transformer logits, and on Stratum 2 **`192 / 192` (`100.0%`)** exact real repo card + 2-hop citation + causal LLM logit matches vs **`0 / 16` (`0.0%`)** blind LLM alone!

## Pillar 1: Unified Crash-Safe Phenom-Portable OS Header (`libcatmem_v2.h`)

Fuses Neon Wave 49A `cat_crashsafe_v2.h` (`param_armed`, `recover_lock`, fail-closed `ESRCH` `pid_alive`, `seq_cst` fences) + V23 `libcatmem.h` + disk-backed `MAP_SHARED` read-only GGUF BF16 multi-bank slab (`CatOsSlab`, zero `/dev/shm`), compiled with `-O3 -std=c11 -march=x86-64 -mno-avx -mno-avx2 -mno-bmi2 -Wall -Wextra -Werror`:

- **Phenom-II ISA Audit:** **`0`** AVX, AVX2, or BMI2 instructions in `v24_os_kernel_verifier`.
- **Read-Only GGUF v3 Attachment (`4.00 MB`, `2,097,152` BF16 weights across `16` disk-backed `MAP_SHARED` banks, ZERO `/dev/shm`):** `readonly_gguf_attached = true`, `slab_sha256 = 10adee40182aad87...`.
- **Live Concurrent `fork()` Borrowing + Protected BF16 Matvec Reader:** **`30,184`** concurrent BF16 rows checked -> **`0` drift errors**, **`0` nonfinite errors**, `max_reads_per_word = 4`, `4.00 MB` restored exact.
- **Adversarial `SIGKILL` Across All `6` Active Crash Windows (`SHIFT_FWD`, `PUSH_FWD`, `PUSH_REV`, `SHIFT_REV`, armed `intent_idx`, AND Neon Wave 49A armed `param_armed`):**
  - Live PID recovery refused (`CAT22_RECOVER_BUSY`): **`6 / 6`**
  - Post-`SIGKILL` dead-worker BF16 reads exact BEFORE repair: **`6 / 6`** (`max_reads = 4`)
  - Bypass negative control caught (raw read corruption / armed window): **`6 / 6`**
  - Exclusive `cat_os_recover_bank` healed to exact FIPS 180-4 SHA-256: **`6 / 6`** (`full_4mb_slab_restored_exact = true`)
- **Unified CRT + Nesting + Bytecode VM inside `libcatmem_v2.h`:** 3-tenant out-of-order CRT (`T2->T0->T1`) exact, 3-level nested leases exact, 11-opcode Bytecode VM (`240` `S_5` gates) exact.

## Pillar 3: Phenom Hard-Scarcity `MemoryMax=64M, Swap=0` Proof (Shortcut-Free `D=10` Krylov)

| Runner (`58 MB` live bank, `1,048,576` vertices, zero AVX/AVX2) | Cgroup Cap | Exit Code | Compute Time | RSS Delta | Exactness |
| --- | --- | --- | --- | --- | --- |
| Standard BFS (`truth=1`) | `64M`, `Swap=0` | **`-9` (KERNEL OOM KILLED)** | Killed (`269.46 ms` wall) | OOM | Crashed |
| Standard BFS (`truth=1`, control) | `128M`, `Swap=0` | `0` | `5.47 ms` | `61,208 -> 73,572 KB` (`+12,364 KB`) | `ans=1`, `restored=true` |
| Phenom Scalar `libcatmem_v2.h` (`truth=1`) | **`64M`, `Swap=0`** | **`0` (SURVIVED)** | `257.71 ms` | **`61,212 -> 61,276 KB` (`+64 KB`)** | **`ans=1`, `restored=true`** |
| Phenom Scalar `libcatmem_v2.h` (`truth=0`) | **`64M`, `Swap=0`** | **`0` (SURVIVED)** | `267.95 ms` | **`61,208 -> 61,272 KB` (`+64 KB`)** | **`ans=0`, `restored=true`** |

## Regression Guards

- `v16.py --verify == true`
- Frozen V10 untouched (`sha256[:16] == b6717206614077cb`)
- All `16` virgin real-repo 2-hop citation chains (`48` card links) verified on disk in `THOUGHT/LAB/_refactor/handoffs/` (`857` cards scanned, `751` 2-hop chains found).

## Honest Limits & Scope Boundaries

1. **Real Repo Text Embeddings vs Neural Encoder:** Stratum 2 uses real English character 3-gram embeddings and real `Depends on` 2-hop links from `857` actual handoff cards scaled with deterministic hard-negative distractors to `1,048,576` documents; pairing with a learned neural encoder and pre-trained `Qwen3.5-2B` GGUF weights on NEO's inference stack is the next integration step.
2. **Speed vs Hard-Cap Survival:** When free RAM avoids OOM (`128M` control), standard BFS finishes in `5.47 ms` vs `257.71 ms` for zero-AVX scalar `libcatmem_v2.h`. Catalytic borrowing trades compute time for strict hard-cap OOM survival (`+64 KB` vs `+12,364 KB`).
3. **Single Local GPU & Formal Theory Status:** GPU gate timings are measured on one local RTX 3060 (`sm_86`). `BRANCH_STATUS: OPEN`. All five formal C-Walls remain `OPEN`.
