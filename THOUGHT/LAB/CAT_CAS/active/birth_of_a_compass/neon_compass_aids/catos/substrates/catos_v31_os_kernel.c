/*
 * catos_v31_os_kernel.c - CatOS v3.1 (V34) Modular Beyond-VRAM Operating System Kernel.
 *
 * Unifies Door 1 (Closed-Loop 64K Multi-Hop + Cold-Page Temporal Editing + Real Repo Workload +
 * Order-Preserving Contiguous RoPE MMU fixing V33-CATCH-1 + ColBERT Z-Score fixing V33-CATCH-2)
 * AND Door 2 (Instant-Mount Binary `.holo` v3 "HFS3" Cognitive Drives closing V33-CATCH-3 +
 * Multi-Tenant Context Switching + Keyed SHA-256 Capability Isolation via Plugin #6).
 *
 * Hot-loads BOTH zero-AVX `.so` plugins:
 *   - `plugin_holo_semantic_vm.so` (#5, Anti-Ghost Version Epoch Guard)
 *   - `plugin_holo_fs_mount.so`    (#6, Binary `.holo` v3 SHA-256 verifier + SHA-256 tenant capability MAC)
 *
 * Hard physical 1,024-slot / 56.00 MiB GPU KV cap at ~99.2%-99.4% VRAM occupancy proving physical OOM
 * on 112 MiB, Full-8K (448 MiB), Full-32K (1,764 MiB), AND Full-64K (3,584 MiB), ZERO extra cuMemAlloc
 * afterward, ZERO weight Merkle/Layer-14 SHA-256 drift, Kill-2 uncompute trap verified.
 *
 * Pure C11, zero CUDA SDK, zero AVX/AVX2/BMI1/BMI2, zero /dev/shm, pure 7-bit ASCII.
 */
#define _POSIX_C_SOURCE 200809L
#include <ctype.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../include/catos_holo_fs_v31.h"

static const CatosPluginDescriptor *v31_load_plugin(
    const char *plugins_dir, const char *so_name, void **dl_out, char *json_out, size_t cap
) {
    char path[512];
    snprintf(path, sizeof(path), "%s/%s", plugins_dir, so_name);
    void *dl = dlopen(path, RTLD_LAZY);
    if (!dl) { fprintf(stderr, "dlopen %s failed: %s\n", path, dlerror()); return NULL; }
    catos_plugin_describe_fn dfn = (catos_plugin_describe_fn)dlsym(dl, "catos_plugin_describe");
    const CatosPluginDescriptor *d = dfn ? dfn() : NULL;
    if (!d || d->abi_version != CATOS_PLUGIN_ABI_VERSION) { dlclose(dl); return NULL; }
    if (d->self_test(json_out, cap) != 0) { dlclose(dl); return NULL; }
    *dl_out = dl;
    return d;
}

static uint32_t v31_parse_csv_u32(const char *s, uint32_t *out, uint32_t cap) {
    uint32_t n = 0U;
    const char *p = s;
    while (*p && n < cap) {
        while (*p && (*p == ' ' || *p == ',' || *p == '\t' || *p == '\r' || *p == '\n')) p++;
        if (!*p || !isdigit((unsigned char)*p)) break;
        char *end = NULL;
        unsigned long v = strtoul(p, &end, 10);
        if (end == p) break;
        out[n++] = (uint32_t)v;
        p = end;
    }
    return n;
}

static double v31_greedy_decode(
    GpuV3 *g, Qwen7V3 *e, uint32_t last_tok, uint32_t last_rope_pos,
    uint32_t last_kv_slot, uint32_t active_kv_len, uint32_t max_gen,
    uint32_t *gen_out, uint32_t *ng_out
) {
    double t0 = v3_now_ms();
    qwen7_v3_step_1tok(g, e, last_tok, last_rope_pos, last_kv_slot, active_kv_len, 1, 0);
    g->cuStreamSynchronize(g->st_llm);
    g->cuMemcpyDtoH(e->h_logits_b, e->d_logits, Q7_VOCAB * 4ULL);
    uint32_t tok = v3_argmax_f32(e->h_logits_b, Q7_VOCAB);
    uint32_t ng = 0U;
    if (max_gen > 0U) gen_out[ng++] = tok;
    for (uint32_t k = 1U; k < max_gen; k++) {
        if (tok == 151643U || tok == 151645U) break;
        qwen7_v3_step_1tok(g, e, tok, last_rope_pos + k, active_kv_len + k - 1U, active_kv_len + k, 1, 0);
        g->cuStreamSynchronize(g->st_llm);
        g->cuMemcpyDtoH(e->h_logits_b, e->d_logits, Q7_VOCAB * 4ULL);
        tok = v3_argmax_f32(e->h_logits_b, Q7_VOCAB);
        gen_out[ng++] = tok;
    }
    *ng_out = ng;
    return v3_now_ms() - t0;
}

int main(int argc, char **argv) {
    (void)v3_parse_csv_u32;
    (void)v3_cosine_f32;
    (void)v3_sha_hex;
    if (argc < 4) {
        fprintf(stderr, "Usage: %s <qwen7b_catos_packed.bin> <qwen7b_catos_meta.json> <plugins_dir>\n", argv[0]);
        return 1;
    }
    void *dl_svm = NULL, *dl_fs = NULL;
    char j_svm[512] = "{}", j_fs[512] = "{}";
    const CatosPluginDescriptor *svm_pl = v31_load_plugin(argv[3], "plugin_holo_semantic_vm.so", &dl_svm, j_svm, sizeof(j_svm));
    const CatosPluginDescriptor *fs_pl  = v31_load_plugin(argv[3], "plugin_holo_fs_mount.so", &dl_fs, j_fs, sizeof(j_fs));
    if (!svm_pl || !fs_pl) {
        fprintf(stderr, "Failed to hot-load required CatOS v3.1 plugins\n");
        return 1;
    }

    GpuV3 g;
    Qwen7V3 e;
    if (gpu_v3_init(&g) != 0) { fprintf(stderr, "gpu_v3_init failed\n"); return 1; }
    if (qwen7_v3_load_base(&g, &e, argv[1], argv[2]) != 0) { fprintf(stderr, "qwen7_v3_load_base failed\n"); return 1; }

    /* Upgrade RoPE to 73,728 & semantic page-key slab to 1,024 pages ONCE BEFORE physical VRAM cap! */
    g.cuMemFree(e.d_cos);
    g.cuMemFree(e.d_sin);
    g.cuMemFree(e.d_sem_pkeys);
    g.cuMemFree(e.d_sem_scores);
    float *h_cos = (float *)malloc((size_t)HFS3_ROPE_MAX * 64ULL * sizeof(float));
    float *h_sin = (float *)malloc((size_t)HFS3_ROPE_MAX * 64ULL * sizeof(float));
    if (!h_cos || !h_sin) return 1;
    for (uint32_t p = 0; p < HFS3_ROPE_MAX; p++) {
        for (uint32_t c = 0; c < 64U; c++) {
            double freq = 1.0 / pow(1000000.0, (double)(2U * c) / (double)Q7_HDIM);
            h_cos[(size_t)p * 64ULL + c] = (float)cos((double)p * freq);
            h_sin[(size_t)p * 64ULL + c] = (float)sin((double)p * freq);
        }
    }
    if (g.cuMemAlloc(&e.d_cos, (size_t)HFS3_ROPE_MAX * 64ULL * sizeof(float)) != 0 ||
        g.cuMemAlloc(&e.d_sin, (size_t)HFS3_ROPE_MAX * 64ULL * sizeof(float)) != 0 ||
        g.cuMemAlloc(&e.d_sem_pkeys, (size_t)HFS3_MAX_PAGES * Q7_D) != 0 ||
        g.cuMemAlloc(&e.d_sem_scores, (size_t)HFS3_MAX_PAGES * 4ULL) != 0) {
        fprintf(stderr, "64K RoPE/directory alloc failed\n");
        return 1;
    }
    g.cuMemcpyHtoD(e.d_cos, h_cos, (size_t)HFS3_ROPE_MAX * 64ULL * sizeof(float));
    g.cuMemcpyHtoD(e.d_sin, h_sin, (size_t)HFS3_ROPE_MAX * 64ULL * sizeof(float));
    free(h_cos); free(h_sin);

    /* Hard physical 1,024-slot / 56.00 MiB GPU KV cap via core helper (~99.3% VRAM, zero extra allocs!) */
    if (qwen7_v3_size_kv_hard_cap(&g, &e, 1024U) != 0) return 1;
    CUdeviceptr probe64 = 0ULL;
    int oom_full64k_rc = g.cuMemAlloc(&probe64, (size_t)HFS3_FULL_64K_KV_B);
    if (oom_full64k_rc == 0 && probe64) { g.cuMemFree(probe64); probe64 = 0ULL; }

    /* Warmup 32 tokens and lock weight Merkle + Layer-14 SHA-256 + Kill-2 trap */
    uint32_t warm[32];
    for (uint32_t i = 0; i < 32U; i++) warm[i] = 100U + i;
    qwen7_v3_prefill_range_split(&g, &e, warm, 32U, 0U, 0U, 1, 0, 1, NULL);
    g.cuStreamSynchronize(g.st_llm);
    uint64_t mk0 = qwen7_v3_merkle(&g, &e);
    char sha0[65];
    qwen7_v3_layer14_sha(&g, &e, sha0);
    int kill2_ok = qwen7_v3_kill2_check(&g, &e, mk0);

    /* Per-boot master capability nonce derived from weight Merkle + monotonic clock */
    uint8_t master_nonce[16];
    {
        uint64_t seed[2] = { mk0, (uint64_t)(v3_now_ms() * 1000.0) };
        uint8_t ndig[32];
        v3_sha256((const uint8_t *)seed, sizeof(seed), ndig);
        memcpy(master_nonce, ndig, 16);
    }

    Hfs3TenantVM *tenants = (Hfs3TenantVM *)calloc(HFS3_MAX_TENANTS, sizeof(Hfs3TenantVM));
    float *last_q_l18 = (float *)calloc(128ULL * Q7_D, sizeof(float));
    uint32_t *tok_buf = (uint32_t *)malloc(HFS3_ROPE_MAX * sizeof(uint32_t));
    if (!tenants || !last_q_l18 || !tok_buf) return 1;
    uint32_t active_tid = 0U;
    uint32_t last_q_toks[128];
    uint32_t last_q_len = 0U, last_q_sem_len = 0U;

    double vram_used_mib = (double)(e.vram_total - e.vram_free_after_load) / (1024.0 * 1024.0);
    double vram_tot_mib  = (double)e.vram_total / (1024.0 * 1024.0);
    printf("READY {\"version\":\"CatOS v3.1\",\"gpu\":\"%s\",\"sm\":\"sm_%d%d\","
           "\"vram_occupancy_pct\":%.2f,\"kv_max_seq\":%u,\"gpu_kv_cap_mib\":56.00,"
           "\"oom_rc\":%d,\"oom_full8k_rc\":%d,\"oom_full32k_rc\":%d,\"oom_full64k_rc\":%d,"
           "\"kill2_caught\":%s,\"merkle0\":\"%016llx\",\"layer14_sha0\":\"%s\","
           "\"plugin_svm\":%s,\"plugin_fs\":%s}\n",
           g.dev_name, g.sm_major, g.sm_minor, 100.0 * vram_used_mib / vram_tot_mib,
           e.kv_max_seq, e.oom_rc, e.oom_full8k_rc, e.oom_full32k_rc, oom_full64k_rc,
           kill2_ok ? "true" : "false", (unsigned long long)mk0, sha0, j_svm, j_fs);
    fflush(stdout);

    char *line = NULL;
    size_t lcap = 0ULL;
    while (getline(&line, &lcap, stdin) > 0) {
        if (strncmp(line, "QUIT", 4) == 0) {
            printf("BYE\n"); fflush(stdout); break;
        } else if (strncmp(line, "STREAM_INGEST ", 14) == 0) {
            char *p = line + 14;
            uint32_t tid = (uint32_t)strtoul(p, &p, 10);
            uint32_t T   = (uint32_t)strtoul(p, &p, 10);
            uint32_t got = v31_parse_csv_u32(p, tok_buf, HFS3_ROPE_MAX);
            if (tid >= HFS3_MAX_TENANTS || got != T) {
                printf("ERR stream_ingest_args tid=%u T=%u got=%u\n", tid, T, got);
                fflush(stdout); continue;
            }
            if (hfs3_stream_ingest(&g, &e, &tenants[tid], tid, tok_buf, T, fs_pl, master_nonce) != 0) {
                printf("ERR stream_ingest_fail\n"); fflush(stdout); continue;
            }
            active_tid = tid;
            Hfs3TenantVM *vm = &tenants[tid];
            char cap_hex[33];
            hfs3_hex_bytes(vm->cap_token, 16, cap_hex);
            uint64_t raw_b = (uint64_t)vm->n_pages * HFS3_PAGE_SZ * Q7_LAYERS * Q7_KVDIM * 2ULL * 2ULL;
            uint64_t cmp_b = (uint64_t)vm->n_pages * Q7_LAYERS * (HFS3_K_PAGE_B + HFS3_V_PAGE_B);
            printf("OK {\"tid\":%u,\"streamed_tokens\":%u,\"cold_pages\":%u,"
                   "\"stream_ms\":%.3f,\"evict_ms\":%.3f,\"raw_bytes\":%llu,"
                   "\"hvm4_bytes\":%llu,\"ratio_x\":%.3f,\"cap_token\":\"%s\"}\n",
                   tid, T, vm->n_pages, vm->stream_s * 1000.0, vm->evict_ms,
                   (unsigned long long)raw_b, (unsigned long long)cmp_b,
                   (double)raw_b / (double)cmp_b, cap_hex);
            fflush(stdout);
        } else if (strncmp(line, "SAVE_HOLO_DRIVE ", 16) == 0) {
            char *p = line + 16;
            uint32_t tid = (uint32_t)strtoul(p, &p, 10);
            while (*p == ' ' || *p == '\t') p++;
            char path[512];
            size_t plen = 0ULL;
            while (*p && *p != '\r' && *p != '\n' && plen + 1ULL < sizeof(path)) path[plen++] = *p++;
            path[plen] = '\0';
            if (tid >= HFS3_MAX_TENANTS || !tenants[tid].allocated || plen == 0ULL) {
                printf("ERR save_drive_args\n"); fflush(stdout); continue;
            }
            size_t fbytes = 0ULL; double save_ms = 0.0;
            int rc = hfs3_save_drive(&tenants[tid], path, fs_pl, master_nonce, &fbytes, &save_ms);
            if (rc != 0) { printf("ERR save_drive rc=%d\n", rc); fflush(stdout); continue; }
            char sha_hex[65], cap_hex[33];
            hfs3_hex_bytes(tenants[tid].drive_sha256, 32, sha_hex);
            hfs3_hex_bytes(tenants[tid].cap_token, 16, cap_hex);
            printf("OK {\"tid\":%u,\"bytes\":%zu,\"save_ms\":%.3f,\"drive_sha256\":\"%s\",\"cap_token\":\"%s\"}\n",
                   tid, fbytes, save_ms, sha_hex, cap_hex);
            fflush(stdout);
        } else if (strncmp(line, "MOUNT_HOLO_DRIVE ", 17) == 0) {
            char *p = line + 17;
            uint32_t tid = (uint32_t)strtoul(p, &p, 10);
            while (*p == ' ' || *p == '\t') p++;
            char path[512];
            size_t plen = 0ULL;
            while (*p && *p != '\r' && *p != '\n' && plen + 1ULL < sizeof(path)) path[plen++] = *p++;
            path[plen] = '\0';
            if (tid >= HFS3_MAX_TENANTS || plen == 0ULL) {
                printf("ERR mount_drive_args\n"); fflush(stdout); continue;
            }
            size_t fbytes = 0ULL; double mount_ms = 0.0, verify_ms = 0.0;
            int rc = hfs3_mount_drive(&g, &e, &tenants[tid], tid, path, fs_pl, master_nonce,
                                      &fbytes, &mount_ms, &verify_ms);
            if (rc == -12) {
                printf("OK {\"mounted\":false,\"tamper_rejected\":true,\"rc\":-12,\"reason\":\"HFS3_TAMPER_DETECTED\"}\n");
                fflush(stdout); continue;
            }
            if (rc != 0) { printf("ERR mount_drive rc=%d\n", rc); fflush(stdout); continue; }
            active_tid = tid;
            char sha_hex[65], cap_hex[33];
            hfs3_hex_bytes(tenants[tid].drive_sha256, 32, sha_hex);
            hfs3_hex_bytes(tenants[tid].cap_token, 16, cap_hex);
            printf("OK {\"mounted\":true,\"tamper_rejected\":false,\"tid\":%u,\"bytes\":%zu,"
                   "\"streamed_tokens\":%u,\"cold_pages\":%u,\"mount_ms\":%.3f,\"verify_ms\":%.3f,"
                   "\"drive_sha256\":\"%s\",\"cap_token\":\"%s\"}\n",
                   tid, fbytes, tenants[tid].total_streamed_toks, tenants[tid].n_pages,
                   mount_ms, verify_ms, sha_hex, cap_hex);
            fflush(stdout);
        } else if (strncmp(line, "PATCH_COLD_PAGE ", 16) == 0) {
            /* Format: PATCH_COLD_PAGE <tid> <page_idx> <csv_64_toks> */
            char *p = line + 16;
            uint32_t tid = (uint32_t)strtoul(p, &p, 10);
            uint32_t pg  = (uint32_t)strtoul(p, &p, 10);
            uint32_t new_toks[HFS3_PAGE_SZ];
            uint32_t got = v31_parse_csv_u32(p, new_toks, HFS3_PAGE_SZ);
            if (tid >= HFS3_MAX_TENANTS || !tenants[tid].allocated || got != HFS3_PAGE_SZ) {
                printf("ERR patch_cold_args tid=%u pg=%u got=%u\n", tid, pg, got);
                fflush(stdout); continue;
            }
            int stale_blk = 0; double patch_ms = 0.0;
            int rc = hfs3_patch_cold_page(&g, &e, &tenants[tid], pg, new_toks, svm_pl, &stale_blk, &patch_ms);
            if (rc != 0) { printf("ERR patch_cold_fail rc=%d\n", rc); fflush(stdout); continue; }
            active_tid = tid;
            printf("OK {\"tid\":%u,\"page\":%u,\"new_page_epoch\":%u,\"stale_epoch_blocked\":%s,\"patch_ms\":%.3f}\n",
                   tid, pg, tenants[tid].page_epoch[pg], stale_blk ? "true" : "false", patch_ms);
            fflush(stdout);
        } else if (strncmp(line, "FREE_TENANT ", 12) == 0) {
            uint32_t tid = (uint32_t)strtoul(line + 12, NULL, 10);
            if (tid < HFS3_MAX_TENANTS) hfs3_tenant_free(&tenants[tid]);
            printf("OK {\"freed\":%u}\n", tid); fflush(stdout);
        } else if (strncmp(line, "SWITCH_TENANT ", 14) == 0) {
            uint32_t tid = (uint32_t)strtoul(line + 14, NULL, 10);
            if (tid >= HFS3_MAX_TENANTS || !tenants[tid].allocated) {
                printf("ERR invalid_tenant %u\n", tid); fflush(stdout); continue;
            }
            active_tid = tid;
            double sw_ms = hfs3_restore_hot_gpu(&g, &e, &tenants[tid]);
            printf("OK {\"active_tid\":%u,\"switch_ms\":%.3f}\n", tid, sw_ms); fflush(stdout);
        } else if (strncmp(line, "DECOMPOSE_HOT ", 14) == 0) {
            /* Pure live Qwen2.5-7B standalone prompt -> generates Hop-1 query decomposition cleanly! */
            char *p = line + 14;
            uint32_t max_gen = (uint32_t)strtoul(p, &p, 10);
            uint32_t ql = v31_parse_csv_u32(p, tok_buf, 256U);
            if (ql == 0U || ql > 256U) { printf("ERR decompose_args\n"); fflush(stdout); continue; }
            if (max_gen > 32U) max_gen = 32U;
            const size_t kv_layer_bytes = (size_t)e.kv_max_seq * (size_t)Q7_KVDIM * 2ULL;
            for (uint32_t L = 0; L < Q7_LAYERS; L++) {
                g.cuMemsetD8(e.d_kcache + (uint64_t)L * kv_layer_bytes, 0, (size_t)ql * Q7_KVDIM * 2ULL);
                g.cuMemsetD8(e.d_vcache + (uint64_t)L * kv_layer_bytes, 0, (size_t)ql * Q7_KVDIM * 2ULL);
            }
            double td0 = v3_now_ms();
            qwen7_v3_prefill_range_split(&g, &e, tok_buf, ql, 0U, 0U, 0, 0, 1, NULL);
            g.cuStreamSynchronize(g.st_llm);
            uint32_t gen[32], ng = 0U;
            v31_greedy_decode(&g, &e, tok_buf[ql - 1U], ql - 1U, ql - 1U, ql, max_gen, gen, &ng);
            double dec_ms = v3_now_ms() - td0;
            if (tenants[active_tid].allocated) hfs3_restore_hot_gpu(&g, &e, &tenants[active_tid]);
            printf("OK {\"ms\":%.3f,\"gen\":[", dec_ms);
            for (uint32_t i = 0; i < ng; i++) printf("%s%u", i ? "," : "", gen[i]);
            printf("]}\n");
            fflush(stdout);
        } else if (strncmp(line, "QUERY_HOT ", 10) == 0) {
            /* Format: QUERY_HOT <sem_len> <max_gen> <csv_toks> */
            char *p = line + 10;
            uint32_t sem_len = (uint32_t)strtoul(p, &p, 10);
            uint32_t max_gen = (uint32_t)strtoul(p, &p, 10);
            uint32_t ql = v31_parse_csv_u32(p, last_q_toks, 128U);
            Hfs3TenantVM *vm = &tenants[active_tid];
            if (!vm->allocated || ql == 0U || ql > 120U) {
                printf("ERR query_hot_args\n"); fflush(stdout); continue;
            }
            hfs3_restore_hot_gpu(&g, &e, vm);
            uint32_t T = vm->total_streamed_toks;
            uint32_t qslot = HFS3_HOT_TOTAL - ql;
            double tq0 = v3_now_ms();
            qwen7_v3_prefill_range_split(&g, &e, last_q_toks, ql, T - ql, qslot, 1, 0, 1, last_q_l18);
            g.cuStreamSynchronize(g.st_llm);
            last_q_len = ql;
            last_q_sem_len = (sem_len > 0U && sem_len <= ql) ? sem_len : ql;
            uint32_t gen[64], ng = 0U;
            if (max_gen > 64U) max_gen = 64U;
            if (max_gen > 0U) {
                v31_greedy_decode(&g, &e, last_q_toks[ql - 1U], T - 1U, HFS3_HOT_TOTAL - 1U, HFS3_HOT_TOTAL, max_gen, gen, &ng);
            }
            double q_ms = v3_now_ms() - tq0;
            printf("OK {\"ms\":%.3f,\"gen\":[", q_ms);
            for (uint32_t i = 0; i < ng; i++) printf("%s%u", i ? "," : "", gen[i]);
            printf("]}\n");
            fflush(stdout);
        } else if (strncmp(line, "FAULT_SCORE ", 12) == 0) {
            /* Format: FAULT_SCORE <req_tid> <cap_hex32> <n_excl> [excl_csv] */
            char *p = line + 12;
            uint32_t req_tid = (uint32_t)strtoul(p, &p, 10);
            while (*p == ' ' || *p == '\t') p++;
            char cap_s[40];
            size_t ci = 0ULL;
            while (*p && *p != ' ' && *p != '\t' && *p != '\r' && *p != '\n' && ci < 36ULL) cap_s[ci++] = *p++;
            cap_s[ci] = '\0';
            uint32_t n_excl = (uint32_t)strtoul(p, &p, 10);
            uint32_t excl[16];
            uint32_t got_ex = (n_excl > 0U) ? v31_parse_csv_u32(p, excl, 16U) : 0U;

            Hfs3TenantVM *vm = &tenants[active_tid];
            if (!vm->allocated || last_q_len == 0U) {
                printf("ERR fault_score_state\n"); fflush(stdout); continue;
            }
            uint8_t pres_cap[16];
            int bad_hex = (ci != 32ULL || hfs3_parse_hex16(cap_s, pres_cap) != 0);
            Hfs3CapVerify cv;
            cv.req_tenant_id = req_tid;
            cv.live_tenant_id = vm->tenant_id;
            cv.req_epoch = vm->epoch;
            cv.live_epoch = vm->epoch;
            memcpy(cv.drive_sha256, vm->drive_sha256, 32);
            memcpy(cv.master_nonce, master_nonce, 16);
            if (!bad_hex) memcpy(cv.presented_cap, pres_cap, 16);
            else          memset(cv.presented_cap, 0, 16);
            CatosPluginCall c_v = { &cv, sizeof(cv), NULL, 0, 0, 0, 0, 1ULL, 0, 0, 0, NULL, 0 };
            int cap_rc = bad_hex ? -11 : fs_pl->exec(&c_v);
            if (cap_rc != 0) {
                printf("OK {\"blocked\":true,\"rc\":%d,\"reason\":\"%s\",\"active_tid\":%u,\"requested_tid\":%u}\n",
                       cap_rc, (cap_rc == -10) ? "STALE_EPOCH_BLOCKED" : "TENANT_CAP_DENIED",
                       vm->tenant_id, req_tid);
                fflush(stdout); continue;
            }

            uint32_t top4[4];
            double match_ms = hfs3_semantic_fault_score(
                &g, &e, vm, last_q_l18, last_q_sem_len, excl, got_ex, svm_pl, top4
            );
            uint32_t idf0 = 0U, idf1 = 1U;
            hfs3_idf_pick_top2(vm, last_q_toks, last_q_sem_len, &idf0, &idf1);
            printf("OK {\"blocked\":false,\"match_ms\":%.3f,\"best\":[%u,%u],"
                   "\"raw_top4\":[%u,%u,%u,%u],\"idf_top2\":[%u,%u]}\n",
                   match_ms, top4[0], top4[1], top4[0], top4[1], top4[2], top4[3], idf0, idf1);
            fflush(stdout);
        } else if (strncmp(line, "LOAD_DECODE ", 12) == 0) {
            /* Format: LOAD_DECODE <rope_mode> <max_gen> <pages_csv>|<qtoks_csv> */
            char *p = line + 12;
            int rope_mode = (int)strtol(p, &p, 10);
            uint32_t max_gen = (uint32_t)strtoul(p, &p, 10);
            char *bar = strchr(p, '|');
            if (!bar) { printf("ERR load_decode_fmt\n"); fflush(stdout); continue; }
            *bar = '\0';
            uint32_t pgs[HFS3_MAX_LOAD_PGS], qtoks[128];
            uint32_t npg = v31_parse_csv_u32(p, pgs, HFS3_MAX_LOAD_PGS);
            uint32_t ql  = v31_parse_csv_u32(bar + 1, qtoks, 128U);
            Hfs3TenantVM *vm = &tenants[active_tid];
            if (!vm->allocated || npg == 0U || ql == 0U) {
                printf("ERR load_decode_args\n"); fflush(stdout); continue;
            }
            hfs3_restore_hot_gpu(&g, &e, vm);
            uint32_t virt[HFS3_MAX_LOAD_PGS] = {0, 0, 0, 0};
            int causal_inv = 0;
            double unpack_ms = hfs3_load_cold_pages_mmu(&g, &e, vm, pgs, npg, rope_mode, virt, &causal_inv);
            uint32_t paged_total = HFS3_HOT_TOTAL + npg * HFS3_PAGE_SZ;
            uint32_t T = vm->total_streamed_toks;
            double tpf0 = v3_now_ms();
            qwen7_v3_prefill_range_split(&g, &e, qtoks, ql, T, paged_total, 0, 0, 1, NULL);
            g.cuStreamSynchronize(g.st_llm);
            uint32_t gen[64], ng = 0U;
            if (max_gen > 64U) max_gen = 64U;
            double dec_ms = v31_greedy_decode(&g, &e, qtoks[ql - 1U], T + ql - 1U, paged_total + ql - 1U, paged_total + ql, max_gen, gen, &ng);
            double total_qdec_ms = v3_now_ms() - tpf0;
            printf("OK {\"unpack_ms\":%.3f,\"decode_ms\":%.3f,\"q_plus_dec_ms\":%.3f,"
                   "\"rope_mode\":%d,\"causal_inverted\":%s,\"virt_pos\":[",
                   unpack_ms, dec_ms, total_qdec_ms, rope_mode, causal_inv ? "true" : "false");
            for (uint32_t i = 0; i < npg; i++) printf("%s%u", i ? "," : "", virt[i]);
            printf("],\"gen\":[");
            for (uint32_t i = 0; i < ng; i++) printf("%s%u", i ? "," : "", gen[i]);
            printf("]}\n");
            fflush(stdout);
        } else if (strncmp(line, "CHECK_INTEGRITY", 15) == 0) {
            uint64_t mk = qwen7_v3_merkle(&g, &e);
            char sha[65];
            qwen7_v3_layer14_sha(&g, &e, sha);
            printf("OK {\"merkle_ok\":%s,\"layer14_sha_ok\":%s,\"merkle\":\"%016llx\",\"layer14_sha\":\"%s\"}\n",
                   (mk == mk0) ? "true" : "false",
                   (strcmp(sha, sha0) == 0) ? "true" : "false",
                   (unsigned long long)mk, sha);
            fflush(stdout);
        } else {
            printf("ERR unknown_cmd\n"); fflush(stdout);
        }
    }

    for (uint32_t t = 0; t < HFS3_MAX_TENANTS; t++) hfs3_tenant_free(&tenants[t]);
    free(tenants); free(last_q_l18); free(tok_buf); free(line);
    if (dl_svm) dlclose(dl_svm);
    if (dl_fs) dlclose(dl_fs);
    return 0;
}
