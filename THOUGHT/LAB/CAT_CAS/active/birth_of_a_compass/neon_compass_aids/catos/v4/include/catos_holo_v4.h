#ifndef CATOS_HOLO_V4_H
#define CATOS_HOLO_V4_H

/*
 * catos_holo_v4.h - CatOS v4.0 Model-Independent Binary ".holo" v4 ("HFS4") Specification
 * & Complex-Phase Torus (T^128) Associative Memory Layout.
 *
 * Design principles:
 *   - 100% model-independent permanent memory (text/code pages, file headers, epochs,
 *     Merkle SHA-256 tree, Complex-Phase Torus phasors, relational edges, verified episodes).
 *   - Optional model_id-tagged accelerator slots (EigenBuddy weights, LoRA adapters, KV caches)
 *     so swapping models (35B MoE, 27B, 2B, headless) never breaks or loses a drive.
 *   - Lazy mmap mounting + per-page SHA-256 verification (1-bit tamper rejection rc=-12).
 *   - Keyed 128-bit SHA-256 workspace capability tokens (rc=-11) & Anti-Ghost epochs (rc=-10).
 *   - Pure C11, zero AVX/AVX2/BMI1/BMI2 assumptions (5900X, Phenom II, any x86-64).
 */

#include <stddef.h>
#include <stdint.h>

#define HFS4_MAGIC_U32            0x34534648U /* "HFS4" little-endian */
#define HFS4_VERSION              4U
#define HFS4_TORUS_DIM            128U        /* 128 complex unit-circle phases on T^128 */
#define HFS4_BRIDGE_TAG           "CATOS_HFS4_TOR1"

/* Fail-closed return codes (consistent with CatOS v3.1 ABI) */
#define HFS4_OK                   0
#define HFS4_ERR_IO               (-1)
#define HFS4_ERR_ARG              (-2)
#define HFS4_STALE_EPOCH_BLOCKED  (-10)
#define HFS4_TENANT_CAP_DENIED    (-11)
#define HFS4_TAMPER_DETECTED      (-12)

/* Fixed 128-byte binary header at file offset 0 */
typedef struct {
    uint32_t magic;              /* HFS4_MAGIC_U32 */
    uint32_t version;            /* HFS4_VERSION */
    uint32_t tenant_id;          /* Workspace / tenant owner id */
    uint32_t drive_epoch;        /* Monotonic drive revision counter */
    uint32_t n_pages;            /* Permanent text/code pages */
    uint32_t torus_dim;          /* HFS4_TORUS_DIM (128) */
    uint32_t n_edges;            /* Bound complex-phase relational edges */
    uint32_t n_episodes;         /* Verified episode count (JSONL section) */
    uint32_t n_model_slots;      /* Optional model-tagged accelerator slots */
    uint32_t flags;              /* Reserved bitmask (0) */
    uint64_t pages_meta_off;     /* Offset to Hfs4PageEntry[n_pages] */
    uint64_t pages_data_off;     /* Offset to raw UTF-8/ASCII page text blob */
    uint64_t edges_off;          /* Offset to Hfs4TorusEdge[n_edges] */
    uint64_t episodes_off;       /* Offset to verified episodes UTF-8 JSONL */
    uint64_t episodes_bytes;     /* Length of episodes section */
    uint64_t slots_off;          /* Offset to model-tagged accelerator slots */
    uint64_t total_file_bytes;   /* Total exact file size */
    uint8_t  merkle_root[32];    /* SHA-256 Merkle root over all page leaf hashes */
    char     bridge_tag[16];     /* "CATOS_HFS4_TOR1" */
} Hfs4Header;

/* Per-page fixed metadata entry (stored contiguously at pages_meta_off) */
typedef struct {
    uint32_t page_id;            /* 0..n_pages-1 */
    uint32_t page_epoch;         /* Current committed page epoch */
    uint32_t valid_epoch;        /* Minimum valid epoch (Anti-Ghost guard) */
    uint32_t tenant_id;          /* Tenant owner id */
    uint64_t text_off;           /* Offset relative to pages_data_off */
    uint32_t text_bytes;         /* Exact byte length of page text */
    uint32_t line_start;         /* Source file 1-based start line */
    uint32_t line_end;           /* Source file 1-based end line */
    float    credit_re;          /* Phase-interference credit real component */
    float    credit_im;          /* Phase-interference credit imag component */
    float    credit_score;       /* Bounded [-1.0, +1.0] verified credit boost */
    uint8_t  page_sha256[32];    /* SHA-256 of raw page text bytes */
    int16_t  phase_q15[HFS4_TORUS_DIM]; /* Quantized angles in (-pi, pi] scaled by 32767/pi */
    char     rel_path[128];      /* File path metadata embedded with every page */
} Hfs4PageEntry;

/* Complex-phase relational edge bound on T^128: (subject * relation * shift(object)) -> page_id */
typedef struct {
    uint32_t page_id;
    uint32_t epoch;
    int16_t  bound_q15[HFS4_TORUS_DIM];
    char     subj[48];
    char     rel[32];
    char     obj[48];
} Hfs4TorusEdge;

/* Query result returned by C hybrid Torus + IDF + credit scorer */
typedef struct {
    uint32_t page_id;
    float    total_score;
    float    torus_score;
    float    idf_score;
    float    credit_score;
} Hfs4ScoreHit;

/* CatOS v4.2 additive zero-AVX C11 phase-numeric, log-scale & batch similarity exports */
int hfs4_torus_encode_numeric_phases(
    const double *vals, uint32_t n_vals,
    const uint32_t *bases, uint32_t n_bases,
    int16_t phase_q15_out[HFS4_TORUS_DIM]
);

int hfs4_torus_encode_log_phases(
    const double *vals, uint32_t n_vals,
    double scale,
    int16_t phase_q15_out[HFS4_TORUS_DIM]
);

int hfs4_torus_batch_similarity(
    const int16_t query_phase[HFS4_TORUS_DIM],
    const int16_t *page_phases,
    uint32_t n_pages,
    float *sims_out
);

uint32_t hfs4_tokenize_hashes(
    const char *text, size_t len,
    uint64_t *hashes_out, uint32_t max_toks
);

#endif /* CATOS_HOLO_V4_H */
