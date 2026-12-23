/*
 * plugin_holo_fs_mount.c - CatOS v3.1 (V34) Hot-Loadable Dynamic Plugin #6:
 *   Portable Binary `.holo` v3 Cognitive Drive ("HFS3") Integrity Verifier &
 *   Keyed SHA-256 Multi-Tenant Capability / Anti-Ghost Epoch Guard.
 *
 * Operations via CatosPluginCall (call->param3):
 *   - op 0 (HFS3_OP_MINT_CAP):
 *       in_buf  = Hfs3CapReq (tenant_id, epoch, drive_sha256[32], master_nonce[16])
 *       out_buf = uint8_t[16] keyed SHA-256 capability token
 *   - op 1 (HFS3_OP_VERIFY_CAP):
 *       in_buf  = Hfs3CapVerify (req_tid, live_tid, req_epoch, live_epoch,
 *                                drive_sha256[32], master_nonce[16], presented_cap[16])
 *       Returns: 0 (ALLOW), -11 (TENANT_CAP_DENIED), or -10 (STALE_EPOCH_BLOCKED)
 *   - op 2 (HFS3_OP_VERIFY_IMAGE):
 *       in_buf  = raw binary `.holo` v3 ("HFS3") image bytes, in_bytes = total file length
 *       out_buf = optional uint8_t[32] computed payload SHA-256
 *       Returns: 0 (VERIFIED) or -12 (HFS3_TAMPER_DETECTED)
 *
 * Zero AVX/AVX2/BMI1/BMI2 (AMD Phenom safe!), pure C11, pure 7-bit ASCII, exports catos_plugin_describe().
 */
#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "../include/catos_plugin_abi.h"

#define HFS3_MAGIC_U32 0x33534648U /* "HFS3" little-endian */
#define HFS3_VERSION   3U

typedef struct {
    uint32_t magic;
    uint32_t version;
    uint32_t tenant_id;
    uint32_t epoch;
    uint32_t n_pages;
    uint32_t total_streamed_toks;
    uint32_t k_sub;
    uint32_t page_sz;
    uint32_t hot_total;
    uint32_t kv_dim;
    uint32_t n_layers;
    uint32_t d_model;
    uint64_t payload_bytes;
    uint64_t reserved0;
    uint8_t  payload_sha256[32];
    uint8_t  neo_bridge_tag[16];
    uint8_t  reserved1[16];
} Hfs3FileHdr;

typedef struct {
    uint32_t tenant_id;
    uint32_t epoch;
    uint8_t  drive_sha256[32];
    uint8_t  master_nonce[16];
} Hfs3CapReq;

typedef struct {
    uint32_t req_tenant_id;
    uint32_t live_tenant_id;
    uint32_t req_epoch;
    uint32_t live_epoch;
    uint8_t  drive_sha256[32];
    uint8_t  master_nonce[16];
    uint8_t  presented_cap[16];
} Hfs3CapVerify;

static double hfs_now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

static const uint32_t HFS_SHA_K[64] = {
    0x428a2f98U,0x71374491U,0xb5c0fbcfU,0xe9b5dba5U,0x3956c25bU,0x59f111f1U,0x923f82a4U,0xab1c5ed5U,
    0xd807aa98U,0x12835b01U,0x243185beU,0x550c7dc3U,0x72be5d74U,0x80deb1feU,0x9bdc06a7U,0xc19bf174U,
    0xe49b69c1U,0xefbe4786U,0x0fc19dc6U,0x240ca1ccU,0x2de92c6fU,0x4a7484aaU,0x5cb0a9dcU,0x76f988daU,
    0x983e5152U,0xa831c66dU,0xb00327c8U,0xbf597fc7U,0xc6e00bf3U,0xd5a79147U,0x06ca6351U,0x14292967U,
    0x27b70a85U,0x2e1b2138U,0x4d2c6dfcU,0x53380d13U,0x650a7354U,0x766a0abbU,0x81c2c92eU,0x92722c85U,
    0xa2bfe8a1U,0xa81a664bU,0xc24b8b70U,0xc76c51a3U,0xd192e819U,0xd6990624U,0xf40e3585U,0x106aa070U,
    0x19a4c116U,0x1e376c08U,0x2748774cU,0x34b0bcb5U,0x391c0cb3U,0x4ed8aa4aU,0x5b9cca4fU,0x682e6ff3U,
    0x748f82eeU,0x78a5636fU,0x84c87814U,0x8cc70208U,0x90befffaU,0xa4506cebU,0xbef9a3f7U,0xc67178f2U
};

static inline uint32_t hfs_ror32(uint32_t x, uint32_t n) {
    return (x >> n) | (x << (32U - n));
}

static void hfs_sha_blk(uint32_t st[8], const uint8_t b[64]) {
    uint32_t w[64];
    for (int i = 0; i < 16; i++) {
        w[i] = ((uint32_t)b[4 * i] << 24) | ((uint32_t)b[4 * i + 1] << 16) |
               ((uint32_t)b[4 * i + 2] << 8) | (uint32_t)b[4 * i + 3];
    }
    for (int i = 16; i < 64; i++) {
        uint32_t s0 = hfs_ror32(w[i - 15], 7) ^ hfs_ror32(w[i - 15], 18) ^ (w[i - 15] >> 3);
        uint32_t s1 = hfs_ror32(w[i - 2], 17) ^ hfs_ror32(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = st[0], bb = st[1], c = st[2], d = st[3];
    uint32_t e = st[4], f = st[5], g = st[6], h = st[7];
    for (int i = 0; i < 64; i++) {
        uint32_t S1 = hfs_ror32(e, 6) ^ hfs_ror32(e, 11) ^ hfs_ror32(e, 25);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t t1 = h + S1 + ch + HFS_SHA_K[i] + w[i];
        uint32_t S0 = hfs_ror32(a, 2) ^ hfs_ror32(a, 13) ^ hfs_ror32(a, 22);
        uint32_t maj = (a & bb) ^ (a & c) ^ (bb & c);
        uint32_t t2 = S0 + maj;
        h = g; g = f; f = e; e = d + t1;
        d = c; c = bb; bb = a; a = t1 + t2;
    }
    st[0] += a; st[1] += bb; st[2] += c; st[3] += d;
    st[4] += e; st[5] += f; st[6] += g; st[7] += h;
}

static void hfs_sha256(const uint8_t *buf, size_t len, uint8_t out[32]) {
    uint32_t st[8] = {
        0x6a09e667U,0xbb67ae85U,0x3c6ef372U,0xa54ff53aU,
        0x510e527fU,0x9b05688cU,0x1f83d9abU,0x5be0cd19U
    };
    size_t pos = 0ULL;
    while (pos + 64ULL <= len) {
        hfs_sha_blk(st, buf + pos);
        pos += 64ULL;
    }
    uint8_t blk[64];
    size_t rem = len - pos;
    if (rem > 0ULL) memcpy(blk, buf + pos, rem);
    blk[rem++] = 0x80U;
    if (rem > 56ULL) {
        memset(blk + rem, 0, 64ULL - rem);
        hfs_sha_blk(st, blk);
        rem = 0ULL;
    }
    memset(blk + rem, 0, 56ULL - rem);
    uint64_t bitlen = (uint64_t)len * 8ULL;
    for (int j = 7; j >= 0; j--) blk[56 + (7 - j)] = (uint8_t)((bitlen >> (j * 8)) & 0xFFU);
    hfs_sha_blk(st, blk);
    for (int k = 0; k < 8; k++) {
        out[4 * k]     = (uint8_t)(st[k] >> 24);
        out[4 * k + 1] = (uint8_t)(st[k] >> 16);
        out[4 * k + 2] = (uint8_t)(st[k] >> 8);
        out[4 * k + 3] = (uint8_t)(st[k] & 0xFFU);
    }
}

static int ct_memeq(const uint8_t *a, const uint8_t *b, size_t n) {
    uint8_t diff = 0U;
    for (size_t i = 0; i < n; i++) diff |= (uint8_t)(a[i] ^ b[i]);
    return diff == 0U;
}

static void hfs_compute_cap(const Hfs3CapReq *req, uint8_t out_cap[16]) {
    uint8_t msg[80];
    static const char dom[16] = "HFS3_CAP_V31___";
    memcpy(msg, dom, 16);
    uint32_t tid = req->tenant_id;
    uint32_t ep  = req->epoch;
    msg[16] = (uint8_t)(tid & 0xFFU);
    msg[17] = (uint8_t)((tid >> 8) & 0xFFU);
    msg[18] = (uint8_t)((tid >> 16) & 0xFFU);
    msg[19] = (uint8_t)((tid >> 24) & 0xFFU);
    msg[20] = (uint8_t)(ep & 0xFFU);
    msg[21] = (uint8_t)((ep >> 8) & 0xFFU);
    msg[22] = (uint8_t)((ep >> 16) & 0xFFU);
    msg[23] = (uint8_t)((ep >> 24) & 0xFFU);
    memcpy(msg + 24, req->drive_sha256, 32);
    memcpy(msg + 56, req->master_nonce, 16);
    memset(msg + 72, 0x5A, 8);
    uint8_t dig[32];
    hfs_sha256(msg, sizeof(msg), dig);
    memcpy(out_cap, dig, 16);
}

static int hfs_exec(CatosPluginCall *call) {
    if (!call) return -1;
    if (call->param3 == 0ULL) {
        if (!call->in_buf || call->in_bytes < sizeof(Hfs3CapReq) || !call->out_buf || call->out_bytes < 16ULL) {
            return -2;
        }
        Hfs3CapReq req;
        memcpy(&req, call->in_buf, sizeof(req));
        hfs_compute_cap(&req, (uint8_t *)call->out_buf);
        return 0;
    } else if (call->param3 == 1ULL) {
        if (!call->in_buf || call->in_bytes < sizeof(Hfs3CapVerify)) return -2;
        Hfs3CapVerify v;
        memcpy(&v, call->in_buf, sizeof(v));
        if (v.req_tenant_id != v.live_tenant_id) return -11;
        if (v.req_epoch != v.live_epoch) return -10;
        Hfs3CapReq exp_req;
        exp_req.tenant_id = v.live_tenant_id;
        exp_req.epoch = v.live_epoch;
        memcpy(exp_req.drive_sha256, v.drive_sha256, 32);
        memcpy(exp_req.master_nonce, v.master_nonce, 16);
        uint8_t exp_cap[16];
        hfs_compute_cap(&exp_req, exp_cap);
        if (!ct_memeq(exp_cap, v.presented_cap, 16)) return -11;
        return 0;
    } else if (call->param3 == 2ULL) {
        if (!call->in_buf || call->in_bytes < sizeof(Hfs3FileHdr)) return -12;
        double t0 = hfs_now_ms();
        Hfs3FileHdr hdr;
        memcpy(&hdr, call->in_buf, sizeof(hdr));
        if (hdr.magic != HFS3_MAGIC_U32 || hdr.version != HFS3_VERSION) return -12;
        if (sizeof(Hfs3FileHdr) + hdr.payload_bytes != call->in_bytes) return -12;
        const uint8_t *pay = (const uint8_t *)call->in_buf + sizeof(Hfs3FileHdr);
        uint8_t dig[32];
        hfs_sha256(pay, (size_t)hdr.payload_bytes, dig);
        call->metric2 = hfs_now_ms() - t0;
        if (call->out_buf && call->out_bytes >= 32ULL) memcpy(call->out_buf, dig, 32);
        if (!ct_memeq(dig, hdr.payload_sha256, 32)) return -12;
        return 0;
    }
    return -3;
}

static int hfs_self_test(char *json_out, size_t cap) {
    const size_t pay_len = 65536ULL;
    size_t img_len = sizeof(Hfs3FileHdr) + pay_len;
    uint8_t *img = (uint8_t *)calloc(img_len, 1ULL);
    if (!img) return 1;
    uint32_t rng = 0x3401FACEU;
    for (size_t i = 0; i < pay_len; i++) {
        rng = rng * 1664525U + 1013904223U;
        img[sizeof(Hfs3FileHdr) + i] = (uint8_t)(rng >> 24);
    }
    Hfs3FileHdr hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.magic = HFS3_MAGIC_U32;
    hdr.version = HFS3_VERSION;
    hdr.tenant_id = 1U;
    hdr.epoch = 3U;
    hdr.n_pages = 8U;
    hdr.total_streamed_toks = 1088U;
    hdr.k_sub = 16U;
    hdr.page_sz = 64U;
    hdr.hot_total = 576U;
    hdr.kv_dim = 512U;
    hdr.n_layers = 28U;
    hdr.d_model = 3584U;
    hdr.payload_bytes = pay_len;
    memcpy(hdr.neo_bridge_tag, "CATOS_HFS3_NEO1", 16);
    hfs_sha256(img + sizeof(Hfs3FileHdr), pay_len, hdr.payload_sha256);
    memcpy(img, &hdr, sizeof(hdr));

    uint8_t dig_out[32];
    CatosPluginCall c_img = { img, img_len, dig_out, 32ULL, 0, 0, 0, 2ULL, 0, 0, 0, NULL, 0 };
    int rc_valid_img = hfs_exec(&c_img);
    double verify_ms = c_img.metric2;

    /* 1-bit tamper check MUST fail closed with -12 */
    img[sizeof(Hfs3FileHdr) + 12345ULL] ^= 0x01U;
    int rc_tamper = hfs_exec(&c_img);
    img[sizeof(Hfs3FileHdr) + 12345ULL] ^= 0x01U;

    /* Mint & verify keyed SHA-256 tenant capability token */
    Hfs3CapReq creq;
    memset(&creq, 0, sizeof(creq));
    creq.tenant_id = 1U;
    creq.epoch = 3U;
    memcpy(creq.drive_sha256, hdr.payload_sha256, 32);
    for (int i = 0; i < 16; i++) creq.master_nonce[i] = (uint8_t)(0xA0 + i);
    uint8_t cap_tok[16];
    CatosPluginCall c_mint = { &creq, sizeof(creq), cap_tok, 16ULL, 0, 0, 0, 0ULL, 0, 0, 0, NULL, 0 };
    int rc_mint = hfs_exec(&c_mint);

    Hfs3CapVerify cv;
    memset(&cv, 0, sizeof(cv));
    cv.req_tenant_id = 1U; cv.live_tenant_id = 1U;
    cv.req_epoch = 3U; cv.live_epoch = 3U;
    memcpy(cv.drive_sha256, hdr.payload_sha256, 32);
    memcpy(cv.master_nonce, creq.master_nonce, 16);
    memcpy(cv.presented_cap, cap_tok, 16);
    CatosPluginCall c_v = { &cv, sizeof(cv), NULL, 0, 0, 0, 0, 1ULL, 0, 0, 0, NULL, 0 };
    int rc_cap_ok = hfs_exec(&c_v);

    cv.req_tenant_id = 2U;
    int rc_wrong_tid = hfs_exec(&c_v);
    cv.req_tenant_id = 1U;
    cv.presented_cap[0] ^= 0x80U;
    int rc_forged_cap = hfs_exec(&c_v);
    cv.presented_cap[0] ^= 0x80U;
    cv.req_epoch = 2U;
    int rc_stale_ep = hfs_exec(&c_v);

    int ok = (rc_valid_img == 0 && rc_tamper == -12 && rc_mint == 0 &&
              rc_cap_ok == 0 && rc_wrong_tid == -11 && rc_forged_cap == -11 && rc_stale_ep == -10);
    if (json_out && cap > 0ULL) {
        snprintf(json_out, cap,
                 "{\"plugin\":\"holo_fs_mount\",\"format\":\"HFS3_v3\",\"header_bytes\":%zu,"
                 "\"valid_img_ok\":%s,\"tamper_1bit_rejected\":%s,\"cap_mint_verify_ok\":%s,"
                 "\"wrong_tenant_denied\":%s,\"forged_cap_denied\":%s,\"stale_epoch_denied\":%s,"
                 "\"verify_64kb_ms\":%.3f,\"passed\":%s}",
                 sizeof(Hfs3FileHdr),
                 (rc_valid_img == 0) ? "true" : "false",
                 (rc_tamper == -12) ? "true" : "false",
                 (rc_mint == 0 && rc_cap_ok == 0) ? "true" : "false",
                 (rc_wrong_tid == -11) ? "true" : "false",
                 (rc_forged_cap == -11) ? "true" : "false",
                 (rc_stale_ep == -10) ? "true" : "false",
                 verify_ms, ok ? "true" : "false");
    }
    free(img);
    return ok ? 0 : 1;
}

static const CatosPluginDescriptor HFS3_DESC = {
    CATOS_PLUGIN_ABI_VERSION,
    "holo_fs_mount",
    "3.1.0",
    CATOS_PLUGIN_KIND_HOLO_CODEC,
    CATOS_CAP_CPU_X86_BASE,
    hfs_self_test,
    hfs_exec,
};

const CatosPluginDescriptor *catos_plugin_describe(void) {
    return &HFS3_DESC;
}
