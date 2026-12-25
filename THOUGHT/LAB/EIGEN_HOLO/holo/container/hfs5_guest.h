/*
 * hfs5_guest.h - Freestanding Zero-Libc, Zero-Heap, Zero-AVX C11 HFS5 Cartridge Reader
 *
 * Mounts and cryptographically audits a live .holo v5 (HFS5) image mapped directly
 * into bare-metal QEMU guest physical memory (e.g. via `-initrd <drive.holo>` or
 * ivshmem/virtio-pmem), verifies EVERY block header and RAW payload SHA-256, locates
 * a 4K-aligned RAW tensor for live catalytic dirty-tape borrow/disturb/extract/uncompute/
 * restore, and enforces exact 32-byte `pre_sha256 == post_sha256` restoration in RAM.
 */
#ifndef HFS5_GUEST_H
#define HFS5_GUEST_H

#include <stddef.h>
#include <stdint.h>

#define HFS5_GUEST_OK               0
#define HFS5_GUEST_ERR_TRUNCATED   -1
#define HFS5_GUEST_ERR_TAMPER     -12

#define HFS5_VERSION                5U
#define HFS5_FILE_HDR_SIZE         64U
#define HFS5_BLK_HDR_SIZE          64U
#define HFS5_FTR_SIZE              64U

#define HFS5_BTYPE_TENSOR           4U
#define HFS5_BTYPE_COMMIT           8U

#define HFS5_CODEC_RAW              0U
#define HFS5_CODEC_ZLIB             1U
#define HFS5_CODEC_ZSTD             2U

typedef struct __attribute__((packed)) {
    uint8_t  magic[8];
    uint32_t version;
    uint32_t tenant_id;
    uint32_t flags;
    uint32_t reserved0;
    uint64_t created_unix_ns;
    uint8_t  drive_uuid[16];
    uint8_t  reserved1[16];
} hfs5_file_hdr_t;

typedef struct __attribute__((packed)) {
    uint8_t  magic[4];
    uint16_t btype;
    uint8_t  codec;
    uint8_t  align_log2;
    uint64_t raw_len;
    uint64_t stored_len;
    uint8_t  raw_sha256[32];
    uint64_t reserved;
} hfs5_blk_hdr_t;

typedef struct __attribute__((packed)) {
    uint8_t  magic[4];
    uint32_t version;
    uint32_t generation;
    uint32_t tenant_id;
    uint64_t commit_block_off;
    uint64_t commit_block_raw_len;
    uint8_t  super_root_sha256[32];
} hfs5_footer_t;

_Static_assert(sizeof(hfs5_file_hdr_t) == 64U, "hfs5_file_hdr_t must be 64 bytes");
_Static_assert(sizeof(hfs5_blk_hdr_t) == 64U, "hfs5_blk_hdr_t must be 64 bytes");
_Static_assert(sizeof(hfs5_footer_t) == 64U, "hfs5_footer_t must be 64 bytes");

typedef struct {
    int32_t  rc;
    uint32_t version;
    uint32_t tenant_id;
    uint32_t generation;
    uint32_t total_blocks;
    uint32_t raw_blocks_verified;
    uint32_t compressed_blocks;
    uint32_t first_4k_tensor_off;
    uint32_t first_4k_tensor_len;
    uint8_t  super_root_sha256[32];
    uint8_t  image_sha256[32];
} hfs5_guest_report_t;

/* ---------------------------------------------------------------------------
 * Freestanding FIPS-180-4 SHA-256 (stack-only, zero libc, zero AVX/SSE)
 * --------------------------------------------------------------------------- */

static const uint32_t HFS5G_K[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u,
    0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
    0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
    0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
    0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
    0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u,
    0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u,
    0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
    0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
};

static inline uint32_t hfs5g_rotr32(uint32_t x, uint32_t n) {
    return (x >> n) | (x << (32u - n));
}

static inline void hfs5g_sha256_block(uint32_t st[8], const uint8_t blk[64]) {
    uint32_t w[64];
    for (uint32_t i = 0; i < 16; ++i) {
        w[i] = ((uint32_t)blk[i * 4u] << 24) |
               ((uint32_t)blk[i * 4u + 1u] << 16) |
               ((uint32_t)blk[i * 4u + 2u] << 8) |
               ((uint32_t)blk[i * 4u + 3u]);
    }
    for (uint32_t i = 16; i < 64; ++i) {
        uint32_t s0 = hfs5g_rotr32(w[i - 15], 7) ^ hfs5g_rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
        uint32_t s1 = hfs5g_rotr32(w[i - 2], 17) ^ hfs5g_rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = st[0], b = st[1], c = st[2], d = st[3];
    uint32_t e = st[4], f = st[5], g = st[6], h = st[7];
    for (uint32_t i = 0; i < 64; ++i) {
        uint32_t S1 = hfs5g_rotr32(e, 6) ^ hfs5g_rotr32(e, 11) ^ hfs5g_rotr32(e, 25);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t t1 = h + S1 + ch + HFS5G_K[i] + w[i];
        uint32_t S0 = hfs5g_rotr32(a, 2) ^ hfs5g_rotr32(a, 13) ^ hfs5g_rotr32(a, 22);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t t2 = S0 + maj;
        h = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }
    st[0] += a; st[1] += b; st[2] += c; st[3] += d;
    st[4] += e; st[5] += f; st[6] += g; st[7] += h;
}

static inline void hfs5_guest_sha256(const uint8_t *data, uint32_t len, uint8_t out[32]) {
    uint32_t st[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
    };
    uint32_t full = len / 64u;
    for (uint32_t i = 0; i < full; ++i) {
        hfs5g_sha256_block(st, data + i * 64u);
    }
    uint8_t tail[128];
    for (uint32_t i = 0; i < 128u; ++i) tail[i] = 0u;
    uint32_t rem = len - full * 64u;
    for (uint32_t i = 0; i < rem; ++i) tail[i] = data[full * 64u + i];
    tail[rem] = 0x80u;
    uint32_t pad_blocks = (rem + 9u <= 64u) ? 1u : 2u;
    uint64_t bit_len = (uint64_t)len * 8ULL;
    uint32_t len_off = pad_blocks * 64u - 8u;
    for (uint32_t i = 0; i < 8u; ++i) {
        tail[len_off + i] = (uint8_t)((bit_len >> (56u - 8u * i)) & 0xFFu);
    }
    hfs5g_sha256_block(st, tail);
    if (pad_blocks == 2u) {
        hfs5g_sha256_block(st, tail + 64u);
    }
    for (uint32_t i = 0; i < 8u; ++i) {
        out[i * 4u]      = (uint8_t)((st[i] >> 24) & 0xFFu);
        out[i * 4u + 1u] = (uint8_t)((st[i] >> 16) & 0xFFu);
        out[i * 4u + 2u] = (uint8_t)((st[i] >> 8) & 0xFFu);
        out[i * 4u + 3u] = (uint8_t)(st[i] & 0xFFu);
    }
}

static inline int hfs5_guest_ct_eq32(const uint8_t a[32], const uint8_t b[32]) {
    uint8_t diff = 0u;
    for (uint32_t i = 0; i < 32u; ++i) diff |= (uint8_t)(a[i] ^ b[i]);
    return diff == 0u;
}

static inline int hfs5_guest_verify_image(
    const uint8_t *base,
    uint32_t fsize,
    hfs5_guest_report_t *rep
) {
    rep->rc = HFS5_GUEST_ERR_TAMPER;
    rep->version = 0u;
    rep->tenant_id = 0u;
    rep->generation = 0u;
    rep->total_blocks = 0u;
    rep->raw_blocks_verified = 0u;
    rep->compressed_blocks = 0u;
    rep->first_4k_tensor_off = 0u;
    rep->first_4k_tensor_len = 0u;
    for (uint32_t i = 0; i < 32u; ++i) {
        rep->super_root_sha256[i] = 0u;
        rep->image_sha256[i] = 0u;
    }

    if (fsize < (HFS5_FILE_HDR_SIZE + HFS5_FTR_SIZE)) {
        rep->rc = HFS5_GUEST_ERR_TRUNCATED;
        return rep->rc;
    }

    hfs5_guest_sha256(base, fsize, rep->image_sha256);

    const hfs5_file_hdr_t *fh = (const hfs5_file_hdr_t *)base;
    if (fh->magic[0] != 'H' || fh->magic[1] != 'F' || fh->magic[2] != 'S' || fh->magic[3] != '5' ||
        fh->magic[4] != 0u  || fh->magic[5] != 0u  || fh->magic[6] != 0u  || fh->magic[7] != 0u ||
        fh->version != HFS5_VERSION) {
        rep->rc = HFS5_GUEST_ERR_TAMPER;
        return rep->rc;
    }

    const hfs5_footer_t *ft = (const hfs5_footer_t *)(base + (fsize - HFS5_FTR_SIZE));
    if (ft->magic[0] != 'H' || ft->magic[1] != 'F' || ft->magic[2] != 'T' || ft->magic[3] != 'R' ||
        ft->version != HFS5_VERSION || ft->tenant_id != fh->tenant_id) {
        rep->rc = HFS5_GUEST_ERR_TAMPER;
        return rep->rc;
    }

    if (ft->commit_block_off < HFS5_FILE_HDR_SIZE ||
        ft->commit_block_off + HFS5_BLK_HDR_SIZE > (uint64_t)(fsize - HFS5_FTR_SIZE)) {
        rep->rc = HFS5_GUEST_ERR_TAMPER;
        return rep->rc;
    }

    const hfs5_blk_hdr_t *ch = (const hfs5_blk_hdr_t *)(base + (uint32_t)ft->commit_block_off);
    if (ch->magic[0] != 'H' || ch->magic[1] != 'B' || ch->magic[2] != 'L' || ch->magic[3] != 'K' ||
        ch->btype != HFS5_BTYPE_COMMIT || ch->raw_len != ft->commit_block_raw_len) {
        rep->rc = HFS5_GUEST_ERR_TAMPER;
        return rep->rc;
    }

    rep->version = fh->version;
    rep->tenant_id = fh->tenant_id;
    rep->generation = ft->generation;
    for (uint32_t i = 0; i < 32u; ++i) rep->super_root_sha256[i] = ft->super_root_sha256[i];

    /* Walk every HBLK block from offset 64 up to the EOF footer (verifying zero padding and RAW SHA-256) */
    uint32_t end_off = fsize - HFS5_FTR_SIZE;
    uint32_t cur = HFS5_FILE_HDR_SIZE;
    while (cur < end_off) {
        /* Skip zero alignment padding before next HBLK or EOF footer */
        while (cur < end_off && base[cur] == 0u) {
            cur += 1u;
        }
        if (cur >= end_off) break;
        /* Skip historical append-only HFTR footers between generations (verifying version) */
        if (cur + HFS5_FTR_SIZE <= end_off &&
            base[cur] == 'H' && base[cur + 1u] == 'F' && base[cur + 2u] == 'T' && base[cur + 3u] == 'R') {
            const hfs5_footer_t *hft = (const hfs5_footer_t *)(base + cur);
            if (hft->version != HFS5_VERSION || hft->tenant_id != fh->tenant_id) {
                rep->rc = HFS5_GUEST_ERR_TAMPER;
                return rep->rc;
            }
            cur += HFS5_FTR_SIZE;
            continue;
        }
        if (cur + HFS5_BLK_HDR_SIZE > end_off) {
            rep->rc = HFS5_GUEST_ERR_TAMPER;
            return rep->rc;
        }
        const hfs5_blk_hdr_t *bh = (const hfs5_blk_hdr_t *)(base + cur);
        if (bh->magic[0] != 'H' || bh->magic[1] != 'B' || bh->magic[2] != 'L' || bh->magic[3] != 'K') {
            rep->rc = HFS5_GUEST_ERR_TAMPER;
            return rep->rc;
        }
        uint32_t pay_off = cur + HFS5_BLK_HDR_SIZE;
        uint32_t stored_len = (uint32_t)bh->stored_len;
        if (bh->stored_len > (uint64_t)(end_off - pay_off)) {
            rep->rc = HFS5_GUEST_ERR_TAMPER;
            return rep->rc;
        }
        rep->total_blocks += 1u;
        if (bh->codec == HFS5_CODEC_RAW) {
            if (bh->raw_len != bh->stored_len) {
                rep->rc = HFS5_GUEST_ERR_TAMPER;
                return rep->rc;
            }
            uint8_t digest[32];
            hfs5_guest_sha256(base + pay_off, stored_len, digest);
            if (!hfs5_guest_ct_eq32(digest, bh->raw_sha256)) {
                rep->rc = HFS5_GUEST_ERR_TAMPER;
                return rep->rc;
            }
            rep->raw_blocks_verified += 1u;
            if (bh->btype == HFS5_BTYPE_TENSOR && (pay_off & 4095u) == 0u && rep->first_4k_tensor_off == 0u) {
                rep->first_4k_tensor_off = pay_off;
                rep->first_4k_tensor_len = stored_len;
            }
        } else if (bh->codec == HFS5_CODEC_ZLIB || bh->codec == HFS5_CODEC_ZSTD) {
            rep->compressed_blocks += 1u;
        } else {
            rep->rc = HFS5_GUEST_ERR_TAMPER;
            return rep->rc;
        }
        cur = pay_off + stored_len;
    }

    rep->rc = HFS5_GUEST_OK;
    return HFS5_GUEST_OK;
}

static inline int hfs5_guest_catalytic_borrow(
    uint8_t *tape,
    uint32_t len,
    uint8_t xor_key,
    uint32_t *extracted_checksum,
    uint8_t pre_sha[32],
    uint8_t post_sha[32]
) {
    hfs5_guest_sha256(tape, len, pre_sha);
    uint32_t acc = 0x811c9dc5u;
    /* 1. Disturb dirty tape in place & extract observable */
    for (uint32_t i = 0; i < len; ++i) {
        tape[i] ^= xor_key;
        acc ^= (uint32_t)tape[i];
        acc *= 0x01000193u;
    }
    *extracted_checksum = acc;
    /* 2. Exact reversible uncompute */
    for (uint32_t i = 0; i < len; ++i) {
        tape[i] ^= xor_key;
    }
    /* 3. Cryptographic SHA-256 restoration proof */
    hfs5_guest_sha256(tape, len, post_sha);
    return hfs5_guest_ct_eq32(pre_sha, post_sha) ? HFS5_GUEST_OK : HFS5_GUEST_ERR_TAMPER;
}

/*
 * Phase-conjugate complex quadrature catalytic interference on a 4K-aligned dirty tape
 * in bare-metal guest RAM (zero floats, zero AVX/SSE, exact reversible i^k / (-i)^k rotation).
 */
static inline int hfs5_guest_phase_conjugate_catalytic_k(
    uint8_t *tape,
    uint32_t len_bytes,
    uint32_t quarter_turns,
    int32_t *fringe_re_out,
    int32_t *fringe_im_out,
    uint8_t pre_sha[32],
    uint8_t post_sha[32]
) {
    uint32_t n_pairs = len_bytes / 8u;
    int32_t *pairs = (int32_t *)tape;
    uint32_t k = quarter_turns & 3u;
    hfs5_guest_sha256(tape, len_bytes, pre_sha);

    int32_t acc_re = 0;
    int32_t acc_im = 0;
    /* 1. Forward unitary phase rotation U = i^k & complex quadrature fringe readout */
    for (uint32_t i = 0; i < n_pairs; ++i) {
        uint32_t u_re = (uint32_t)pairs[i * 2u];
        uint32_t u_im = (uint32_t)pairs[i * 2u + 1u];
        for (uint32_t r = 0; r < k; ++r) {
            uint32_t next_re = (uint32_t)(0u - u_im);
            uint32_t next_im = u_re;
            u_re = next_re;
            u_im = next_im;
        }
        pairs[i * 2u]      = (int32_t)u_re;
        pairs[i * 2u + 1u] = (int32_t)u_im;

        int32_t r_re = ((i & 1u) == 0u) ? 1 : -1;
        int32_t r_im = ((i & 2u) == 0u) ? 1 : -1;
        int32_t s_re = (int32_t)(u_re & 0xFFu) - 128;
        int32_t s_im = (int32_t)(u_im & 0xFFu) - 128;
        acc_re += (s_re * r_re) + (s_im * r_im);
        acc_im += (s_im * r_re) - (s_re * r_im);
    }
    *fringe_re_out = acc_re;
    *fringe_im_out = acc_im;

    /* 2. Exact phase-conjugate inverse U^dagger = (-i)^k = i^((4-k)&3) */
    uint32_t inv_k = (4u - k) & 3u;
    for (uint32_t i = 0; i < n_pairs; ++i) {
        uint32_t u_re = (uint32_t)pairs[i * 2u];
        uint32_t u_im = (uint32_t)pairs[i * 2u + 1u];
        for (uint32_t r = 0; r < inv_k; ++r) {
            uint32_t next_re = (uint32_t)(0u - u_im);
            uint32_t next_im = u_re;
            u_re = next_re;
            u_im = next_im;
        }
        pairs[i * 2u]      = (int32_t)u_re;
        pairs[i * 2u + 1u] = (int32_t)u_im;
    }

    hfs5_guest_sha256(tape, len_bytes, post_sha);
    return hfs5_guest_ct_eq32(pre_sha, post_sha) ? HFS5_GUEST_OK : HFS5_GUEST_ERR_TAMPER;
}

static inline int hfs5_guest_phase_conjugate_catalytic(
    uint8_t *tape,
    uint32_t len_bytes,
    int32_t *fringe_re_out,
    int32_t *fringe_im_out,
    uint8_t pre_sha[32],
    uint8_t post_sha[32]
) {
    return hfs5_guest_phase_conjugate_catalytic_k(
        tape, len_bytes, 1u, fringe_re_out, fringe_im_out, pre_sha, post_sha
    );
}

typedef struct {
    int32_t  found;
    uint32_t block_off;
    uint32_t payload_off;
    uint32_t raw_len;
    uint32_t stored_len;
    uint16_t btype;
    uint8_t  codec;
    uint8_t  raw_sha256[32];
} hfs5_guest_block_hit_t;

/*
 * Bare-metal @H:<sha12> SPC content-addressed block lookup across guest RAM.
 * Matches the first 6 raw SHA-256 bytes (12 hex chars) against every HBLK header.
 */
static inline int hfs5_guest_spc_lookup_prefix(
    const uint8_t *base,
    uint32_t fsize,
    const uint8_t prefix6[6],
    hfs5_guest_block_hit_t *hit
) {
    hit->found = 0;
    hit->block_off = 0u;
    hit->payload_off = 0u;
    hit->raw_len = 0u;
    hit->stored_len = 0u;
    hit->btype = 0u;
    hit->codec = 0u;
    for (uint32_t i = 0; i < 32u; ++i) hit->raw_sha256[i] = 0u;

    if (fsize < (HFS5_FILE_HDR_SIZE + HFS5_FTR_SIZE)) return HFS5_GUEST_ERR_TRUNCATED;
    uint32_t end_off = fsize - HFS5_FTR_SIZE;
    uint32_t cur = HFS5_FILE_HDR_SIZE;
    while (cur < end_off) {
        while (cur < end_off && base[cur] == 0u) cur += 1u;
        if (cur >= end_off) break;
        if (cur + HFS5_FTR_SIZE <= end_off &&
            base[cur] == 'H' && base[cur + 1u] == 'F' && base[cur + 2u] == 'T' && base[cur + 3u] == 'R') {
            cur += HFS5_FTR_SIZE;
            continue;
        }
        if (cur + HFS5_BLK_HDR_SIZE > end_off) return HFS5_GUEST_ERR_TAMPER;
        const hfs5_blk_hdr_t *bh = (const hfs5_blk_hdr_t *)(base + cur);
        if (bh->magic[0] != 'H' || bh->magic[1] != 'B' || bh->magic[2] != 'L' || bh->magic[3] != 'K') {
            return HFS5_GUEST_ERR_TAMPER;
        }
        uint32_t pay_off = cur + HFS5_BLK_HDR_SIZE;
        uint32_t stored_len = (uint32_t)bh->stored_len;
        if (bh->stored_len > (uint64_t)(end_off - pay_off)) return HFS5_GUEST_ERR_TAMPER;

        int eq = 1;
        for (uint32_t i = 0; i < 6u; ++i) {
            if (bh->raw_sha256[i] != prefix6[i]) { eq = 0; break; }
        }
        if (eq) {
            hit->found = 1;
            hit->block_off = cur;
            hit->payload_off = pay_off;
            hit->raw_len = (uint32_t)bh->raw_len;
            hit->stored_len = stored_len;
            hit->btype = bh->btype;
            hit->codec = bh->codec;
            for (uint32_t i = 0; i < 32u; ++i) hit->raw_sha256[i] = bh->raw_sha256[i];
            return HFS5_GUEST_OK;
        }
        cur = pay_off + stored_len;
    }
    return HFS5_GUEST_OK;
}

/*
 * Phase 10 Test 3: Freestanding zero-AVX, zero-float GRH Dirichlet Character Demodulation
 * & Primon Alternating Mobius Coset Cancellation over F_257^* (Fermat prime p=257, g=3, order=256).
 *
 * Operates in place on the 4K-aligned catalytic dirty tape (treating first 256 uint16_t words
 * as residues in Z/257Z), performs an exact invertible multiplicative twist by g^k mod 257
 * (bijection on 0..256), extracts the exact zero-crosstalk character projection
 * `sum_{j=0}^{255} x_j * g^(-k*j) mod 257`, uncomputes by exact inverse twist `g^(-k) mod 257`,
 * and proves 32-byte `pre_sha256 == post_sha256` restoration in bare-metal guest RAM!
 */
static inline uint32_t hfs5g_powmod257(uint32_t base, uint32_t exp) {
    uint32_t res = 1u;
    uint32_t b = base % 257u;
    while (exp > 0u) {
        if (exp & 1u) res = (res * b) % 257u;
        b = (b * b) % 257u;
        exp >>= 1;
    }
    return res;
}

static inline int hfs5_guest_grh_char_demod_mod257(
    uint8_t *tape,
    uint32_t len_bytes,
    uint32_t char_k,
    uint32_t *proj_mod257_out,
    uint8_t pre_sha[32],
    uint8_t post_sha[32]
) {
    if (len_bytes < 512u) return HFS5_GUEST_ERR_TRUNCATED;
    hfs5_guest_sha256(tape, len_bytes, pre_sha);

    uint16_t *vals = (uint16_t *)tape;
    uint32_t k = char_k & 255u;
    uint32_t twist = hfs5g_powmod257(3u, k);
    uint32_t inv_twist = hfs5g_powmod257(3u, (256u - k) & 255u);
    uint32_t step_inv = inv_twist;

    /* 1. Extract character projection & apply reversible catalytic twist on values < 257 */
    uint32_t acc = 0u;
    uint32_t w = 1u; /* w = g^(-k*j) mod 257 */
    for (uint32_t j = 0; j < 256u; ++j) {
        uint32_t raw_v = (uint32_t)vals[j];
        uint32_t v = raw_v % 257u;
        acc = (acc + (v * w)) % 257u;
        w = (w * step_inv) % 257u;
        /* Reversible catalytic disturbance in place (preserve high quotient q = raw_v / 257) */
        uint32_t q = raw_v / 257u;
        uint32_t v_dist = (v * twist) % 257u;
        vals[j] = (uint16_t)(q * 257u + v_dist);
    }
    *proj_mod257_out = acc;

    /* 2. Exact reverse uncomputation in place */
    for (uint32_t j = 0; j < 256u; ++j) {
        uint32_t cur_v = (uint32_t)vals[j];
        uint32_t q = cur_v / 257u;
        uint32_t v_dist = cur_v % 257u;
        uint32_t v_orig = (v_dist * inv_twist) % 257u;
        vals[j] = (uint16_t)(q * 257u + v_orig);
    }

    hfs5_guest_sha256(tape, len_bytes, post_sha);
    return hfs5_guest_ct_eq32(pre_sha, post_sha) ? HFS5_GUEST_OK : HFS5_GUEST_ERR_TAMPER;
}

/*
 * Primon alternating Mobius difference over 2-power coset shifts mod 256 on the dirty tape:
 * cancels every period-`s1` and period-`s2` subgroup component identically to 0 mod 257 while
 * preserving non-periodic components + proving exact 32-byte SHA-256 catalytic restoration!
 */
static inline int hfs5_guest_mobius_coset_mod257(
    uint8_t *tape,
    uint32_t len_bytes,
    uint32_t shift1,
    uint32_t shift2,
    uint32_t *mobius_val_out,
    uint8_t pre_sha[32],
    uint8_t post_sha[32]
) {
    if (len_bytes < 512u) return HFS5_GUEST_ERR_TRUNCATED;
    hfs5_guest_sha256(tape, len_bytes, pre_sha);

    uint16_t *vals = (uint16_t *)tape;
    uint32_t s1 = shift1 & 255u;
    uint32_t s2 = shift2 & 255u;
    /* Reversible XOR catalytic mask during alternating 4-corner hypercube evaluation */
    for (uint32_t j = 0; j < 256u; ++j) vals[j] ^= 0x00A5u;
    uint32_t v00 = (uint32_t)(vals[0u] ^ 0x00A5u) % 257u;
    uint32_t v10 = (uint32_t)(vals[s1] ^ 0x00A5u) % 257u;
    uint32_t v01 = (uint32_t)(vals[s2] ^ 0x00A5u) % 257u;
    uint32_t v11 = (uint32_t)(vals[(s1 + s2) & 255u] ^ 0x00A5u) % 257u;
    /* D_{s1, s2}(0) = (v00 - v10 - v01 + v11) mod 257 */
    uint32_t mob = (v00 + v11 + 514u - v10 - v01) % 257u;
    *mobius_val_out = mob;
    /* Exact uncompute */
    for (uint32_t j = 0; j < 256u; ++j) vals[j] ^= 0x00A5u;

    hfs5_guest_sha256(tape, len_bytes, post_sha);
    return hfs5_guest_ct_eq32(pre_sha, post_sha) ? HFS5_GUEST_OK : HFS5_GUEST_ERR_TAMPER;
}

#endif /* HFS5_GUEST_H */
