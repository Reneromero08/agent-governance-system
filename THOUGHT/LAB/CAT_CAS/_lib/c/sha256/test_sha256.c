/*
 * CAT_CAS SHA-256 known-answer tests (FIPS 180-4).
 *
 * Covers the three published KAT vectors, chunked streaming update parity
 * against the one-shot path, and single-bit flip detection.  Any mismatch is
 * reported on stderr and makes the program exit non-zero.
 */

#include "sha256.h"

#include <stdint.h>
#include <stdio.h>
#include <string.h>

static int g_failures = 0;

static void check_digest(const char *name, const uint8_t *digest,
                         const char *want) {
    char hex[CAT_SHA256_HEX_SIZE];

    cat_sha256_hex(digest, hex);
    if (strcmp(hex, want) != 0) {
        fprintf(stderr, "FAIL: %s: got %s, want %s\n", name, hex, want);
        g_failures++;
    }
}

static void test_kat_vectors(void) {
    static const char msg_abc[] = "abc";
    static const char msg_two_block[] =
        "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq";
    uint8_t digest[CAT_SHA256_DIGEST_SIZE];

    cat_sha256_bytes("", 0u, digest);
    check_digest("empty",
                 digest,
                 "e3b0c44298fc1c149afbf4c8996fb924"
                 "27ae41e4649b934ca495991b7852b855");

    cat_sha256_bytes(msg_abc, strlen(msg_abc), digest);
    check_digest("abc",
                 digest,
                 "ba7816bf8f01cfea414140de5dae2223"
                 "b00361a396177a9cb410ff61f20015ad");

    cat_sha256_bytes(msg_two_block, strlen(msg_two_block), digest);
    check_digest("two-block",
                 digest,
                 "248d6a61d20638b8e5c026930c3e6039"
                 "a33ce45964ff2167f6ecedd419db06c1");
}

static void test_streaming_parity(void) {
    static const char msg[] =
        "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq";
    static const size_t chunks[] = {1u, 3u, 7u, 13u, 31u, 63u, 64u, 65u};
    uint8_t one_shot[CAT_SHA256_DIGEST_SIZE];
    size_t msg_len = strlen(msg);
    size_t c;

    cat_sha256_bytes(msg, msg_len, one_shot);

    for (c = 0u; c < (sizeof(chunks) / sizeof(chunks[0])); c++) {
        cat_sha256_ctx_t ctx;
        uint8_t streamed[CAT_SHA256_DIGEST_SIZE];
        size_t off = 0u;

        cat_sha256_init(&ctx);
        while (off < msg_len) {
            size_t take = chunks[c];
            if (take > (msg_len - off)) {
                take = msg_len - off;
            }
            cat_sha256_update(&ctx, msg + off, take);
            off += take;
        }
        cat_sha256_final(&ctx, streamed);

        if (memcmp(one_shot, streamed, CAT_SHA256_DIGEST_SIZE) != 0) {
            fprintf(stderr, "FAIL: streaming parity at chunk size %zu\n",
                    chunks[c]);
            g_failures++;
        }
    }

    /* Every split point must agree with the one-shot digest. */
    for (c = 0u; c <= msg_len; c++) {
        cat_sha256_ctx_t ctx;
        uint8_t streamed[CAT_SHA256_DIGEST_SIZE];

        cat_sha256_init(&ctx);
        cat_sha256_update(&ctx, msg, c);
        cat_sha256_update(&ctx, msg + c, msg_len - c);
        cat_sha256_final(&ctx, streamed);

        if (memcmp(one_shot, streamed, CAT_SHA256_DIGEST_SIZE) != 0) {
            fprintf(stderr, "FAIL: split parity at offset %zu\n", c);
            g_failures++;
        }
    }
}

static void test_bit_flip(void) {
    uint8_t base_digest[CAT_SHA256_DIGEST_SIZE];
    uint8_t flipped_digest[CAT_SHA256_DIGEST_SIZE];
    uint8_t buf[16];
    size_t i;

    for (i = 0u; i < sizeof(buf); i++) {
        buf[i] = (uint8_t)(0x40u + i);
    }

    cat_sha256_bytes(buf, sizeof(buf), base_digest);

    /* Flipping any single message bit must change the digest. */
    for (i = 0u; i < (8u * sizeof(buf)); i++) {
        uint8_t probe[16];

        memcpy(probe, buf, sizeof(buf));
        probe[i / 8u] ^= (uint8_t)(1u << (i % 8u));
        cat_sha256_bytes(probe, sizeof(probe), flipped_digest);

        if (memcmp(base_digest, flipped_digest, CAT_SHA256_DIGEST_SIZE) == 0) {
            fprintf(stderr, "FAIL: bit flip at index %zu not detected\n", i);
            g_failures++;
        }
        probe[i / 8u] ^= (uint8_t)(1u << (i % 8u));
        if (memcmp(probe, buf, sizeof(buf)) != 0) {
            fprintf(stderr, "FAIL: probe restore at index %zu\n", i);
            g_failures++;
        }
    }

    /* Flipping one bit of the digest must break hexadecimal equality. */
    base_digest[0] ^= 0x01u;
    cat_sha256_bytes(buf, sizeof(buf), flipped_digest);
    if (memcmp(base_digest, flipped_digest, CAT_SHA256_DIGEST_SIZE) == 0) {
        fprintf(stderr, "FAIL: digest bit flip not detected\n");
        g_failures++;
    }
}

int main(void) {
    test_kat_vectors();
    test_streaming_parity();
    test_bit_flip();

    if (g_failures != 0) {
        fprintf(stderr, "%d sha256 test(s) failed\n", g_failures);
        return 1;
    }

    puts("SHA256_KAT_TESTS_PASS");
    return 0;
}
