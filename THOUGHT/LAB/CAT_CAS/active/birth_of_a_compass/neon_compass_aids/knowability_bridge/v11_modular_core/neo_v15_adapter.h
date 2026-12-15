/* Optional translation unit suffix for the pinned NE15 vector implementation.
 * Native OP55/57/58 keep their original wire formats. Never choose a decoder
 * by payload size. A NE15 refusal emits its own record but cannot commit.
 * See neo_v15_link.py for source provenance and the host binding. */
#define NE15_WRAPPER(logical)                                                   \
static void ne15_##logical(volatile uint32_t *tape, volatile uint32_t *kill,    \
    const uint8_t *pay, uint32_t len, const uint8_t before[32],                  \
    const uint8_t initrd[32], const uint8_t tag[32], uint32_t bytes,             \
    const uint8_t abc[32]) {                                                     \
    (void)kill; (void)bytes; (void)abc;                                          \
    ne15_execute(logical, tape, pay, len, before, initrd, tag);                  \
}

static void ne15_execute(uint32_t op, volatile uint32_t *tape,
    const uint8_t *pay, uint32_t len, const uint8_t *before,
    const uint8_t *initrd, const uint8_t *tag) {
    /* Guard short inputs before the pinned decoder forms a body pointer. */
    uint8_t empty[32] = {0};
    const uint8_t *src = len < sizeof(neo_hdr) ? empty : pay;
    uint8_t check[32];
    v11_sha256_bytes(pay, len, check);
    int accepted = len >= sizeof(neo_hdr) && v11_sha_eq(check, tag) &&
        admit(op, (const neo_hdr *)src, (const uint32_t *)(src+32U), len);
    neo_vector(op, tape, src, len, before, initrd, tag);
    tape_hash(tape, check);
    if (accepted && v11_sha_eq(before, check)) v11_leaf_complete();
}

NE15_WRAPPER(55)
NE15_WRAPPER(57)
NE15_WRAPPER(58)

void v11_register_external_modules(void) {
    static const HoloModuleDesc modules[] = {
        {155U, "NE15_GUARD", 0, 3071, 3072, 0, 0, HOLO_RET_EXACT_SHA256, HOLO_CAP_POLICY_NONE, 0, 0, ne15_55},
        {157U, "NE15_PROJECT", 0, 3071, 3072, 0, 0, HOLO_RET_EXACT_SHA256, HOLO_CAP_POLICY_NONE, 0, 0, ne15_57},
        {158U, "NE15_VOTE", 0, 3071, 3072, 0, 0, HOLO_RET_EXACT_SHA256, HOLO_CAP_POLICY_NONE, 0, 0, ne15_58}
    };
    static const uint32_t logical[] = {55U, 57U, 58U};
    for (unsigned i=0; i<3; ++i)
        if (!v11_register_payload_module(&modules[i], logical[i])) return;
}
