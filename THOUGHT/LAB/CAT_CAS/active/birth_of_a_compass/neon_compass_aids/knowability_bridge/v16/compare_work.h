/* Optional V16 stage guard. The router has just captured the complete
 * pre-call tape in g_v11_stage_snapshot. All preceding accepted stages
 * preserved these 4000 words exactly. The initial work digest therefore
 * describes this snapshot by induction over the committed prefix.
 *
 * Compare the actual volatile words before reusing that digest. On any
 * mismatch compute the observed digest as well and force rollback even
 * if two states could share a digest. Bus, reserved-tail, completion and
 * outer full-tape checks are unchanged. */
static void v16_confirm_work(volatile uint32_t *tape, const uint8_t work_sha[32],
                             HoloStageResult *result) {
    uint32_t changed = 0;
    for (uint32_t i=0; i<HOLO_V11_BUS_BASE; ++i) {
#if V16_SCAN == 1
        if (tape[i] != g_v11_stage_snapshot[i]) { changed = 1; break; }
#elif V16_SCAN == 2
        changed |= tape[i] ^ g_v11_stage_snapshot[i];
#else
#error Unknown V16 scan
#endif
    }
    result->dirty = changed != 0;
    if (changed) {
        v11_sha256_bytes((const uint8_t *)tape, HOLO_V11_WORK_BYTES, result->work_sha);
    } else {
        c_memcpy(result->work_sha, work_sha, 32U);
    }
}
_Static_assert(HOLO_V11_BUS_BASE * sizeof(uint32_t) == HOLO_V11_WORK_BYTES,
               "Snapshot extent must equal the hashed work region");
