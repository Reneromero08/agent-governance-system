/* The user-facing result is atomic. A receiver must authenticate every
 * record against its exact input and the complete ordered transcript.
 * A partial prefix followed by FAIL can never have a valid frame length. */
static int f61_queue(volatile uint32_t *t,volatile uint32_t *d,const uint8_t *p,uint32_t size,
                     const uint8_t before[32],const uint8_t packet[32],const uint8_t holo[32],
                     uint32_t packet_size,const uint8_t abc[32]) {
    if (size<F61_HEAD || seal_u32(p)!=F61_MAGIC || !v11_mb_magic_is_ok() ||
        packet_size!=size+64U) return 0;
    uint32_t n=seal_u32(p+4);
    if (!n || n>F61_LIMIT || size!=F61_HEAD+F61_JOB*n) return 0;
    f61.seed=seal_u32(p+8);
    f61.ready=f61.failed=0;
    if (!f61_closed(t,d)) return 0;
    f61_copy(f61.full,before,32);
    uint8_t data[5984];
    f61_copy(data,(const uint8_t *)"N571",4);
    f61_copy(data+16,p+12,4864);
    f61_copy(data+5952,p+4876,32);
    seal_init(&seal);
    for (uint32_t i=0; i<n; ++i) {
        const uint8_t *job=p+F61_HEAD+F61_JOB*i;
        f61_copy(data+4,job,12);
        f61_copy(data+4880,job+12,1072);
        f61.commits=f61.captured=0;
        run_op_factored_neural_patch(t,d,data,5984,before,packet,holo,packet_size,abc);
        if (!f61_closed(t,d)) {
            f61_rollback(t,d);
            f61.failed=1;
        }
        if (f61.failed || f61.commits!=1U || f61.captured!=1U) {
            seal.active=0;
            return 0;
        }
        v16_write((const char *)f61.record,49U);
        f61.ready=1;
    }
    return 1;
}

static void f61_leaf(volatile uint32_t *t,volatile uint32_t *d,const uint8_t *p,uint32_t size,
                     const uint8_t before[32],const uint8_t packet[32],const uint8_t holo[32],
                     uint32_t packet_size,const uint8_t abc[32]) {
    if (v11_get_in_pipeline()) {
        v11_emit_json_begin();
        v11_serial_puts("{\"opcode\":61,\"accepted\":false,\"error\":\"standalone_only\"}");
        v11_emit_json_end();
        return;
    }
    v16_write("C611",4);
    if (!f61_queue(t,d,p,size,before,packet,holo,packet_size,abc)) {
        v16_write("FAIL",4);
        return;
    }
    v16_finish();
    v11_leaf_complete();
}

#ifndef F61_HOST
void v11_register_external_modules(void) {
    const HoloModuleDesc desc={
        61U,"F611_FIXED_MODEL",0U,3999U,4000U,0U,0U,
        HOLO_RET_EXACT_SHA256,HOLO_CAP_POLICY_NONE,0U,0U,f61_leaf
    };
    (void)v11_register_module(&desc);
}
#endif
