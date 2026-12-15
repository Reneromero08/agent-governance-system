/* Opt-in native research build. Its strong registration hook is mutually
 * exclusive with the mixed NE15 build. The stock kernel stays unchanged. */
#include "serial_guest.c"
#include "reversible_chain.h"

_Static_assert(HOLO_V11_BUS_BASE==4000U, "R601 routing requires 4000 work words");
_Static_assert(sizeof(R60End)==48U, "R601 record layout changed");

static void r60_leaf(volatile uint32_t *tape, volatile uint32_t *diagnostic,
    const uint8_t *p, uint32_t size, const uint8_t before[32], const uint8_t packet[32],
    const uint8_t holo[32], uint32_t packet_size, const uint8_t abc[32]) {
    (void)diagnostic;
    R60End end;
    int ok=r60_run(tape,p,size,&end);
    uint8_t after[32];
    uint32_t extent=v11_get_in_pipeline() ? HOLO_V11_WORK_BYTES : HOLO_V11_TAPE_BYTES;
    v11_sha256_bytes((const uint8_t *)tape,extent,after);
    int restored=v11_sha_eq(before,after);
    v11_emit_json_begin();
    v11_serial_puts("{\"opcode\":60,\"op_name\":\"R601\",\"mb_magic_ok\":");
    v11_serial_puts(v11_mb_magic_is_ok() ? "true":"false");
    v11_serial_puts(",\"sha_abc\":\""); v11_serial_put_sha(abc);
    v11_serial_puts("\",\"initrd_bytes\":"); v11_serial_put_u32(packet_size);
    v11_serial_puts(",\"initrd_sha256\":\""); v11_serial_put_sha(packet);
    v11_serial_puts("\",\"holo_json_sha256\":\""); v11_serial_put_sha(holo);
    v11_serial_puts("\",\"tape_bytes\":"); v11_serial_put_u32(extent);
    v11_serial_puts(",\"sha_tape_before\":\""); v11_serial_put_sha(before);
    v11_serial_puts("\",\"sha_tape_after\":\""); v11_serial_put_sha(after);
    v11_serial_puts("\",\"tape_restored_exact\":"); v11_serial_puts(restored ? "true":"false");
    if (!ok || !restored) {
        v11_serial_puts(",\"accepted\":false,\"error\":\"r601_refused\"}\n");
        v11_emit_json_end();
        return;
    }
    v11_serial_puts(",\"accepted\":true,\"steps\":"); v11_serial_put_u32(end.steps);
    v11_serial_puts(",\"state\":"); v11_serial_put_u32(end.state);
    v11_serial_puts(",\"x\":"); v11_serial_put_u32(end.value.x);
    v11_serial_puts(",\"y\":"); v11_serial_put_u32(end.value.y);
    v11_serial_puts(",\"trace_sha256\":\""); v11_serial_put_sha(end.hash);
    v11_serial_puts("\"}\n");
    v11_emit_json_end();
    v11_leaf_complete();
}

void v11_register_external_modules(void) {
    (void)seal_pack;
    (void)seal_eligible;
    /* Up to 4000 distinct cells over a run, two live at a time. */
    const HoloModuleDesc d={
        60U,"R601",0U,3999U,4000U,0U,0U,HOLO_RET_EXACT_SHA256,HOLO_CAP_POLICY_NONE,
        0U,0U,r60_leaf
    };
    (void)v11_register_module(&d);
}
