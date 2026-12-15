/* Selected only in the timing image. LFENCE bounds the TSC reads on
 * the tested x86-64 KVM CPU. Report TSC ticks, not retired core cycles.
 * Emit outside all JSON records and after the measured interval. */
static inline uint64_t v16_tick(void) {
    uint32_t lo, hi;
    __asm__ volatile ("lfence\n\trdtsc\n\tlfence" : "=a"(lo), "=d"(hi) :: "memory");
    return ((uint64_t)hi << 32) | lo;
}
static void v16_print_ticks(uint64_t n) {
    v11_serial_putc(' ');
    v11_serial_put_u32((uint32_t)(n>>32));
    v11_serial_putc(' ');
    v11_serial_put_u32((uint32_t)n);
}
static void v16_meter(uint64_t begin, uint64_t enter, uint64_t leave,
                      uint64_t check, uint64_t checked, uint64_t end) {
    v11_serial_puts("\nV16_TSC");
    v16_print_ticks(checked-check);
    v16_print_ticks((enter-begin)+(end-leave));
    v16_print_ticks(end-begin);
    v11_serial_putc('\n');
}
