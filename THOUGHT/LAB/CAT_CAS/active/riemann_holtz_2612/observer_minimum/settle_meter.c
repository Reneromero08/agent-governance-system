/* Host only. Consume QEMU -one-insn-per-tb -d exec,nochain as a stream.
 * Count PC visits without retaining a huge trace or trusting a timing proxy. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define BASE 0x401000UL
#define SPACE 65536
static uint64_t visits[SPACE];

int main(void) {
    char row[256];
    uint64_t count = 0;
    while (fgets(row, sizeof row, stdin)) {
        char *p = strchr(row, '/'), *end;
        if (strncmp(row, "Trace 0: ", 9) || !p || !strchr(row, '\n')) {
            fprintf(stderr, "Unexpected QEMU trace: %.180s\n", row);
            return 1;
        }
        unsigned long pc = strtoul(p + 1, &end, 16);
        if (end == p + 1 || *end != '/' || pc < BASE || pc >= BASE + SPACE)
            return 2;
        ++visits[pc - BASE];
        ++count;
    }
    if (ferror(stdin) || !count) return 3;
    printf("%lu\n", (unsigned long) count);
    for (unsigned i = 0; i < SPACE; ++i)
        if (visits[i]) printf("%lx %lu\n", BASE+i, (unsigned long) visits[i]);
    return 0;
}
