"""Record the OP22 tape recovery result inside both QEMU routers.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: check stage refusal and tape recovery before the router resets the bus
BRANCH_STATUS: OPEN
OFF_MOONSHOT: bounded fault recovery on arbitrary initial words
CARRIER: catalytic_tape
GEOMETRY: 4000 work words, eight live bus words and 88 reserved words
TAPE-NATIVE LOOP: change selected test tape words and count mismatches after recovery
REPRO: nice -n 15 ionice -c 3 repository Python -B -W error v16/check_moment_guest.py
HARDWARE DEPENDENCY: Linux x86-64, GCC i386, libLLVM 21.1 for native tests, QEMU/KVM for guest tests
"""

from moment_policy import registry,require,replace,digest,HERE
import moment_cases as cases
import moment_guest as guest

DECL="""
/* These globals and the test-only trigger do not enter the unmodified builds. */
static uint32_t mr_case, mr_kind, mr_seed, mr_tried, mr_fallback;
static uint64_t mr_enter,mr_leave,mr_checked;
"""
OBSERVER=r"""
@ABI@
    if (m->opcode!=22U)
        return mr_dispatch(m,tape,kill_tape,pay,len,work_sha,initrd_sha,holo_sha,initrd_len,abc_sha,result);
    uint32_t bus[8];
    for (unsigned j=0;j<8;++j) bus[j]=tape[4000+j];
    mr_tried=mr_fallback=0;
    uint64_t start=v16_tick();
    int ok=mr_dispatch(m,tape,kill_tape,pay,len,work_sha,initrd_sha,holo_sha,initrd_len,abc_sha,result);
    uint64_t end=v16_tick();
    uint32_t z=mr_seed, mismatches=0, bus_errors=0;
    for (unsigned j=0;j<4096;++j) {
        z=z*1664525U+1013904223U;
        if (j>=4000U && j<4008U) {
            if (!ok) bus_errors+=bus[j-4000U]!=tape[j];
        } else {
            uint32_t bit=(mr_kind==1U && j==3907U) || (mr_kind==2U && j==4094U);
            mismatches+=tape[j]!=(z^bit);
        }
    }
    v11_serial_puts("\nV16_MR ");
    v11_serial_put_u32(mr_case);
    v11_serial_putc(' '); v11_serial_put_u32(mr_kind);
    v11_serial_putc(' '); v11_serial_put_u32(ok|((unsigned)result->refused<<1)|
                          ((unsigned)result->dirty<<2)|((unsigned)result->bus_violation<<3));
    v11_serial_putc(' '); v11_serial_put_u32(mismatches);
    v11_serial_putc(' '); v11_serial_put_u32(bus_errors);
    v11_serial_putc(' '); v11_serial_put_u32(mr_tried);
    v11_serial_putc(' '); v11_serial_put_u32(mr_fallback);
    v16_print_ticks(mr_enter-start);
    v16_print_ticks(mr_checked-mr_leave);
    v16_print_ticks(end-mr_checked);
    v16_print_ticks(end-start);
    v11_serial_putc('\n');
    return ok;
}
"""


def source(name):
    clean=registry(name)
    header='#include "holo_v11_abi.h"'
    meter=(HERE/"meter.h").read_text().split("static void v16_meter(")[0]
    s=replace(clean,header,header+"\n"+meter+DECL)
    s=replace(s,"    uint32_t s = hdr.tape_seed;","""    uint32_t s = hdr.tape_seed;
    mr_seed=s; mr_case=s&255U; mr_kind=(s>>8)&255U;""")
    token="        kill_tape[i] = s ^ 0xA5A55A5AU;"
    s=replace(s,token,token+"""
        if ((mr_kind==1U && i==3907U) || (mr_kind==2U && i==4094U)) tape[i]^=1U;""")
    if name!="snapshot":
        token="    for (unsigned b=0;b<8U;++b) t[MR_BUS+b]=copy->bus[b];"
        s=replace(s,token,"    ++mr_tried;\n"+token)
    if name=="hybrid":
        token="    if (!v16_rebuild(t,seed,copy->bus)"
        s=replace(s,token,"    ++mr_fallback;\n"+token)
    s=cases.inject(s,name,"mr_case","m->opcode==22U")
    for token,label in (("    m->fn(tape, kill_tape","enter"),
                        ("    /* Frozen callbacks","leave"),
                        ("    if (!result->refused && !result->dirty && !result->bus_violation)","checked")):
        s=replace(s,token,f"    mr_{label}=v16_tick();\n"+token)
    idx=s.index("int v11_execute_stage(")
    sig=s[idx:s.index(" {",idx)+2]
    s=replace(s,sig,"static __attribute__((noinline)) "+sig.replace("v11_execute_stage","mr_dispatch"))
    token="/* OP 42: Introspect"
    return replace(s,token,OBSERVER.replace("@ABI@",sig)+"\n"+token)


def compile_probes(p,run,base,out):
    images,info={},{}
    for name in guest.POLICIES:
        src=source(name)
        reg=out/(name+".o")
        guest.build.compile_unit(src,reg)
        elf=guest.live.link(run,base["source_sha256"],reg,out/(name+".elf"),overrides=p/"moment_images")
        record=guest.image_info(elf)
        require(record["symbols"]==guest.image_info(p/"moment_images"/name/"native.elf")["symbols"],
                "Different backup in observation build")
        images[name]=elf
        info[name]=dict(source=digest(src.encode()),image=record)
    return images,info
