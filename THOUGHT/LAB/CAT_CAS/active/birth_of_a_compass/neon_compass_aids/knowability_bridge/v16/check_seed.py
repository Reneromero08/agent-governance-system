"""Exercise the seeded rollback dispatcher without a VM.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: refuse foreign entry states and reverse all failed writes including the mutable bus
BRANCH_STATUS: OPEN
OFF_MOONSHOT: seeded kernel tapes only
CARRIER: catalytic_tape
GEOMETRY: 4000 work words, 8 live bus words and 88 immutable tail words
TAPE-NATIVE LOOP: compare against seed, inject failures, rebuild and compare with independent input
REPRO: python3 -B v16/check_seed.py
HARDWARE DEPENDENCY: none
"""

import json
import re
import subprocess

import seed_build as build
from check_reversible import evaluate
from reversible import HERE, tape_words, require
from verify_chain import sha

CASES = ("unchanged","declared bus","undeclared bus","work first","work last","tail first",
         "tail last","metadata","no commit","duplicate commit","lost pipeline","foreign work",
         "foreign tail","all words","declared bus plus failed commit","legacy","work and tail",
         "declared bus plus dirty tail","multiple declared slots","unapproved second slot")


def source(seed):
    registry = build.registry()
    stage = registry[registry.index("int v11_execute_stage("):registry.index("/* OP 42:")]
    stage = stage.replace("volatile ","").replace("(const uint8_t *)tape","tape")
    stage = build.replace(stage,"m->fn(","callback(")
    header = (HERE/"seed_restore.h").read_text().replace("volatile ","")
    header = build.replace(header,"static uint32_t v16_tape_seed;","")
    header = re.sub("^static ","static constexpr ",header,flags=re.MULTILINE)
    damaged = header[header.index("static constexpr int v16_rebuild"):header.index("#endif")]
    damaged = build.replace(damaged,"v16_rebuild","missed_write")
    damaged = build.replace(damaged,"tape[i]=value;","if (i!=1U) tape[i]=value;")
    abi = build.pin(build.D/"holo_v11_abi.h",build.CONTROL["full_source_sha256"]["holo_v11_abi.h"])
    form = ",".join(str(z)+"U" for z in tape_words(seed))
    return abi+"\n"+header+"\n"+damaged+f"""
constexpr uint32_t start[4096]={{{form}}};
constexpr uint32_t seed0={seed}U;
constexpr uint32_t cases={len(CASES)}U;
"""+r"""
struct Context {
    uint32_t v16_tape_seed=seed0, base[8]={}, g_payload_op[1]={};
    HoloModuleDesc g_v11_mods[1]={};
    unsigned stage_commits=0, called=0, test=0;
    bool pipe=true, bindings=true;
    constexpr void v11_leaf_complete() { ++stage_commits; }
    constexpr bool v11_get_in_pipeline() { return pipe; }
    constexpr void v11_set_in_pipeline(bool on) { pipe=on; }
    constexpr uint32_t v11_get_bus_base(unsigned i) { return base[i]; }
    constexpr void v11_set_bus_base(unsigned i,unsigned v) { base[i]=v; }
    constexpr void c_memcpy(uint8_t *d,const uint8_t *s,unsigned n) {
        for (unsigned i=0; i<n; ++i) d[i]=s[i];
    }
    // Distinct digest markers verify the selected input domains.
    template<typename T>
    constexpr void v11_sha256_bytes(const T *,unsigned size,uint8_t *output) {
        for (unsigned i=0; i<32; ++i) output[i]=size==16000?2:(size==16384?3:4);
    }
    constexpr void callback(uint32_t *t, uint32_t *,const uint8_t *,unsigned,
        const uint8_t *scope,const uint8_t *,const uint8_t *holo,unsigned,const uint8_t *) {
        ++called;
        bindings=(scope[0]==(g_payload_op[0]?3:1) && holo[0]==(g_payload_op[0]?4:1));
        switch (test) {
            case 1: case 14: case 17: t[4000]^=123; break;
            case 2: t[4007]^=1; break;
            case 3: t[0]^=1; break;
            case 4: t[3999]^=0x80000000U; break;
            case 5: t[4008]^=1; break;
            case 6: t[4095]^=1; break;
            case 7: ++base[0]; break;
            case 9: v11_leaf_complete(); break;
            case 10: pipe=false; break;
            case 13: for (unsigned i=0; i<4096; ++i) t[i]^=i+1; break;
            case 16: t[1999]^=9; t[4010]^=42; break;
            case 18: case 19: t[4000]^=123; t[4007]^=321; break;
        }
        if (test==17) ++t[4090];
        if (test!=8 && test!=14 && test!=15) v11_leaf_complete();
    }
    constexpr """+stage+r"""
};

constexpr bool test(unsigned k,bool bound) {
    uint32_t tape[4096]={};
    Context c;
    c.test=k;
    c.g_payload_op[0]=bound;
    c.g_v11_mods[0].opcode=k==15?40:60;
    c.g_v11_mods[0].bus_write_mask=k==18?129:1;
    for (unsigned i=0; i<4096; ++i) tape[i]=start[i];
    for (unsigned b=0; b<8; ++b) {
        c.base[b]=start[4000+b];
        tape[4000+b]^=0xface0000U+b;
    }
    if (k==11) ++tape[313];
    if (k==12) ++tape[4039];
    uint8_t h[32]={1};
    HoloStageResult r={};
    int accepted=c.v11_execute_stage(c.g_v11_mods,tape,nullptr,h,32,h,h,h,96,h,&r);
    bool foreign=k==11 || k==12;
    bool refusal=(k>=8 && k<=12) || k==14;
    bool dirty=(k>=3 && k<=6) || foreign || k==13 || k==16 || k==17;
    bool bus=k==2 || k==7 || k==13 || k==19;
    bool work=k==3 || k==4 || k==13 || k==16;
    if (!c.bindings || !c.pipe || c.called!=!foreign || accepted!=(k==0 || k==1 || k==15 || k==18) ||
        r.refused!=refusal || r.dirty!=dirty || r.bus_violation!=bus ||
        r.work_sha[0]!=(foreign || work ? 2:1)) return false;
    for (unsigned i=0; i<4096; ++i) {
        uint32_t expected=start[i];
        if (i>=4000 && i<4008) {
            if (c.base[i-4000]!=expected) return false;
            expected^=0xface0000U+(i-4000);
        }
        if (k==11 && i==313) ++expected;
        if (k==12 && i==4039) ++expected;
        if ((k==1 || k==18) && i==4000) expected^=123;
        if (k==18 && i==4007) expected^=321;
        if (expected!=tape[i]) return false;
    }
    return true;
}
constexpr bool readback() {
    uint32_t t[4096]={}, bus[8]={};
    t[1]=start[1]^1U;
    return !missed_write(t,seed0,bus) && v16_differences(t,seed0)==1 &&
           v16_rebuild(t,seed0,bus) && !v16_differences(t,seed0);
}
constexpr bool batch(bool bound) {
    for (unsigned k=0; k<cases; ++k) if (!(bound && k==15) && !test(k,bound)) return false;
    return true;
}
static_assert(readback());
static_assert(batch(false));
static_assert(batch(true));
"""


def main():
    stock = build.measure(build.pin(build.D/build.CORE,build.CONTROL["full_source_sha256"][build.CORE]))
    seeded = build.measure(build.registry())
    require(stock["rollback_objects"]=={"g_v11_stage_snapshot":16384} and
            seeded["rollback_objects"]=={"v16_tape_seed":4},"Unexpected BSS symbols")
    seeds = [0,17,0xFFFFFFFF,0x8a54de13]
    result = {str(s):evaluate(source(s)) for s in seeds}
    return dict(scope="Freestanding x86 GCC assembly and C++20 stage expressions, no guest run",
                stock=stock,seeded=seeded,tools=subprocess.check_output(
                    ["gcc","--version"],text=True).splitlines()[0],
                controls=list(CASES),stage_cases=(2*len(CASES)-1)*len(seeds),
                suppressed_repair_checks=len(seeds),evaluated_sha256=result,
                sources={n:sha((HERE/n).read_bytes()) for n in
                         ("check_seed.py","seed_build.py","seed_restore.h","seal_build.py",
                          "check_reversible.py","reversible.py","verify_chain.py")})


if __name__ == "__main__":
    print(json.dumps(main(),indent=2,sort_keys=True))
