"""One registered measurement. The replay is in surprise.py.

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B surprise.py --verify
"""
import hashlib
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys

HERE = Path(__file__).resolve().parent
LAB = HERE.parents[3]
GATE = LAB / "_research/gates/observer-minimum"
LAUNCH = HERE.parents[1] / "c_wall_2_multitape/catalytic_2026/geometry_causal/run.py"
PLAN = GATE / "020.plan.json"
RAW = HERE / "surprise_boots.json"
PAIRS = HERE / "surprise_pairs.json"
RESULT = GATE / "020.result.json"
SEEDS = range(20951,20957)
FLAGS = ["gcc","-m32","-mpreferred-stack-boundary=2","-O2","-ffunction-sections","-fdata-sections","-ffreestanding","-fno-stack-protector","-fno-pic",
         "-fno-pie","-fno-asynchronous-unwind-tables","-Wall","-Wextra","-Werror"]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


BOOT = HERE.parent / "observer_qemu"
SUMMARY = HERE / "surprise_costs.json"
NAMES=("eager","mask","lazy","checkpoint","sticky","local","gap")
TYPES=("point","minimum","sum")


def command(*args):
    return subprocess.check_output(args,text=True).strip()


def measure():
    command(sys.executable,"-B","-m","_tools.research_gate","--before","observer-minimum/020")
    assert Path.cwd().resolve()==LAB
    assert not RAW.exists() and not RESULT.exists()
    assert sha(LAUNCH)=="d27faabbd88166b685d98f3fe3a692546528dbe9a2f8567c9750490ad09fe631"
    launcher = runpy.run_path(str(LAUNCH))
    root = Path(os.environ["AGS_LAB_SCRATCH"]).resolve()
    assert root==Path(os.environ["TMPDIR"]).resolve() and root.is_dir()
    assert command("findmnt","-no","FSTYPE","-T",root)=="ext4"
    data = dict(sources={f:sha(HERE/f) for f in ("surprise.c","late.c","late.py","defer.py","bend_constants.py","SURPRISE_PLAN.md","defer_constants.py","defer_data.inc","../../c_wall_2_multitape/catalytic_2026/geometry_causal/run.py","equal_stack.S","serial.h","surprise_guest.py","../observer_qemu/entry.S","../observer_qemu/guest.ld")},
                gcc=command("gcc","--version").splitlines()[0],
                qemu=command("qemu-system-x86_64","--version").splitlines()[0],boots=[])
    for seed in SEEDS:
        work = root/("online-"+str(seed))
        work.mkdir()
        obj,elf = work/"guest.o",work/"observer.elf"
        command(*FLAGS,"-fstack-usage",f"-DSEED={seed}","-c",HERE/"surprise.c","-o",obj)
        command(*FLAGS,"-nostdlib","-no-pie","-Wl,--gc-sections,--build-id=none","-T",BOOT/"guest.ld",
                BOOT/"entry.S",HERE/"equal_stack.S",obj,"-o",elf)
        loads = [r.split() for r in command("readelf","-lW",elf).splitlines()
                 if r.strip().startswith("LOAD")]
        assert [r[6:-1] for r in loads] in ([["R","E"],["RW"]],[["R","E"],["R"],["RW"]])
        assert all(int(r[2],16)+int(r[5],16)<=0x200000 for r in loads)
        ro = ((max(int(r[2],16)+int(r[5],16) for r in loads[:-1])+4095)//4096*4096
              - (int(loads[0][2],16)&~4095))
        assert int(loads[-1][2],16)>=int(loads[0][2],16)+ro
        assert ro<=61568
        stack = {}
        for row in obj.with_suffix(".su").read_text().splitlines():
            fn,n,kind = row.split("\t")
            assert kind in ("static","dynamic,bounded")
            stack[fn.split(":")[-1]]=int(n)
        assert sum(stack.values())<16384
        bounds(stack)
        machine=check_instructions(obj,elf)
        sized={line.split()[-1]:int(line.split()[1],16) for line in command("nm","-S",elf).splitlines() if len(line.split())==4}
        assert "guest_017" not in sized and sized["stats"]==7*(8*8+4*4+257*4) and sized["gate"]==32
        assert sized["query"]==24 and sized["answer"]==8
        assert sized["kernel_stack"]==352 and sized["src"]==8
        assert [sized[k] for k in ("all4","all8","top4","top8","weighted","counts")]==[
            324,26244,81,6561,512,256]
        serial,seconds=launcher["boot"](work,elf)
        data["boots"].append(dict(seed=seed,elf=sha(elf),ro=ro,loads=loads,stack=stack,
                                  machine=machine,seconds=seconds,serial=serial))
        print("boot", seed, seconds, "s", flush=True)
        RAW.write_text(json.dumps(data,indent=2)+"\n")
        assert serial.splitlines()[-1]=="PASS"


def bounds(s):
    # CUR at 152 is initialized after preparation and rewritten after
    # compact advances. Saved signs are written after make_field returns.
    paths=dict(prep=16+max(24+s['prepare']+s['advance'],48+s['prepare']+s['make_field'],
                           136+s['natural'],24+s['init_phase']+s['advance']),
               words=16+153+max(s['read_words'],s['word_step'],s['collapse'],s['rewind_pack']),
               checkpoint=16+max(24+s['roll']+s['advance'],64+s['boundary']+max(s['make_tiles'],s['read_tiles']),
                                 64+s['finish_tiles']+s['make_tiles']),
               open=16+max(48+s['save_pack']+s['make_field'],152+s['save_pack'],152+s['rotated']),
               inverse=16+max(64+s['recover_tiles'],24+s['undo']+s['restore']+s['advance']))
    assert max(paths.values())<=224
    return paths


def check_instructions(obj,elf):
    import re
    blocks=command("objdump","-dr","--no-show-raw-insn",obj).split("\n\n")
    linked=command('objdump','-d','--no-show-raw-insn',elf).split('\n\n')
    code={}
    edges={'prepare':['advance','make_tiles','make_field','make_keys','make_flat'],
           'init_phase':['advance'],'roll':['advance'],'undo':['restore'],'restore':['advance'],
           'save_pack':['make_field'],'boundary':['make_tiles','read_tiles'],'finish_tiles':['make_tiles']}
    dispatch={'begin_stream':['init_phase','natural','prepare','rotated'],'catch_up':['word_step'],
              'tick':['catch_up','collapse','rewind_pack','roll','word_step'],
              'respond':['boundary','catch_up','read_words','rewind_pack','rotated','save_pack'],
              'finish':['catch_up','finish_tiles'],'inverse':['collapse','recover_tiles','undo']}
    names=('prepare advance restore undo init_phase roll make_tiles make_field make_keys make_flat '
           'save_pack rewind_pack boundary finish_tiles recover_tiles collapse '
           'read_tiles read_words natural rotated word_step').split()
    for name in names+list(dispatch):
        body,=[b for b in blocks if f"<{name}>:" in b]
        final,=[b for b in linked if f'<{name}>:' in b]
        assert '0x200000' not in final and not re.search(r'(call|jmp)\s+\*',body)
        jumps=set(re.findall(r'(?:call|jmp)\s+\w+ <(\w+)>',final))-{name}
        if name in dispatch:
            used=set(re.findall(r'R_386_(?:32|PC32)\s+\.text\.(\w+)',body))
            assert used==set(dispatch[name]) and jumps<={'invoke','catch_up'}
        else:
            assert jumps==set(edges.get(name,[])),(name,jumps)
        refs=sorted(set(re.findall(r'R_386_32\s+([.\w]+)',body)))
        allowed={'kernel_stack'}|{'.rodata.'+k for k in ['cst2','gate','counts','stripes','all8','all4','weighted','top4','top8']}
        if name in dispatch:
            allowed.update('.text.'+j for j in dispatch[name])
        if name in ('prepare','init_phase'):
            allowed.add('src')
        if name.startswith('read_'):
            allowed.update(('answer','query'))
        assert set(refs)<=allowed,(name,refs)
        code[name]=dict(assembly=hashlib.sha256(body.encode()).hexdigest(),references=refs,edges=sorted(jumps))
    return code



if __name__=="__main__":
    if not __debug__ or sys.argv[1:]!=['--measure']:
        raise SystemExit("Use python3 -B surprise.py --verify to replay")
    measure()
