"""Check planned OP42 differences against authentic, unmodified reference streams.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: isolate all packet-level exceptions to original guest byte parity
BRANCH_STATUS: OPEN
OFF_MOONSHOT: replay of archived control streams
CARRIER: catalytic_tape
GEOMETRY: full-tape outer receipts and 4000-word stage receipts
TAPE-NATIVE LOOP: require unmodified closure fields and exactly one registered extension in each affected record
REPRO: repository Python -B -W error v16/scale_archive.py
HARDWARE DEPENDENCY: none to replay the archive
"""

import argparse
import base64
import json
from pathlib import Path
import zlib

import check_live_scale as live
from check_live_scale import require,digest,CONTROL,HERE,op


def replay(records,streams):
    require(len(records)==237 and records[:222]==sorted(records[:222])
            and len({r[0] for r in records})==237,"Control count")
    require(digest(json.dumps(records[:222],separators=(",",":")).encode())==CONTROL["packet_serial_sha256"],
            "Original manifest")
    require(records[222:]==[["focused/"+name,*pins] for name,pins in op.FOCUS["packet_serial"].items()],
            "Guarded manifest")
    expected=[]
    names=[]
    for name,pkt,serial in records:
        if name in streams:
            raw=base64.b64decode(streams[name],validate=True)
            require(len(raw)<=100000,"Compressed record bound")
            decoder=zlib.decompressobj()
            data=decoder.decompress(raw,200000)
            require(decoder.eof and not decoder.unused_data and digest(data)==serial,"Archived stream")
            require(not name.startswith("ne15/") and name!="regression/boots/compat","Wrong extension image")
            modified=live.reference(data)
            require(modified!=data and modified.count(b'"op":63,')==1,"Expected one new module")
            serial=digest(modified)
            names.append(name)
        expected.append([name,pkt,serial])
    require(len(names)==len(streams)==12 and sum(n.startswith("focused/") for n in names)==2,"Exceptions")
    return dict(registry=names,unchanged=225,expected=digest(json.dumps(expected,separators=(",",":")).encode()))


def capture(root,focus):
    rows,_=live.gate.manifest(root.resolve(strict=True))
    rows.extend(("focused/"+name,*pins) for name,pins in op.FOCUS["packet_serial"].items())
    streams={}
    for name,pin,serial in rows:
        stem=focus/name.removeprefix("focused/") if name.startswith("focused/") else root/name
        pkt=Path(str(stem)+".holo.bin").read_bytes()
        data=Path(str(stem)+".serial.txt").read_bytes()
        require(digest(data)==serial and digest(pkt)==pin,"Control drift")
        if not name.startswith("ne15/") and name!="regression/boots/compat" and live.reference(data)!=data:
            streams[name]=base64.b64encode(zlib.compress(data,9)).decode("ascii")
    records=list(map(list,rows))
    original=root/"holo_vm_v15_1_modular.elf"
    require(digest(original.read_bytes())==CONTROL["build"],"Original image")
    files=(Path(__file__),HERE/"scale_guest_plan.json",HERE/"check_live_scale.py")
    return dict(scope="Historical control bytes and predicted OP42 changes only. No candidate guest output.",
                rows=records,streams=streams,summary=replay(records,streams),original=live.bounds(original),
                sources={f.name:digest(f.read_bytes()) for f in files})


def verify():
    archive=json.loads((HERE/"scale_archive.json").read_bytes())
    require(archive["summary"]==replay(archive["rows"],archive["streams"]),"Registry changes")
    for name,sha in archive["sources"].items():
        live.phase.frontier.pin(name,sha)
    return archive["summary"]


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--capture",type=Path,nargs=2,metavar=("REGRESSION","GUARDED_BOOTS"))
    opts=parser.parse_args()
    if opts.capture:
        print(json.dumps(capture(*opts.capture),sort_keys=True,separators=(",",":")))
    else:
        print(verify())
