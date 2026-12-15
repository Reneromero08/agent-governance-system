"""Evaluate guest output formatting with a bounded compile-time receiver.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: verify streaming guest encodings from captured QEMU transcript data
BRANCH_STATUS: OPEN
CARRIER: catalytic_tape
GEOMETRY: a single digest block and one 49-byte result per OP57
TAPE-NATIVE LOOP: consume the recorded stage states, seal and independently verify restoration receipts
REPRO: python -B -W error v16/check_sink.py --help
HARDWARE DEPENDENCY: none for the compiler checks
"""

import argparse
import json
from pathlib import Path
import re

import check_stream as stream
import seal
from seal import require

HERE = Path(__file__).resolve().parent


def sink():
    # Relocate the guest state into the evaluator's object. The mock
    # receiver compares every write to the independently packed expected
    # bytes. Calls to plain-mode services are intentionally non-constexpr.
    body = (HERE/"seal_guest.c").read_text()
    body = body[body.index("void v16_arm("):]
    body = re.sub("^void ", "constexpr void ", body, flags=re.MULTILINE)
    body = body.replace("static const char digits[]", "const char digits[]")
    body = body.replace("(const char *)","")
    return r"""
void v11_serial_putc(char);
void v11_serial_puts(const char *);
void v11_serial_put_sha(const uint8_t *);
void v11_serial_put_u32(uint32_t);
void v11_emit_json_begin();
void v11_emit_json_end();

struct Receiver {
    V16Seal seal{};
    unsigned pos=0;
    bool stage=false;
    bool valid=true;
    template<class T> constexpr void v16_write(const T *src, unsigned n) {
        for (unsigned i=0; i<n; ++i) {
            if (pos>=sizeof expected || expected[pos]!=(uint8_t)src[i]) valid=false;
            ++pos;
        }
    }
    constexpr bool v11_get_in_pipeline() const { return stage; }
"""+body+"\n};\n"


def exercise(packet, raw):
    op,_,_,jobs = seal.parse(packet)
    wire = seal.wire_from_transcript(packet,raw)
    require(seal.decode(packet,wire)==raw,"Reference mismatch")
    inputs = [stream.array("expected",wire)]
    statements = ["Receiver s;"]
    # Eligibility reads only the group descriptors. The decoder above
    # already validated each numerical datum and the original packet.
    body = bytearray(len(packet)-64)
    if op == 18:
        body[:4]=packet[64:68]
        for offset in range(4,len(body),5992):
            body[offset:offset+8]=packet[64+offset:72+offset]
    inputs.append(stream.array("headers", body))
    statements.append(f"s.v16_arm({op},1,headers,sizeof headers);")
    hashes = []
    words = 0
    lines = raw.splitlines()
    require(len(lines)==3*(len(jobs)+int(op==18)), "Wrong number of records")
    for i, msg in enumerate(lines[1::3]):
        data = json.loads(msg)
        if data["opcode"]==57:
            values = data["primon_receiver_solve"]["solution"]
            guard = data["guarded_feedback"]
            inputs.append(stream.array(f"solution{i}",values,"uint32_t"))
            inputs.append(stream.array(f"selected{i}",bytes.fromhex(guard["selected_sha256"])))
            statements.append(f's.v16_result({guard["dense_fallback_mask"]},solution{i},selected{i});')
        staged = lines[3*i]==b"STAGE_JSON_BEGIN"
        statements.append("s.stage="+("true" if staged else "false")+"; s.v16_begin();")
        # Exercise SHA, decimal, single-byte and string writers. Boundaries
        # are recovered from text, not assumed to match the C call graph.
        for piece in re.split(rb"([0-9a-f]{64}|(?<!\w)[0-9]+(?!\w))",msg):
            if not piece:
                continue
            if re.fullmatch(rb"[0-9a-f]{64}",piece):
                statements.append(f"s.v16_sha(digests[{len(hashes)}]);")
                hashes.append(bytes.fromhex(piece.decode()))
            elif piece.isdigit() and int(piece)<=0xffffffff:
                statements.append(f"s.v16_decimal({int(piece)}U);")
                words += 1
            elif len(piece)==1:
                statements.append(f"s.v16_putc({piece[0]});")
            else:
                statements.append("s.v16_puts("+json.dumps(piece.decode("ascii"))+");")
        statements.append("s.v16_end();")
    inputs.append("constexpr uint8_t digests[][32]={"+
                  ",".join("{"+",".join(map(str,row))+"}" for row in hashes)+"};\n")
    statements.extend(["s.v16_finish();","return s.valid && s.pos==sizeof expected && !s.seal.active;"])
    code = (stream.common()+"\n"+"".join(inputs)+sink()+"constexpr bool run() {\n"+
            "\n".join(statements)+"\n}\nstatic_assert(run());\n")
    stream.evaluate(code)
    return dict(packet_sha256=stream.sha(packet), serial_sha256=stream.sha(raw),
                wire_sha256=stream.sha(wire), raw_bytes=len(raw), wire_bytes=len(wire),
                hash_calls=len(hashes), decimal_calls=words)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--focused", type=Path, required=True)
    p.add_argument("--comparison", type=Path, required=True)
    args = p.parse_args()
    focused = json.loads((HERE.parent/"audit_v15_1/guarded_feedback_receipt.json").read_text())
    rows = json.loads((HERE/"revision_comparison.json").read_text())["trials"]
    records = []
    for name in ("B_True","coupled"):
        packet, raw = [(args.focused/"boots"/(name+ext)).read_bytes() for ext in (".holo.bin",".serial.txt")]
        require([stream.sha(packet),stream.sha(raw)]==focused["packet_serial"][name],"Focused pin mismatch")
        records.append(exercise(packet,raw))
    for row in rows:
        tag = f'comparison_{row["seed"]}'
        packet, raw = [(args.comparison/"v16"/"boots"/(tag+ext)).read_bytes() for ext in (".holo.bin",".serial.txt")]
        for key,data in (("packet_sha256",packet),("serial_sha256",raw)):
            require([stream.sha(data)]==row["rows"]["v16"][key],"Batch pin mismatch")
        records.append(exercise(packet,raw))
    sources = [Path(__file__),Path(stream.__file__),Path(seal.__file__),HERE/"seal_guest.c",
               HERE/"seal_stream.h",HERE/"seal_calls.h",HERE/"seal_build.py",HERE/"check_live_seal.py"]
    result = dict(records=records, sources={f.name:stream.sha(f.read_bytes()) for f in sources},
                  scope="Compiler-evaluated guest formatting, mocked UART and captured transcripts. No new boots.")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__=="__main__":
    main()
