"""Bind the outside benchmark and reopen all four policies from a single native packet.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, transfer active acquisition to independent handoff problems
BRANCH_STATUS: OPEN
OFF_MOONSHOT: published finite private-context tasks without policy tuning
"""
from functools import lru_cache
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
LAB = HERE.parents[4]
sys.path.insert(0, str(HERE.parent/"learning_to_inquire"))
from inquiry_base import check, cli, decode, digest, ident, open_record, pack, wrap
from inquiry_core import reopen, unpack
from plan_inquiry import Menu, Planner
from formalgen import certify_lean_source, extract_locked_skeleton, verify_repair_preserves_lock

READER = "../learning_to_inquire/reader3.holo"
PIN = "27c074027052a8c372851320c89c1ee568e93c3e22cd5c1c1129b1eb0d9fce53"
PROOF = "19ac8e331b40f3ffdf7be14a4433f83e3637ba0e8e5d16551e863b04878a1d2d"
KIND = "compass.handoff.v1"
OUTSIDE = {
    "_refactor/handoff_study.py":"4207906226acf1924a554fca48bbffb59171c089d2cbcec7ba36546fb5e1b31c",
    "_lib/handoff.py":"09447f858531f2a87e8f91966218b19d1e751b1aa36150a5bc4657db7b2500ec",
    "_lib/clock_signatures.py":"d364127c4d89580aeaf7213b78000cc4b865d7966d1539f56c39ef612da3f228",
    "_lib/invariants.py":"58510ad0f91d5506a59a51527170f9d3217ab91c92b94bf8bd478cc8e9c979d1",
    "_lib/observability.py":"0045cb0da7642fb49b9d6c8bf12d2674e87706b87d042abd89f3167237b8399e",
    "CAT_CAS/active/birth_of_a_distinction/world.py":"e25317f7580c41d72736bce8455abe6596fc59ec4fcbca860c00d3deffad5f86",
    "CAT_CAS/active/birth_of_a_compass/discovery_law/independent.py":"dde10f950c8f38158d827dfa49e8003eabfd09f617bd74be08ab1c1205d68419",
    "CAT_CAS/active/birth_of_a_compass/complementary_observers/results.json":"55055f4325d4be07fa9f96b23c3dc385a30239f95e7a89a206504f13957e6170"}
FILES = ("PROTOCOL.md", "Sender.lean", "transfer_base.py", "encode_sender.py", "use_sender.py",
         READER, "../learning_to_inquire/plan_inquiry.py")
# Published ceilings only. No reference code or retained solution is supplied.
CAPS = dict(private_certain_signs=(5,8), private_certain_probes=(2,10),
            private_curve_signs=(5,13), private_curve_six_signs=(6,12),
            private_curve_probes=(3,12), public_certain_signs=(2,2),
            public_certain_probes=(2,2), public_curve_signs=(4,4), public_curve_probes=(2,4),
            clock_0=(1,3), clock_1=(2,2), clock_2=(2,2), clock_3=(2,2),
            clock_4=(2,3), clock_5=(2,2))
ARMS = ("initial","first","second","final")


def hashes(*paths):
    return {f:digest((HERE/f).read_bytes()) for f in paths}


def bind():
    check(all(digest((LAB/file).read_bytes()) == h for file,h in OUTSIDE.items()), "Outside drift")
    from _refactor import handoff_study
    check(Path(handoff_study.__file__).resolve()==LAB/"_refactor/handoff_study.py", "Wrong study")
    return handoff_study


def policy_bank():
    core, bank = reopen((HERE/READER).read_bytes(), PIN)
    policy = {k:unpack(code)[0] for k,code in zip(ARMS,bank,strict=True)}
    return policy, ident(core["events"])


def tasks():
    h = bind()
    _, pairs = h.paired_rows()
    all_rows = list(h.four_port_tasks(pairs))+list(h.clock_tasks())
    check(len(all_rows)==15 and set(k for k,_,_ in all_rows)==set(CAPS), "Missing problem")
    return pairs, [(name,rows) for name,rows,_ in all_rows]


def save(name, obj, write):
    raw = obj if type(obj) is bytes else pack(obj)+b"\n"
    file = HERE/name
    if write and not file.exists():
        with file.open("xb") as handle:
            handle.write(raw)
    check(file.read_bytes()==raw, "Changed "+name)
    print(name, digest(raw), flush=True)


@lru_cache(None)
def proof():
    source = (HERE/"Sender.lean").read_text()
    lock, key = extract_locked_skeleton(source)
    check(digest(source.encode())==PROOF and lock.count("PROOF_SLOT:")==3 and
          verify_repair_preserves_lock(lock,source)[0], "Sender obligations changed")
    result = certify_lean_source(source, original_locked_source=lock)
    reports = [f"'Sender.{k}' does not depend on any axioms" for k in ("color","early","loan")]
    check(result.passed and result.status=="lean_kernel_verified" and
          result.certificate_sha256==PROOF and result.lock_sha256==key and
          result.compiler_output.splitlines()==reports, "Proof failed "+result.compiler_output[:300])
    return dict(lock=key, source=PROOF, reports=reports, status=result.status)
