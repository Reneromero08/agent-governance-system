"""Check the formal boundary and pin each evidence-generating step.

FRAME: bridge
CONSTRUCTION INPUTS: inherited instruction and selected paid readings only
VERIFICATION INPUTS: grader chronology, withheld solver rows, latent orientations and nulls
CARRIER: catalytic_tape
REPRO: python -B run47.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, turn rival continuations into experiments before committing
BRANCH_STATUS: OPEN
OFF_MOONSHOT: signed recurrence grammar on finite balanced rows
"""
import sys
from links47 import HERE,fetch,pin,require,LESSON,prior,P46,files46
from verify45 import extract_locked_skeleton, verify_repair_preserves_lock, certify_lean_source
from run47 import files,READER
from fit47 import files as course_files

LOCK = "8b69f52ad081b9a06450c5dcfe3cbc27b3dd598b01f319b949745bf317128dfe"


def proof():
    src = (HERE/"Refutation.lean").read_text()
    skeleton,digest = extract_locked_skeleton(src)
    require(LOCK==digest and skeleton.count("<PROOF_SLOT:")==5,"statement drift")
    for phrase in ("start : f truth","truth (3680 + k.val)","x t \u2260 y t","some (!v)"):
        mutant = src.replace(phrase,"False")
        require(mutant!=src and not verify_repair_preserves_lock(skeleton,mutant)[0],
                "changed statement not rejected")
    result = certify_lean_source(src,original_locked_source=skeleton)
    require(result.passed and result.status=="lean_kernel_verified" and
            result.compiler_output.count("'Refutation.")==5 and
            "sorry" not in result.compiler_output,
            str((result.audit_errors,result.compiler_output[:1000])))
    print(result.status,result.certificate_sha256,"4 changed statements rejected")
    print(result.compiler_output)


def receipts():
    training,practice_hash = fetch("practice47")
    reader,reader_hash = fetch("reader47")
    preds,sha = fetch("predict47")
    results,tag = fetch("results47")
    audit,audit_hash = fetch("audit47")
    require(sha=="056c2748c27fe1f578f2933dbc53a67e6cec432cc24ed4c897189857e6ab1d69"
            and tag=="3bc43b55d8edf53a3ef1d93f6c126b8dd35312a2af8a171fc356b5375515351a"
            and audit_hash=="92c8d21605a429ab4c405aa5417ccbe8e1932d320f7ef7de9f0364469daacd8a"
            and audit["source"]==sha,"unexpected result")
    require(all(results["checks"].values()) and len(results["checks"])==6,
            "failed test")
    require(prior("lesson46")[1]==LESSON==training["lesson"]==reader["lesson"] and
            prior("predictions46")[1]==P46,"inheritance")
    require(training["inputs"]==reader["inputs"]==course_files() and
            reader["course"]==practice_hash and reader["writer_code"]==pin(HERE/"eighth47.py"),
            "lesson drift")
    require(reader_hash==READER==preds["controller"] and preds["inputs"]==files() and
            preds["inputs"]["previous"]==files46() and results["source"]==sha,
            "deployment drift")
    print("linked",practice_hash,reader_hash,sha,tag,audit_hash)


if __name__=="__main__":
    proof()
    if sys.argv[1:]!=["proof"]:
        receipts()
