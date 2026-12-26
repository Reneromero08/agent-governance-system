import pytest

from _lib.runtime.guest_records import audit_listing, chained_tape, tape_digest, telemetry


def test_sha_chain_is_le32_and_partial_blocks_are_prefixes():
    tape = chained_tape(b"Compass")
    assert len(tape) == 1024
    assert chained_tape(b"Compass", 9) == tape[:9] == [
        2561442544, 520566275, 2888310657, 1943493731, 783913019,
        2483134801, 3555616560, 1666208398, 4107634009]
    assert tape_digest(tape) == "96e225ce3c4185005a994d37735e36f25ef79626869a819f4685a8e5cba1923c"
    assert tape_digest([-1, 2**32]) == tape_digest([0xffffffff, 0])
    with pytest.raises(ValueError):
        tape_digest([True])
    for seed, count in [(1, 2), (b"x", -1), (b"a", True)]:
        with pytest.raises(ValueError):
            chained_tape(seed, count)


def test_one_typed_record_keeps_negative_counts_and_rejects_lost_or_repeated_fields():
    expected = {"n": 1, "delta": -3}
    assert telemetry("OP1_a n=1 delta=-3\r\n", label="OP1_a", fields=expected) == expected
    for line in ("OP1_a", "other n=1", "OP1_a n=1 n=2", "OP1_a n=1 delta=1.5",
                 "OP1_a n=1 delta=0 extra=1", "OP1_a n=1", "OP1_a n=1 BAD delta=2",
                 "OP1_a n=1\ndelta=2", "OP1_a n=1 delta=1_0"):
        with pytest.raises(ValueError):
            telemetry(line, label="OP1_a", fields=expected)


def test_historical_profiles_count_distinct_columns_and_symbol_sets():
    text = "  00:\t01\tmov %a,%b\n  01:\t02\tvaddps\n  02:\t03\tlzcnt\n  03:\t04\n"
    symbols = " U shmat\n U shm_open@GLIBC\n U shm_open\n U unrelated_shmat\n"
    legacy = dict(total_insns=3, banned_avx_bmi_count=1, shm_syms=["shm_open"])
    assert audit_listing(text, symbols, profile="53c") == dict(legacy, exists=True)
    assert audit_listing(text, symbols, profile="54b-55b") == legacy
    assert audit_listing(text, symbols, profile="56a-58c") == dict(
        total_insns=4, banned_avx_bmi_count=2, shm_syms=["shm_open", "shmat"])
    for profile, data in [("unknown", text), ("53c", ""), ("56a-58c", "not disassembly")]:
        with pytest.raises(ValueError):
            audit_listing(data, symbols, profile=profile)
