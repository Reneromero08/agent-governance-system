from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from _refactor import firmware_archive as firmware


def test_source_locations():
    assert [member for _, _, member in firmware.citations()] == [
        firmware.LOG, firmware.BIOS, firmware.LOG, firmware.BIOS, firmware.BIOS]


@pytest.mark.parametrize("count", [0, 1, 2])
def test_reject_missing_corrupt_or_duplicate_members(count):
    archive = Mock()
    member = SimpleNamespace(filename=firmware.BASE + firmware.LOG, file_size=47871)
    archive.infolist.return_value = [member] * count
    archive.read.return_value = bytes(member.file_size)
    with pytest.raises(ValueError):
        firmware.verify(archive, firmware.LOG)
    assert archive.read.call_count == (count == 1)
