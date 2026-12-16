"""Check both exact witnesses and failure modes on small local matrices."""
from fractions import Fraction as F

import pytest

from verify_primon252_l1 import certify, main

H = [[1, 0], [0, 1], [1, 1]]
G = F(3, 7)


def test_certify_signed_nonunit_gain():
    assert certify(H, [G, F(0)], (1, -2)) == G
    assert certify(H, [F(0), -G], (1, -2)) == G


def test_certify_rejects_bad_dual_and_gain_sign():
    with pytest.raises(ValueError):
        certify([[1, 0], [0, 1], [2, 0]], [G, F(0)], (1, -2))
    with pytest.raises(ValueError):
        certify(H, [F(0), G], (1, -2))


@pytest.mark.parametrize("sites", [(0, 1), (1, -1), (4, -1)])
def test_invalid_basis(sites):
    with pytest.raises(ValueError):
        certify(H, [G, F(0)], sites)


def test_local_replay(capsys):
    main()
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 2
    assert "73.16756" in lines[0]
    assert "663.75081" in lines[1]
