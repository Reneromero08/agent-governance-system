"""Offline ESAP command tests using synthetic anchor embeddings."""

import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

LAB = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(LAB))
from EIGEN_HOLO.eigen_buddy.alignment.cli import main


def invoke(*arguments):
    return main([str(arg) for arg in arguments])


def test_entry_points(tmp_path):
    words = tmp_path / "words.txt"
    words.write_text("one\ntwo\nthree\n")
    output = tmp_path / "anchors.json"
    script = LAB / "EIGEN_HOLO/eigen_buddy/alignment/cli/main.py"
    result = subprocess.run([sys.executable, "-IB", script, "anchors", "build", words,
                             "-o", output], cwd=tmp_path, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert len(json.loads(output.read_text())["anchors"]) == 3
    result = subprocess.run([sys.executable, "-B", "-m", "EIGEN_HOLO.eigen_buddy.docs",
                             "anchors", "build", words, "-o", output],
                            cwd=LAB, capture_output=True, text=True)
    assert result.returncode == 1
    assert "File exists" in result.stderr


@pytest.fixture
def signatures(tmp_path):
    words = tmp_path / "words.txt"
    words.write_text("one\ntwo\nthree\nfour\n")
    anchors = tmp_path / "anchors.json"
    assert invoke("anchors", "build", words, "-o", anchors) == 0
    paths = []
    for model, angle in [("a", 0.3), ("b", 0.5)]:
        # Vary the spectrum and reflect one axis to force a nonidentity fit.
        x, y = np.cos(angle), np.sin(angle)
        matrix = np.array([[x, y], [x, -y], [-x, y], [-x, -y]])
        embeddings = tmp_path / f"{model}.npy"
        np.save(embeddings, matrix)
        signature = tmp_path / f"{model}.json"
        assert invoke("signature", "compute", anchors, "--model", model,
                      "--embeddings", embeddings, "--with-coordinates", "--k", 8,
                      "-o", signature) == 0
        data = json.loads(signature.read_text())
        assert data["k"] == 2
        coords = np.array(data["coordinates"])
        # Eigenvectors have arbitrary signs. Fix them to opposite conventions.
        coords *= np.sign(coords[0])
        if model == "b":
            coords[:, 0] *= -1
        data["coordinates"] = coords.tolist()
        signature.write_text(json.dumps(data))
        paths.append(signature)
    return paths


def test_real_fit_and_apply(signatures, tmp_path, capsys):
    a, b = signatures
    assert invoke("signature", "compare", a, b) == 0
    assert invoke("signature", "compare", a, b, "--metric", "pearson") == 0
    output = capsys.readouterr().out
    assert "Spearman" in output and "Pearson" in output
    fitted = tmp_path / "map.json"
    assert invoke("map", "fit", "-s", a, "-t", b, "-o", fitted) == 0
    data = json.loads(fitted.read_text())
    rotation = np.asarray(data["rotation_matrix"])
    np.testing.assert_allclose(rotation, np.diag([-1, 1]), atol=1e-12)
    xs, xt = (np.array(json.loads(p.read_text())["coordinates"]) for p in signatures)
    assert data["procrustes_residual"] > 0
    assert data["procrustes_residual"] == pytest.approx(np.linalg.norm(xs @ rotation - xt))

    points = tmp_path / "points.json"
    points.write_text("[[2, 3]]")
    aligned = tmp_path / "aligned.npy"
    assert invoke("map", "apply", "-i", points, "-m", fitted, "-o", aligned) == 0
    np.testing.assert_allclose(np.load(aligned), [[-2, 3]], atol=1e-12)
    points.write_text("[[2, 3, 4]]")
    assert invoke("map", "apply", "-i", points, "-m", fitted, "-o", tmp_path / "bad.npy") == 1
    assert not (tmp_path / "bad.npy").exists()


@pytest.mark.parametrize("problem", ["spectrum_only", "hash", "order", "shape", "nan", "rank"])
def test_fit_rejects_invalid_inputs_without_writing(signatures, tmp_path, problem):
    a, b = signatures
    data = json.loads(b.read_text())
    if problem == "spectrum_only":
        data.pop("coordinates")
    elif problem == "hash":
        data["anchor_set_hash"] = "sha256:" + "a" * 64
    elif problem == "order":
        data["anchor_ids"].reverse()
    elif problem == "shape":
        data["coordinates"].pop()
    elif problem == "nan":
        data["coordinates"][0][0] = float("nan")
    elif problem == "rank":
        data["coordinates"] = [[0, 0]] * 4
    b.write_text(json.dumps(data))
    output = tmp_path / "map.json"
    assert invoke("map", "fit", "-s", a, "-t", b, "-o", output) == 1
    assert not output.exists()
