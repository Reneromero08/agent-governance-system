"""Offline checks for Gemma experiment wiring, captures and result separation."""
from importlib import import_module
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
HOLO = "EIGEN_HOLO.holo."
VALIDATE = HOLO + "weights.pipeline.05_validate.gemma."
SPECTRAL = HOLO + "compression.llm_spectral.gemma."


@pytest.fixture
def scripts(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3]))
    monkeypatch.setenv("THOUGHT_OUTPUT_DIR", str(tmp_path))
    return SimpleNamespace(
        shared=import_module(HOLO + "weights.lib.gemma"),
        calibration=import_module(VALIDATE + "calibrate_gemma"),
        step=import_module(VALIDATE + "step3_validate"),
        native=import_module(SPECTRAL + "native.native_test"),
        train=import_module(SPECTRAL + "adapters.train_gemma_adapter"),
        summary=import_module(SPECTRAL + "adapters.test_generation"),
    )


def test_shared_loader_and_padding(scripts, monkeypatch):
    loads = [scripts.calibration.load_gemma, scripts.step.load_model, scripts.native.load_gemma,
             scripts.train.load_gemma, scripts.summary.load_gemma]
    assert all(fn is scripts.shared.load_gemma for fn in loads)
    model = torch.nn.Identity()
    tokenizer = SimpleNamespace(pad_token_id=None, eos_token_id=17)

    def load(name, **kwargs):
        assert name == "google/gemma-4-E4B-it"
        assert kwargs["device_map"] == "auto"
        assert kwargs["quantization_config"].load_in_4bit
        return model

    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(
        AutoModelForCausalLM=SimpleNamespace(from_pretrained=load),
        AutoTokenizer=SimpleNamespace(from_pretrained=lambda *a, **kw: tokenizer),
        BitsAndBytesConfig=SimpleNamespace,
    ))
    assert scripts.train.load_gemma() == (model, tokenizer)
    assert not model.training and tokenizer.pad_token_id == 17


class Inputs(dict):
    def to(self, device):
        assert device == "cpu"
        return self


class Tokens:
    def apply_chat_template(self, messages, **kwargs):
        return messages[0]["content"]

    def __call__(self, text, **kwargs):
        return Inputs(x=torch.arange(4 * len(text)).reshape(1, len(text), 4).float())


class TinyModel:
    def __init__(self):
        self.attn = torch.nn.ModuleDict({key + "_proj": torch.nn.Identity() for key in "qkv"})
        layers = [SimpleNamespace(self_attn=self.attn), SimpleNamespace(self_attn=torch.nn.Identity())]
        self.model = SimpleNamespace(language_model=SimpleNamespace(layers=layers))
        self.config = SimpleNamespace(text_config=SimpleNamespace(hidden_size=4))
        self.duplicate_q = False

    def __call__(self, x):
        if self.duplicate_q:
            self.attn.q_proj(x)
        self.attn.q_proj(x)
        self.attn.k_proj(x + 1)
        self.attn.v_proj(x + 2)


def test_one_capture_per_prompt_and_projection(scripts):
    model, tokenizer = TinyModel(), Tokens()
    args = model, tokenizer, ["ab", "cde"], "cpu"
    train, active = scripts.train.collect_kv_activations(*args)
    cal, layers, width = scripts.calibration.collect_kv_activations(*args)
    assert layers == active == [0] and width == 4
    torch.testing.assert_close(train, cal)
    rows = scripts.shared.collect_qkv(*args, 0)
    assert [q.size(1) for q, k, v in rows] == [2, 3]
    for q, k, v in rows:
        torch.testing.assert_close(q + 1, k)
        torch.testing.assert_close(q + 2, v)
    model.duplicate_q = True
    with pytest.raises(ValueError, match="one capture"):
        scripts.shared.collect_qkv(*args, 0)
    assert not any(m._forward_hooks for m in model.attn.values())


def test_adapter_summary_reports_only_scored_layers(scripts, capsys):
    result = scripts.train.adapter_report([(0, .5, .6), (2, .6, .7)], 3, 8, 36, 64)
    assert result["layers_trained"] == 2 and result["layers_attempted"] == 3
    path = scripts.shared.save_result("adapter_results", result)
    scripts.summary.main([str(path)])
    assert "2 reported layers" in capsys.readouterr().out
    assert scripts.shared.save_result("adapter_results", result) != path
    assert json.loads(path.read_text()) == result
    with pytest.raises(ValueError, match="No Gemma layers"):
        scripts.train.adapter_report([], 3, 8, 36, 64)


def test_output_cannot_target_checkout(scripts, monkeypatch):
    monkeypatch.setenv("THOUGHT_OUTPUT_DIR", str(Path(__file__).parent))
    with pytest.raises(ValueError, match="outside the checkout"):
        scripts.shared.save_result("native_test", {})


def test_step_scores_match_verifiable_prompts_and_release_hooks(scripts, tmp_path, monkeypatch):
    step, model = scripts.step, TinyModel()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    model.parameters = lambda: iter([torch.zeros(1)])
    monkeypatch.setattr(step, "load_model", lambda device: (model, Tokens()))
    monkeypatch.setattr(step, "TEST_PROMPTS", [
        dict(id=key, prompt=key, verification_type="exact", ground_truth="yes")
        for key in ("F1", "R2")
    ])
    monkeypatch.setattr(step, "verify_answer", lambda text, entry: (text == "yes", None))
    answers = iter(["yes", "no", "no", "no"])
    monkeypatch.setattr(scripts.shared, "generate", lambda *args, **kwargs: next(answers))
    step.main()
    path, = (tmp_path / "holo/gemma").glob("step3_results-*.json")
    report = json.loads(path.read_text())
    assert report["baseline_acc"] == .5 and report["compressed_acc"] == 0
    assert report["delta"] == -.5 and report["compressed"]["total"] == 2
    assert not any(m._forward_hooks for m in model.attn.values())


def test_native_keeps_baseline_and_all_four_scores(scripts, tmp_path, monkeypatch):
    native = scripts.native
    model = TinyModel()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(native, "load_gemma", lambda device: (model, Tokens()))
    outcomes = iter([1., .75, .5, .25, 0.])

    def score(*args):
        return {"accuracy": next(outcomes)}

    monkeypatch.setattr(native, "score", score)
    native.main()
    path, = (tmp_path / "holo/gemma").glob("native_test-*.json")
    result = json.loads(path.read_text())
    assert result["baseline_acc"] == result["baseline"]["accuracy"] == 1.
    assert [r["accuracy"] for r in result["compressed"]] == [.75, .5, .25, 0.]
    assert [r["k_K"] for r in result["compressed"]] == [8, 16, 32, 64]
    assert not any(m._forward_hooks for m in model.attn.values())
