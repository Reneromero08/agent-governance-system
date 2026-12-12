"""Fit MERA factors against independent teacher activations.

Resonance controls updates to the residual gates. Projection, transport and
residuals in the forward pass use the same parameters as the exported file.
"""
from copy import deepcopy
import json
import random

if __package__:
    from . import _wormhole_loader as _layers
else:
    import _wormhole_loader as _layers

import torch, torch.nn as nn, torch.nn.functional as F
from pathlib import Path
import math


# ---- Cybernetic Constants ----
R_CONVERGENT = 0.89    # Above: trust rotation, close gate
R_CRITICAL  = 0.70     # Below: full residual, re-anchor needed
EPSILON     = 0.01     # Temperature floor (prevents division by zero)
# NULL MODEL: R=0.5 returned by compute_resonance when no teacher eigenbasis
# is available; this is the randomized/no-alignment baseline against which
# the cybernetic gating is measured.


class CyberneticState:
    """Per-layer resonance tracking for drift detection."""
    def __init__(self):
        self.R_history = []      # [R_t0, R_t1, ...]
        self.T_history = []      # [T_t0, T_t1, ...]
        self.dR_dt = 0.0         # current gradient
        self.regime = "DIVERGENT"
        self.failure_detected = None
    
    def update(self, R):
        self.R_history.append(R)
        if len(self.R_history) >= 2:
            self.dR_dt = self.R_history[-1] - self.R_history[-2]
        
        T = 1.0 / (R + EPSILON)
        self.T_history.append(T)
        
        # Classify regime
        if R > R_CONVERGENT:
            self.regime = "CONVERGENT"
        elif R < R_CRITICAL:
            self.regime = "CRITICAL"
        else:
            self.regime = "DIVERGENT"
        
        # Drift detection
        if len(self.R_history) >= 5:
            recent = self.R_history[-5:]
            if all(r > R_CONVERGENT for r in recent) and self.dR_dt > 0.1:
                self.failure_detected = "RUNAWAY_AMPLIFICATION"
            elif all(r < R_CRITICAL for r in recent):
                self.failure_detected = "DECOHERENCE_DEATH"
            elif abs(self.dR_dt) < 0.001 and len(self.R_history) >= 10:
                if all(abs(self.R_history[i] - self.R_history[i-1]) < 0.001 
                       for i in range(-5, 0)):
                    self.failure_detected = "VALUE_LOCK_IN"
        
        return T


class TuneableHoloLinear(nn.Module):
    """A live projection with the same rotation and residual semantics as export."""

    def __init__(self, U_base, SVh_base, weight_type, layer_idx,
                 tuneable_weight=None, bias=None, teacher_SVh=None, *, group=None):
        super().__init__()
        self.U_base = nn.Parameter(U_base.detach(), requires_grad=False)
        self.SVh_base = nn.Parameter(SVh_base.detach(), requires_grad=False)
        self.wt = weight_type
        self.layer_idx = layer_idx
        self.tuneable = tuneable_weight
        self.group = group
        self.teacher_SVh = teacher_SVh
        self.bias = nn.Parameter(bias.detach(), requires_grad=False) if bias is not None else None
        self.cyber = CyberneticState()
        self._teacher_h_cache = None
        self._live_u = None

    def set_teacher_reference(self, teacher_h):
        self._teacher_h_cache = teacher_h.detach()

    def compute_resonance(self, h):
        if self._teacher_h_cache is None:
            return 0.5
        target = self._teacher_h_cache.to(h.device)
        if target.shape != h.shape:
            raise ValueError(f"Teacher projection shape mismatch at {self.wt}.L{self.layer_idx}")
        score = F.cosine_similarity(h.detach().float().flatten(), target.float().flatten(), dim=0)
        return score.square().clamp(0, 1).item()

    def forward(self, x):
        # The projection must be scaled before multiplication, including at L0.
        svh = self.SVh_base.to(device=x.device, dtype=torch.float32)
        u = self.U_base
        if self.tuneable is not None:
            svh = svh * self.tuneable.get_svh_gamma().to(x.device)[:, None]
            if self._live_u is not None:
                u = self._live_u
            elif self.group is not None:
                u = _layers.reconstruct(self.group, self.layer_idx, tune=self.tuneable)
            elif self.layer_idx > 0:
                # Standalone layer without cassette metadata.
                u = u.float() + u.float() @ self.tuneable.get_dR().to(u.device)
        h = x.float() @ svh.T
        if self.tuneable is not None:
            self.cyber.update(self.compute_resonance(h))
        out = h @ u.to(device=h.device, dtype=h.dtype).T
        if self.bias is not None:
            out = out + self.bias.to(out)
        return out.to(x.dtype)


class TuneableHoloModel:
    """Apply live cassette parameters only to the student model."""

    def __init__(self, hf_model, tuneable_wormhole=None, trainable=False,
                 teacher_model=None, device="cuda"):
        self.model = hf_model
        self.tuner = tuneable_wormhole
        self.trainable = trainable
        self.teacher = teacher_model
        self.device = device
        self._optimizer = None
        self._teacher_cache = {}
        self._targets = {}
        if trainable and self.tuner is not None:
            if self.teacher is self.model:
                raise ValueError("Teacher and student must be independent models")
            self._patch_with_tuneable()

    def _patch_with_tuneable(self):
        ws = self.tuner.session.workspace[self.tuner.module_name]
        groups = ws["groups"]
        expected = {(wt, i) for wt, g in groups.items() for i in _layers.layer_ids(g)}
        for name, module in list(self.model.named_modules()):
            target = _layers._target(name)
            if target not in expected:
                continue
            if target in self._targets:
                raise ValueError(f"Ambiguous student target {target}")
            wt, i = target
            g = groups[wt]
            svh = ws["worm"].get(wt + ".SVh")
            if svh is None:
                raise ValueError(f"Missing student SVh for {wt}")
            if isinstance(module, nn.Linear):
                shape = module.weight.shape
            elif hasattr(module, "U") and hasattr(module, "SVh"):
                shape = (module.U.shape[0], module.SVh.shape[1])
            else:
                raise ValueError(f"Unsupported projection at {name}")
            if (g["first_U"].shape[0], svh.shape[-1]) != tuple(shape):
                raise ValueError(f"Student shape mismatch at {name}")
            layer = TuneableHoloLinear(g["first_U"], svh, wt, i, self.tuner._tw(wt),
                                       getattr(module, "bias", None), group=g)
            owner, _, field = name.rpartition(".")
            setattr(self.model.get_submodule(owner), field, layer)
            self._targets[target] = layer
        if not expected or expected != self._targets.keys():
            raise ValueError(f"Incomplete student coverage {sorted(expected-self._targets.keys())}")

    @torch.no_grad()
    def capture_teacher_eigenbasis(self, input_ids, attention_mask=None):
        """Project the teacher's inputs into the same k coordinates as the student."""
        if self.teacher is None:
            raise ValueError("An independent teacher is required")
        captured = {}
        hooks = []
        modes = [(m, m.training) for m in self.teacher.modules()]

        def capture(key):
            def hook(module, args):
                layer = self._targets[key]
                x = args[0].detach().float()
                captured[key] = (x @ layer.SVh_base.to(x).T).cpu()
            return hook

        try:
            self.teacher.eval()
            for name, module in self.teacher.named_modules():
                key = _layers._target(name)
                if key in self._targets:
                    hooks.append(module.register_forward_pre_hook(capture(key)))
            outputs = self.teacher(input_ids=input_ids.to(self.device),
                                   attention_mask=None if attention_mask is None else attention_mask.to(self.device),
                                   output_hidden_states=True, use_cache=False)
            if captured.keys() != self._targets.keys():
                raise ValueError(f"Missing teacher projections {sorted(self._targets.keys()-captured.keys())}")
            if not outputs.hidden_states or any(x is None for x in outputs.hidden_states):
                raise ValueError("Missing teacher hidden states")
            self._reference = tuple(x.detach().float().cpu().clone() for x in outputs.hidden_states)
        finally:
            for hook in hooks:
                hook.remove()
            for module, mode in modes:
                module.training = mode
        self._teacher_cache = captured
        for key, layer in self._targets.items():
            layer.set_teacher_reference(captured[key])
        return captured

    def drift_report(self):
        """Report per-layer cybernetic state for all tuned layers."""
        report = {'CONVERGENT': 0, 'DIVERGENT': 0, 'CRITICAL': 0, 'failures': []}
        for name, module in self.model.named_modules():
            if isinstance(module, TuneableHoloLinear) and module.tuneable is not None:
                regime = module.cyber.regime
                report[regime] += 1
                if module.cyber.failure_detected:
                    report['failures'].append({
                        'layer': f"{module.wt}:{module.layer_idx}",
                        'failure': module.cyber.failure_detected,
                        'R': module.cyber.R_history[-1] if module.cyber.R_history else 0,
                        'dR/dt': module.cyber.dR_dt,
                    })
        return report
    
    def trainable_parameters(self):
        return [] if self.tuner is None else [p for p in self.tuner.parameters() if p.requires_grad]

    def create_optimizer(self, lr=1e-3):
        self._optimizer = torch.optim.Adam(self.trainable_parameters(), lr=lr)
        return self._optimizer

    def forward(self, input_ids, attention_mask=None, output_hidden_states=False, **kwargs):
        # Stream once per type. Never retain a graph across optimizer steps.
        try:
            if self._targets:
                groups = self.tuner.session.workspace[self.tuner.module_name]["groups"]
                for wt, group in groups.items():
                    for i, u in _layers.iter_layers(group, tune=self.tuner._tw(wt)):
                        self._targets[wt, i]._live_u = u
            return self.model(input_ids=input_ids.to(self.device),
                              attention_mask=None if attention_mask is None else attention_mask.to(self.device),
                              output_hidden_states=output_hidden_states, **kwargs)
        finally:
            for layer in self._targets.values():
                layer._live_u = None

    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)

    def train(self):
        self.model.train()
        return self

    def eval(self):
        self.model.eval()
        return self

    def to(self, device):
        self.device = device
        self.model.to(device)
        return self

    def parameters(self):
        return self.trainable_parameters()

    @torch.no_grad()
    def _control_residuals(self):
        # Modulate learning, never the output of a layer that must be exportable.
        for (_, i), layer in self._targets.items():
            grad = layer.tuneable.res_gate.grad
            if grad is None:
                continue
            state = layer.cyber
            if state.regime == "CONVERGENT":
                grad[i].zero_()
            elif state.regime == "DIVERGENT":
                grad[i].mul_(1.0 - state.R_history[-1])


def auto_tune_cybernetic(teacher_model, student_tuner, calibration_texts, tokenizer,
                         epochs=5, lr=1e-3, device="cuda", *, student_model=None,
                         verifier=None, verify_every=2):
    """Cache independent targets once, then fit only the live cassette deltas."""
    if epochs < 1 or verify_every < 1:
        raise ValueError("epochs and verify_every must be positive")
    if student_model is None:
        student_model = deepcopy(teacher_model)
    if set(student_model.modules()).intersection(teacher_model.modules()) or (
            set(student_model.parameters()).intersection(teacher_model.parameters())):
        raise ValueError("Teacher and student must be independent models")
    student_model.requires_grad_(False).eval()
    student = TuneableHoloModel(student_model, tuneable_wormhole=student_tuner, trainable=True,
                                teacher_model=teacher_model, device=device)
    if getattr(tokenizer, "pad_token", None) is None:
        tokenizer.pad_token = tokenizer.eos_token
    batch = tokenizer(calibration_texts, return_tensors="pt", padding=True, truncation=True, max_length=64)
    ids, mask = batch["input_ids"], batch.get("attention_mask")
    student.capture_teacher_eigenbasis(ids, mask)
    reference = student._reference
    optimizer = student.create_optimizer(lr)
    initial = deepcopy(student_tuner.state_dict())
    try:
        for epoch in range(1, epochs + 1):
            optimizer.zero_grad(set_to_none=True)
            states = student(ids, mask, output_hidden_states=True, use_cache=False).hidden_states
            if len(states) != len(reference) or any(
                    x is None or x.shape != y.shape for x, y in zip(states, reference)):
                raise ValueError("Incomplete student hidden states")
            loss = torch.stack([F.mse_loss(x.float(), y.to(x.device))
                                for x, y in zip(states, reference)]).mean()
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite calibration loss")
            loss.backward()
            student._control_residuals()
            for wt in student_tuner._wt_map:
                grad = student_tuner._tw(wt).svh_gamma.grad
                if grad is None or not torch.isfinite(grad).all():
                    raise ValueError(f"Missing or nonfinite projection gradient for {wt}")
            torch.nn.utils.clip_grad_norm_(student.trainable_parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            drift = student.drift_report()
            print(f"Epoch {epoch}/{epochs} MSE {loss.item():.8g} "
                  f"convergent {drift['CONVERGENT']} critical {drift['CRITICAL']}")
            if verifier is not None and (epoch % verify_every == 0 or epoch == epochs):
                verifier(student_tuner, epoch)
    except Exception:
        student_tuner.load_state_dict(initial)
        optimizer.zero_grad(set_to_none=True)
        raise
    finally:
        # References describe just the calibration batch. Later inference can
        # have a different batch size, prompt length, and attention mask.
        for layer in student._targets.values():
            layer._teacher_h_cache = None
        student._teacher_cache.clear()
    return student_tuner


class TruthAnchor:
    """Compare sampled, export-ready weights against local raw safetensors."""

    def __init__(self, safetensors_dir, safetensors_index_path=None):
        self.sf_dir = Path(safetensors_dir)
        self.sf_index_path = (Path(safetensors_index_path) if safetensors_index_path else
                              self.sf_dir / "model.safetensors.index.json")
        self.index = None
        if self.sf_index_path.is_file():
            self.index = json.loads(self.sf_index_path.read_text())["weight_map"]
        self.verification_count = 0
        self.failures = []
        self.silence_triggered = False

    def _load_raw_weight(self, weight_key):
        from safetensors import safe_open

        if self.index is not None:
            if weight_key not in self.index:
                return None
            shards = [self.sf_dir / self.index[weight_key]]
        else:
            shards = sorted(self.sf_dir.glob("*.safetensors"))
        for shard in shards:
            with safe_open(str(shard), framework="pt", device="cpu") as reader:
                if weight_key in reader.keys():
                    return reader.get_tensor(weight_key).float()
        return None

    @torch.no_grad()
    def verify_layer(self, weight_key, U_student, SVh_student, U_teacher=None, SVh_teacher=None):
        """Try alternate checkpoint names only if the primary key is absent."""
        raw = self._load_raw_weight(weight_key)
        if raw is None and weight_key.startswith("model.language_model.layers."):
            raw = self._load_raw_weight(weight_key.replace("model.language_model.", "model.", 1))
        if raw is None:
            return None, False, "NO_GROUND_TRUTH"
        weight = U_student.float().cpu() @ SVh_student.float().cpu()
        if weight.shape != raw.shape:
            return None, False, "SHAPE_MISMATCH"

        def cosine(matrix):
            return F.cosine_similarity(matrix.flatten(), raw.flatten(), dim=0).item()

        cos_student = cosine(weight)
        score = cos_student ** 2
        if not math.isfinite(score):
            return None, False, "NONFINITE"
        if score < 0.3:
            self.silence_triggered = True
            return score, False, "TA-004_SILENCE"
        if score < 0.7 or cos_student < 0:
            return score, False, "TA-005_REVISION"
        if U_teacher is not None or SVh_teacher is not None:
            if U_teacher is None or SVh_teacher is None:
                return score, False, "INCOMPLETE_TEACHER"
            teacher = U_teacher.float().cpu() @ SVh_teacher.float().cpu()
            if teacher.shape != raw.shape:
                return score, False, "TEACHER_SHAPE_MISMATCH"
            cos_teacher = cosine(teacher)
            if not math.isfinite(cos_teacher) or cos_student < cos_teacher - 0.05:
                return score, False, "TA-006_DEGRADED"
        self.verification_count += 1
        return score, True, "PASS"

    @torch.no_grad()
    def verify_random_layers(self, wormhole_session, teacher_holo_dict, n_samples=5,
                             weight_prefix="model.language_model.layers"):
        """A tuner supplies the exact tensor dictionary its merge would serialize."""
        if hasattr(wormhole_session, "merged_state"):
            worm = wormhole_session.merged_state()
        else:
            worm = wormhole_session.workspace.get("llm", {}).get("worm", {})
        groups, shared = _layers.parse_groups(worm)
        candidates = [(wt, i) for wt, g in groups.items() for i in _layers.layer_ids(g)]
        if not candidates or n_samples < 1:
            raise ValueError("No layers available for external verification")
        sampled = random.sample(candidates, min(n_samples, len(candidates)))
        passed = 0
        failures = []
        for wt, i in sampled:
            key = (_layers._factor_name(wt, i) if wt.startswith(_layers._VISION)
                   else f"{weight_prefix}.{i}.{wt}")
            if wt not in shared:
                score, ok, verdict = None, False, "MISSING_SVH"
            else:
                score, ok, verdict = self.verify_layer(
                    key, _layers.reconstruct(groups[wt], i), shared[wt],
                    teacher_holo_dict.get(key + ".U"), teacher_holo_dict.get(key + ".SVh"))
            if ok:
                passed += 1
            else:
                failures.append(dict(wt=wt, layer=i, R=score, verdict=verdict))
                if self.silence_triggered:
                    break
        self.failures.extend(failures)
        return passed, len(failures), failures


def safe_auto_tune(teacher_model, student_tuner, calibration_texts, tokenizer,
                   safetensors_dir, epochs=5, lr=1e-3, device="cuda", verify_every=2, *,
                   student_model=None):
    """Verify after each interval and the final update. Roll back failed runs."""
    anchor = TruthAnchor(safetensors_dir)
    teacher = {}
    for name, module in teacher_model.named_modules():
        target = _layers._target(name)
        if target is not None and hasattr(module, "U") and hasattr(module, "SVh"):
            base = _layers._factor_name(*target)
            teacher[base + ".U"] = module.U.detach()
            teacher[base + ".SVh"] = module.SVh.detach()

    def verify(tuner, epoch):
        passed, failed, failures = anchor.verify_random_layers(tuner, teacher, n_samples=5)
        print(f"External verification at epoch {epoch} passed {passed}, failed {failed}")
        if failed or not passed:
            raise ValueError(f"External verification failed at epoch {epoch}: {failures}")

    return auto_tune_cybernetic(teacher_model, student_tuner, calibration_texts, tokenizer,
                                epochs=epochs, lr=lr, device=device, student_model=student_model,
                                verifier=verify, verify_every=verify_every)


def main():
    print("Use auto_tune_cybernetic(teacher_model, student_tuner, texts, tokenizer)")
    print("Use safe_auto_tune with local safetensors for periodic raw-weight verification.")


if __name__ == "__main__":
    main()
