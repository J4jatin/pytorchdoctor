"""Tests for TrainingMonitor - uses torch stub when torch not installed."""
import sys, types
from unittest.mock import MagicMock

def _make_torch_stub():
    torch_mod = types.ModuleType("torch")
    nn_mod = types.ModuleType("torch.nn")
    class Module:
        def named_parameters(self): return []
        def named_modules(self): return []
        def parameters(self): return []
    class ReLU(Module): pass
    nn_mod.Module = Module
    nn_mod.ReLU = ReLU
    nn_mod.LeakyReLU = ReLU
    nn_mod.GELU = ReLU
    nn_mod.SiLU = ReLU
    torch_mod.nn = nn_mod
    torch_mod.cuda = MagicMock()
    torch_mod.cuda.is_available = MagicMock(return_value=False)
    torch_mod.cuda.max_memory_allocated = MagicMock(return_value=0)
    sys.modules["torch"] = torch_mod
    sys.modules["torch.nn"] = nn_mod

try:
    import torch
    import torch.nn as nn
except ImportError:
    _make_torch_stub()
    import torch
    import torch.nn as nn

import pytest
from pytorchdoctor.metrics import MetricsStore
from pytorchdoctor.monitor import TrainingMonitor


def _grad_tensor(val):
    class G:
        def detach(self): return self
        def norm(self, p): return type('T', (), {'item': lambda s: float(val)})()
        def abs(self): return type('A', (), {'max': lambda s: type('T', (), {'item': lambda s2: float(abs(val))})()})()
    return G()


def make_model_with_grads():
    class FakeParam:
        def __init__(self, v): self.grad = _grad_tensor(v)
        def nelement(self): return 10
        def element_size(self): return 4
    class FakeModel(nn.Module):
        def named_parameters(self):
            return [("layer1.weight", FakeParam(2.0)), ("layer2.weight", FakeParam(0.5))]
        def named_modules(self): return []
        def parameters(self): return [FakeParam(2.0), FakeParam(0.5)]
    return FakeModel()


class TestTrainingMonitor:
    def test_monitor_records_step_in_store(self, tmp_path):
        model = make_model_with_grads()
        store = MetricsStore(path=tmp_path / "m.json")
        monitor = TrainingMonitor(model, store)
        monitor.on_step_end(step=0, epoch=0, loss=0.42)
        assert len(store) == 1

    def test_loss_is_stored_correctly(self, tmp_path):
        model = make_model_with_grads()
        store = MetricsStore(path=tmp_path / "m.json")
        monitor = TrainingMonitor(model, store)
        monitor.on_step_end(step=0, epoch=0, loss=0.77)
        assert store.latest().loss == pytest.approx(0.77)

    def test_step_and_epoch_recorded(self, tmp_path):
        model = make_model_with_grads()
        store = MetricsStore(path=tmp_path / "m.json")
        monitor = TrainingMonitor(model, store)
        monitor.on_step_end(step=5, epoch=2, loss=0.3)
        m = store.latest()
        assert m.step == 5 and m.epoch == 2

    def test_grad_norm_is_non_negative(self, tmp_path):
        model = make_model_with_grads()
        store = MetricsStore(path=tmp_path / "m.json")
        monitor = TrainingMonitor(model, store)
        m = monitor.on_step_end(step=0, epoch=0, loss=0.5)
        assert m.grad_norm >= 0

    def test_layer_grad_norms_populated(self, tmp_path):
        model = make_model_with_grads()
        store = MetricsStore(path=tmp_path / "m.json")
        monitor = TrainingMonitor(model, store)
        m = monitor.on_step_end(step=0, epoch=0, loss=0.5)
        assert len(m.layer_grad_norms) == 2
        assert "layer1.weight" in m.layer_grad_norms

    def test_memory_mb_non_negative(self, tmp_path):
        model = make_model_with_grads()
        store = MetricsStore(path=tmp_path / "m.json")
        monitor = TrainingMonitor(model, store)
        m = monitor.on_step_end(step=0, epoch=0, loss=0.5)
        assert m.memory_mb >= 0

    def test_multiple_steps_accumulate(self, tmp_path):
        model = make_model_with_grads()
        store = MetricsStore(path=tmp_path / "m.json")
        monitor = TrainingMonitor(model, store)
        for i in range(5):
            monitor.on_step_end(step=i, epoch=0, loss=1.0 / (i + 1))
        assert len(store) == 5
