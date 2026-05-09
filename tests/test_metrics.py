"""Tests for MetricsStore."""
import time
import pytest
from pytorchdoctor.metrics import MetricsStore, StepMetrics


def make_step(step=0, epoch=0, loss=0.5, grad_norm=1.0, grad_max=0.5,
              memory_mb=50.0, dead_neuron_pct=5.0, layer_grad_norms=None):
    return StepMetrics(step=step, epoch=epoch, loss=loss, grad_norm=grad_norm,
        grad_max=grad_max, memory_mb=memory_mb, dead_neuron_pct=dead_neuron_pct,
        layer_grad_norms=layer_grad_norms or {"layer.weight": 0.8})


class TestMetricsStore:
    def test_empty_store_has_zero_length(self, tmp_path):
        store = MetricsStore(path=tmp_path / "metrics.json")
        assert len(store) == 0

    def test_latest_returns_none_when_empty(self, tmp_path):
        store = MetricsStore(path=tmp_path / "metrics.json")
        assert store.latest() is None

    def test_record_increments_length(self, tmp_path):
        store = MetricsStore(path=tmp_path / "metrics.json")
        store.record(make_step(step=0))
        store.record(make_step(step=1))
        assert len(store) == 2

    def test_latest_returns_last_recorded(self, tmp_path):
        store = MetricsStore(path=tmp_path / "metrics.json")
        store.record(make_step(step=0, loss=0.9))
        store.record(make_step(step=1, loss=0.5))
        assert store.latest().loss == 0.5

    def test_losses_returns_list(self, tmp_path):
        store = MetricsStore(path=tmp_path / "metrics.json")
        for i, l in enumerate([0.9, 0.7, 0.5]):
            store.record(make_step(step=i, loss=l))
        assert store.losses() == [0.9, 0.7, 0.5]

    def test_clear_resets_store(self, tmp_path):
        store = MetricsStore(path=tmp_path / "metrics.json")
        store.record(make_step())
        store.clear()
        assert len(store) == 0
        assert store.latest() is None

    def test_file_is_created_on_init(self, tmp_path):
        path = tmp_path / "metrics.json"
        MetricsStore(path=path)
        assert path.exists()

    def test_serialization_round_trip(self, tmp_path):
        path = tmp_path / "metrics.json"
        store = MetricsStore(path=path)
        m = make_step(step=5, loss=0.123, grad_norm=2.5)
        store.record(m)
        loaded = MetricsStore.load_from_file(path)
        assert len(loaded) == 1
        assert loaded.latest().loss == pytest.approx(0.123)
        assert loaded.latest().grad_norm == pytest.approx(2.5)

    def test_step_metrics_to_dict(self):
        m = make_step(step=3, epoch=1)
        d = m.to_dict()
        assert d["step"] == 3
        assert d["epoch"] == 1
        assert "loss" in d
        assert "layer_grad_norms" in d
