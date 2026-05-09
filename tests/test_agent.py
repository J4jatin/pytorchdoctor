"""Tests for DiagnosticsAgent rule-based engine."""
import pytest
from pytorchdoctor.metrics import MetricsStore, StepMetrics
from pytorchdoctor.agent import DiagnosticsAgent, Severity


def make_store(tmp_path, steps):
    store = MetricsStore(path=tmp_path / "m.json")
    for s in steps:
        store.record(s)
    return store


def step(loss=0.5, grad_norm=1.0, grad_max=0.5, dead_pct=0.0, s=0):
    return StepMetrics(step=s, epoch=0, loss=loss, grad_norm=grad_norm, grad_max=grad_max,
        memory_mb=50.0, dead_neuron_pct=dead_pct, layer_grad_norms={"w": grad_norm})


class TestAgentRuleEngine:
    def test_healthy_training_returns_ok(self, tmp_path):
        store = make_store(tmp_path, [step(loss=0.3, grad_norm=1.0)])
        d = DiagnosticsAgent(store).diagnose()
        assert d.overall == Severity.OK
        assert d.issues == []

    def test_nan_loss_is_critical(self, tmp_path):
        store = make_store(tmp_path, [step(loss=float("nan"))])
        d = DiagnosticsAgent(store).diagnose()
        assert d.overall == Severity.CRITICAL
        assert any(i.code == "NAN_LOSS" for i in d.issues)

    def test_inf_loss_is_critical(self, tmp_path):
        store = make_store(tmp_path, [step(loss=float("inf"))])
        d = DiagnosticsAgent(store).diagnose()
        assert d.overall == Severity.CRITICAL

    def test_exploding_gradient_detected(self, tmp_path):
        store = make_store(tmp_path, [step(grad_norm=500.0)])
        d = DiagnosticsAgent(store).diagnose()
        assert d.overall == Severity.CRITICAL
        assert any(i.code == "EXPLODING_GRADIENT" for i in d.issues)

    def test_vanishing_gradient_detected(self, tmp_path):
        store = make_store(tmp_path, [step(grad_norm=1e-6)])
        d = DiagnosticsAgent(store).diagnose()
        assert d.overall == Severity.CRITICAL
        assert any(i.code == "VANISHING_GRADIENT" for i in d.issues)

    def test_dead_neurons_warning_threshold(self, tmp_path):
        store = make_store(tmp_path, [step(dead_pct=25.0)])
        d = DiagnosticsAgent(store).diagnose()
        assert d.overall == Severity.WARNING
        assert any("DEAD_NEURONS" in i.code for i in d.issues)

    def test_dead_neurons_critical_threshold(self, tmp_path):
        store = make_store(tmp_path, [step(dead_pct=60.0)])
        d = DiagnosticsAgent(store).diagnose()
        assert d.overall == Severity.CRITICAL
        assert any("DEAD_NEURONS" in i.code for i in d.issues)

    def test_loss_plateau_detected(self, tmp_path):
        steps = [step(loss=0.5000 + i * 0.0001, s=i) for i in range(12)]
        store = make_store(tmp_path, steps)
        d = DiagnosticsAgent(store).diagnose()
        assert any(i.code == "LOSS_PLATEAU" for i in d.issues)

    def test_no_plateau_with_too_few_steps(self, tmp_path):
        steps = [step(loss=0.5, s=i) for i in range(5)]
        store = make_store(tmp_path, steps)
        d = DiagnosticsAgent(store).diagnose()
        assert not any(i.code == "LOSS_PLATEAU" for i in d.issues)

    def test_diagnose_returns_none_on_empty_store(self, tmp_path):
        store = MetricsStore(path=tmp_path / "empty.json")
        assert DiagnosticsAgent(store).diagnose() is None

    def test_summary_is_non_empty_string(self, tmp_path):
        store = make_store(tmp_path, [step(loss=0.4)])
        d = DiagnosticsAgent(store).diagnose()
        assert isinstance(d.summary, str) and len(d.summary) > 0

    def test_diagnosis_to_dict(self, tmp_path):
        store = make_store(tmp_path, [step(grad_norm=200.0)])
        d = DiagnosticsAgent(store).diagnose()
        dct = d.to_dict()
        assert "overall" in dct and "issues" in dct
        assert isinstance(dct["issues"], list)

    def test_gradient_spike_warning(self, tmp_path):
        store = make_store(tmp_path, [step(grad_norm=50.0, grad_max=1500.0)])
        d = DiagnosticsAgent(store).diagnose()
        assert any(i.code == "GRADIENT_SPIKE" for i in d.issues)

    def test_issue_has_fix(self, tmp_path):
        store = make_store(tmp_path, [step(grad_norm=500.0)])
        d = DiagnosticsAgent(store).diagnose()
        for issue in d.issues:
            assert len(issue.fix) > 0
