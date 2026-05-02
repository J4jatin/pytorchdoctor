"""DiagnosticsAgent - AI-driven agentic system for ML training diagnosis."""

from __future__ import annotations
import os, math
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional
from .metrics import MetricsStore, StepMetrics


class Severity(str, Enum):
    OK = "OK"
    WARNING = "WARNING"
    CRITICAL = "CRITICAL"


@dataclass
class Issue:
    code: str
    severity: Severity
    message: str
    fix: str


@dataclass
class Diagnosis:
    step: int
    epoch: int
    loss: float
    overall: Severity
    issues: list[Issue] = field(default_factory=list)
    summary: str = ""

    @property
    def is_healthy(self) -> bool:
        return self.overall == Severity.OK

    def to_dict(self) -> dict:
        return {
            "step": self.step, "epoch": self.epoch, "loss": self.loss,
            "overall": self.overall.value,
            "issues": [{"code": i.code, "severity": i.severity.value,
                        "message": i.message, "fix": i.fix} for i in self.issues],
            "summary": self.summary,
        }


class Thresholds:
    GRAD_NORM_EXPLODE = 100.0
    GRAD_NORM_VANISH = 1e-4
    LOSS_PLATEAU_WINDOW = 10
    LOSS_PLATEAU_DELTA = 0.001
    DEAD_NEURON_WARNING = 20.0
    DEAD_NEURON_CRITICAL = 50.0
    GRAD_MAX_SPIKE = 1000.0


class DiagnosticsAgent:
    def __init__(self, store: MetricsStore, use_claude_api: bool = False, api_key=None):
        self.store = store
        self._use_claude = use_claude_api
        self._api_key = api_key or os.getenv("ANTHROPIC_API_KEY", "")

    def diagnose(self) -> Optional[Diagnosis]:
        latest = self.store.latest()
        if latest is None:
            return None
        diagnosis = self._rule_based(latest)
        if self._use_claude and self._api_key:
            diagnosis.summary = self._claude_summary(diagnosis, latest)
        else:
            diagnosis.summary = self._local_summary(diagnosis)
        return diagnosis

    def _rule_based(self, m: StepMetrics) -> Diagnosis:
        issues = []

        if math.isnan(m.loss) or math.isinf(m.loss):
            issues.append(Issue(code="NAN_LOSS", severity=Severity.CRITICAL,
                message="Loss is NaN/Inf - training has completely diverged.",
                fix="Reduce learning rate by 10x, add gradient clipping (max_norm=1.0), and check for division-by-zero in your loss function."))

        if m.grad_norm > Thresholds.GRAD_NORM_EXPLODE:
            issues.append(Issue(code="EXPLODING_GRADIENT", severity=Severity.CRITICAL,
                message=f"Gradient norm is {m.grad_norm:.1f} - gradients are exploding.",
                fix="Add torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0) before optimizer.step()."))
        elif m.grad_max > Thresholds.GRAD_MAX_SPIKE:
            issues.append(Issue(code="GRADIENT_SPIKE", severity=Severity.WARNING,
                message=f"Max gradient value {m.grad_max:.1f} detected - a layer may be unstable.",
                fix="Inspect layer-wise gradient norms and consider adding layer normalization or batch normalization."))

        if 0 < m.grad_norm < Thresholds.GRAD_NORM_VANISH:
            issues.append(Issue(code="VANISHING_GRADIENT", severity=Severity.CRITICAL,
                message=f"Gradient norm is {m.grad_norm:.2e} - gradients are vanishing.",
                fix="Switch activation functions to ReLU/GELU, add residual connections, or reduce network depth."))

        if m.dead_neuron_pct >= Thresholds.DEAD_NEURON_CRITICAL:
            issues.append(Issue(code="DEAD_NEURONS_CRITICAL", severity=Severity.CRITICAL,
                message=f"{m.dead_neuron_pct:.1f}% of neurons are dead (zero activation).",
                fix="Switch from ReLU to LeakyReLU or ELU, reduce learning rate, and check weight initialization."))
        elif m.dead_neuron_pct >= Thresholds.DEAD_NEURON_WARNING:
            issues.append(Issue(code="DEAD_NEURONS_WARNING", severity=Severity.WARNING,
                message=f"{m.dead_neuron_pct:.1f}% of neurons are dead - early dying-ReLU problem.",
                fix="Consider LeakyReLU (negative_slope=0.01) and ensure learning rate is not too high."))

        plateau = self._check_plateau()
        if plateau:
            issues.append(plateau)

        severities = [i.severity for i in issues]
        if Severity.CRITICAL in severities:
            overall = Severity.CRITICAL
        elif Severity.WARNING in severities:
            overall = Severity.WARNING
        else:
            overall = Severity.OK

        return Diagnosis(step=m.step, epoch=m.epoch, loss=m.loss, overall=overall, issues=issues)

    def _check_plateau(self) -> Optional[Issue]:
        losses = self.store.losses()
        w = Thresholds.LOSS_PLATEAU_WINDOW
        if len(losses) < w:
            return None
        window = losses[-w:]
        if abs(window[0] - window[-1]) < Thresholds.LOSS_PLATEAU_DELTA:
            return Issue(code="LOSS_PLATEAU", severity=Severity.WARNING,
                message=f"Loss has not improved by more than {Thresholds.LOSS_PLATEAU_DELTA} over the last {w} steps.",
                fix="Try reducing learning rate by 2-5x, increase batch size, or add a ReduceLROnPlateau scheduler.")
        return None

    def _local_summary(self, d: Diagnosis) -> str:
        if d.overall == Severity.OK:
            return f"Step {d.step}: Training is healthy. Loss={d.loss:.4f}, no critical issues detected."
        codes = ", ".join(i.code for i in d.issues)
        fixes = " | ".join(i.fix for i in d.issues[:2])
        return f"Step {d.step}: {d.overall.value} - issues detected: {codes}. Recommended actions: {fixes}"

    def _claude_summary(self, d: Diagnosis, m: StepMetrics) -> str:
        try:
            import anthropic
            client = anthropic.Anthropic(api_key=self._api_key)
            issues_text = "\n".join(
                f"- {i.code} ({i.severity.value}): {i.message} Fix: {i.fix}"
                for i in d.issues
            ) or "No issues detected."
            prompt = f"You are an expert ML engineer. Current training state: Step={m.step}, Loss={m.loss:.6f}, GradNorm={m.grad_norm:.4f}, DeadNeurons={m.dead_neuron_pct:.1f}%. Issues:\n{issues_text}\nIn 2-3 sentences, give a clear, actionable diagnosis."
            response = client.messages.create(model="claude-haiku-4-5-20251001", max_tokens=256,
                messages=[{"role": "user", "content": prompt}])
            return response.content[0].text.strip()
        except Exception as e:
            return self._local_summary(d) + f" (Claude API unavailable: {e})"
