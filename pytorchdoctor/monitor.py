"""TrainingMonitor - wraps any PyTorch training loop and records diagnostics."""

from __future__ import annotations
import math
from typing import Optional
import torch
import torch.nn as nn
from .metrics import MetricsStore, StepMetrics


class TrainingMonitor:
    def __init__(self, model: nn.Module, store: Optional[MetricsStore] = None, dead_threshold: float = 1e-6):
        self.model = model
        self.store = store if store is not None else MetricsStore()
        self.dead_threshold = dead_threshold
        self._activation_cache: dict = {}
        self._hooks: list = []
        self._register_activation_hooks()

    def on_step_end(self, step: int, epoch: int, loss: float, optimizer=None) -> StepMetrics:
        grad_norm, grad_max, layer_norms = self._compute_grad_stats()
        memory_mb = self._memory_mb()
        dead_pct = self._dead_neuron_pct()
        metrics = StepMetrics(step=step, epoch=epoch, loss=float(loss),
            grad_norm=grad_norm, grad_max=grad_max, memory_mb=memory_mb,
            dead_neuron_pct=dead_pct, layer_grad_norms=layer_norms)
        self.store.record(metrics)
        self._activation_cache.clear()
        return metrics

    def remove_hooks(self) -> None:
        for h in self._hooks:
            h.remove()
        self._hooks.clear()

    def _register_activation_hooks(self) -> None:
        activation_types = tuple(cls for cls in (
            getattr(nn, "ReLU", None), getattr(nn, "LeakyReLU", None),
            getattr(nn, "GELU", None), getattr(nn, "SiLU", None)) if cls is not None)
        for name, module in self.model.named_modules():
            if activation_types and isinstance(module, activation_types):
                handle = module.register_forward_hook(self._make_activation_hook(name))
                self._hooks.append(handle)

    def _make_activation_hook(self, name: str):
        def hook(module, input, output):
            self._activation_cache[name] = output.detach().cpu()
        return hook

    def _compute_grad_stats(self):
        total_norm_sq = 0.0
        max_abs = 0.0
        layer_norms = {}
        for name, param in self.model.named_parameters():
            if param.grad is not None:
                g = param.grad.detach()
                norm = g.norm(2).item()
                layer_norms[name] = round(norm, 6)
                total_norm_sq += norm ** 2
                abs_max = g.abs().max().item()
                if abs_max > max_abs:
                    max_abs = abs_max
        return round(math.sqrt(total_norm_sq), 6), round(max_abs, 6), layer_norms

    def _memory_mb(self) -> float:
        if torch.cuda.is_available():
            return round(torch.cuda.max_memory_allocated() / 1e6, 2)
        total_bytes = sum(p.nelement() * p.element_size() for p in self.model.parameters())
        return round(total_bytes / 1e6, 2)

    def _dead_neuron_pct(self) -> float:
        if not self._activation_cache:
            return 0.0
        total, dead = 0, 0
        for tensor in self._activation_cache.values():
            flat = tensor.abs().flatten()
            total += flat.numel()
            dead += (flat < self.dead_threshold).sum().item()
        return round(100.0 * dead / total, 2) if total > 0 else 0.0
