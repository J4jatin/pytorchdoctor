"""PyTorchDoctor - AI-powered agentic debugging for PyTorch training loops."""

from .metrics import MetricsStore
from .agent import DiagnosticsAgent

try:
    from .monitor import TrainingMonitor
except ImportError:
    TrainingMonitor = None  # torch not installed

__version__ = "0.1.0"
__all__ = ["TrainingMonitor", "DiagnosticsAgent", "MetricsStore"]
