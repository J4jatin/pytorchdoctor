"""
Broken training demo — intentionally bad hyperparameters to trigger agent warnings.

Problems introduced:
  - Learning rate 100× too high  → exploding gradients
  - No gradient clipping         → loss diverges
  - Poor weight init             → dead neurons

The AI agent catches all of these and prints fixes.

Run from project root:
    python examples/broken_training.py
Then open dashboard:
    streamlit run dashboard.py
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

from pytorchdoctor import TrainingMonitor, DiagnosticsAgent, MetricsStore


# -----------------------------------------------------------------------
# Model with intentionally bad init to create dead neurons
# -----------------------------------------------------------------------
class BadMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(784, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 10),
        )
        # Bad init: very large weights → exploding activations → dying ReLUs
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0.0, std=5.0)
                nn.init.constant_(m.bias, -2.0)   # biases push ReLUs dead

    def forward(self, x):
        return self.net(x)


def main():
    print("🩺 PyTorchDoctor — BROKEN Training Demo (agent should catch issues)")
    print("=" * 60)

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),
    ])
    dataset = datasets.MNIST("./data", train=True, download=True, transform=transform)
    loader = DataLoader(dataset, batch_size=64, shuffle=True)

    model = BadMLP()
    optimizer = optim.SGD(model.parameters(), lr=0.5)  # WAY too high
    criterion = nn.CrossEntropyLoss()

    store = MetricsStore()
    monitor = TrainingMonitor(model, store)
    agent = DiagnosticsAgent(store)

    step = 0
    for epoch in range(2):
        for batch_idx, (data, target) in enumerate(loader):
            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)

            import math
            if math.isnan(loss.item()) or math.isinf(loss.item()):
                print(f"\n  ⚠️  Loss is NaN/Inf at step {step}. Stopping.")
                metrics = monitor.on_step_end(step, epoch, float("nan"), optimizer)
                diagnosis = agent.diagnose()
                _print_diagnosis(diagnosis)
                monitor.remove_hooks()
                return

            loss.backward()
            # NOTE: No gradient clipping — intentional bug
            optimizer.step()

            metrics = monitor.on_step_end(step, epoch, loss.item(), optimizer)

            if step % 10 == 0:
                diagnosis = agent.diagnose()
                _print_diagnosis(diagnosis)

            step += 1
            if step > 60:   # keep demo short
                break
        if step > 60:
            break

    print("\n🏁 Demo complete — check the dashboard for full visualizations.")
    monitor.remove_hooks()


def _print_diagnosis(diagnosis):
    if diagnosis is None:
        return
    emoji = {"OK": "✅", "WARNING": "⚠️", "CRITICAL": "🚨"}.get(diagnosis.overall.value, "❓")
    print(f"\n  {emoji} Agent says [{diagnosis.overall.value}]: {diagnosis.summary}")
    for issue in diagnosis.issues:
        print(f"     • {issue.code}: {issue.fix}")


if __name__ == "__main__":
    main()
