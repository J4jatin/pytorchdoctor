"""
Healthy training demo — 2-layer MLP on MNIST.
Loss converges smoothly, gradients stay stable.

Run from project root:
    python examples/healthy_training.py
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
# Tiny model (fast on CPU)
# -----------------------------------------------------------------------
class MLP(nn.Module):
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

    def forward(self, x):
        return self.net(x)


def main():
    print("🩺 PyTorchDoctor — Healthy Training Demo")
    print("=" * 50)

    # Data (downloads ~10MB on first run)
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),
    ])
    dataset = datasets.MNIST("./data", train=True, download=True, transform=transform)
    loader = DataLoader(dataset, batch_size=256, shuffle=True)

    model = MLP()
    optimizer = optim.Adam(model.parameters(), lr=1e-3)   # good LR
    criterion = nn.CrossEntropyLoss()

    store = MetricsStore()
    monitor = TrainingMonitor(model, store)
    agent = DiagnosticsAgent(store)

    step = 0
    for epoch in range(3):
        for batch_idx, (data, target) in enumerate(loader):
            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()

            metrics = monitor.on_step_end(step, epoch, loss.item(), optimizer)

            if step % 20 == 0:
                diagnosis = agent.diagnose()
                status = diagnosis.overall.value if diagnosis else "N/A"
                print(
                    f"  Epoch {epoch} | Step {step:4d} | "
                    f"Loss {metrics.loss:.4f} | "
                    f"GradNorm {metrics.grad_norm:.4f} | "
                    f"Status: {status}"
                )

            step += 1

    print("\n✅ Training complete — open dashboard to view full history.")
    monitor.remove_hooks()


if __name__ == "__main__":
    main()
