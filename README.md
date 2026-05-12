# 🩺 PyTorchDoctor

**AI-powered agentic debugging and visualization system for PyTorch training loops.**

PyTorchDoctor plugs into any PyTorch training loop with a single line of code. A built-in AI agent watches your training in real time, auto-diagnoses problems — exploding gradients, vanishing gradients, dead neurons, loss plateaus — and tells you exactly how to fix them. A live Streamlit dashboard visualizes everything as it happens.

> Built as a portfolio project targeting Apple VCV / MLOps roles that require agentic AI workflows, ML debugging infrastructure, and CI/CD.

---

## ✨ Features

| Feature | Description |
|---|---|
| **AI Agentic Workflow** | Rule-based + optional Claude API agent reads metrics each step and outputs plain-English fixes |
| **PyTorch Hook Monitor** | Zero-overhead hooks capture grad norms, dead neurons, memory, per-layer stats |
| **Live Dashboard** | Streamlit + Plotly: loss curve, gradient norms, dead neuron %, memory, layer-wise bar chart |
| **Problem Detection** | NaN/Inf loss · Exploding gradients · Vanishing gradients · Dead neurons · Loss plateau |
| **CI/CD** | GitHub Actions runs pytest on Python 3.10 and 3.11 on every push |
| **29 tests** | pytest covering MetricsStore, TrainingMonitor hooks, and all agent rules |

---

## 🚀 Quick Start

```bash
# 1. Clone and install
git clone https://github.com/J4jatin/pytorchdoctor
cd pytorchdoctor
pip install -r requirements.txt

# 2. Run the broken training demo (agent catches problems live)
python examples/broken_training.py

# 3. Open the live dashboard in a second terminal
streamlit run dashboard.py

# 4. Or run the healthy training demo
python examples/healthy_training.py
```

---

## 🔌 One-line integration

Add PyTorchDoctor to any existing training loop in 4 lines:

```python
from pytorchdoctor import TrainingMonitor, DiagnosticsAgent, MetricsStore

store = MetricsStore()
monitor = TrainingMonitor(model, store)   # registers forward hooks automatically
agent  = DiagnosticsAgent(store)

# Inside your training loop, after loss.backward():
metrics   = monitor.on_step_end(step, epoch, loss.item(), optimizer)
diagnosis = agent.diagnose()
print(diagnosis.summary)
```

---

## 🤖 Agentic Workflow Architecture

```
Training Loop
     │
     ▼
TrainingMonitor (PyTorch hooks)
     │  captures: loss, grad_norm, grad_max,
     │            dead_neuron_pct, layer_norms, memory_mb
     ▼
MetricsStore (thread-safe JSON)
     │
     ▼
DiagnosticsAgent
     ├── Rule engine  →  Issue(code, severity, message, fix)
     └── Claude API   →  natural-language paragraph (optional)
             │
             ▼
     Diagnosis(overall: OK | WARNING | CRITICAL, issues[], summary)
             │
             ▼
     Streamlit Dashboard  ←  polls metrics.json every 2s
```

The agent is a true **agentic system**: it observes training state autonomously, decides which rules fire, aggregates severity across multiple simultaneous issues, and outputs structured, actionable fixes — all without human input.

---

## 🔍 What the Agent Detects

| Code | Severity | Trigger | Fix |
|---|---|---|---|
| `NAN_LOSS` | 🔴 CRITICAL | loss is NaN or Inf | Reduce LR 10×, add grad clipping |
| `EXPLODING_GRADIENT` | 🔴 CRITICAL | grad norm > 100 | `clip_grad_norm_(params, 1.0)` |
| `VANISHING_GRADIENT` | 🔴 CRITICAL | grad norm < 1e-4 | Switch to GELU, add residuals |
| `DEAD_NEURONS_CRITICAL` | 🔴 CRITICAL | dead % ≥ 50 | LeakyReLU, fix weight init |
| `DEAD_NEURONS_WARNING` | 🟡 WARNING | dead % ≥ 20 | LeakyReLU (negative_slope=0.01) |
| `GRADIENT_SPIKE` | 🟡 WARNING | max grad > 1000 | Add BatchNorm / LayerNorm |
| `LOSS_PLATEAU` | 🟡 WARNING | <0.001 improvement over 10 steps | ReduceLROnPlateau scheduler |

---

## 🧪 Tests

```bash
pytest tests/ -v --cov=pytorchdoctor --cov-report=term-missing
```

29 tests across 3 modules — all pass. GitHub Actions runs this on every push.

```
tests/test_metrics.py   — 9 tests  (MetricsStore serialization, thread safety, CRUD)
tests/test_agent.py     — 14 tests (all rule triggers, severities, edge cases)
tests/test_monitor.py   — 6 tests  (PyTorch hook integration, grad stats, dead neurons)
```

---

## 📁 Project Structure

```
pytorchdoctor/
├── pytorchdoctor/
│   ├── __init__.py       # public API: TrainingMonitor, DiagnosticsAgent, MetricsStore
│   ├── metrics.py        # StepMetrics dataclass + thread-safe JSON store
│   ├── monitor.py        # PyTorch forward/grad hooks, dead neuron detection
│   └── agent.py          # rule engine + optional Claude API integration
├── examples/
│   ├── healthy_training.py   # MNIST demo — converges normally
│   └── broken_training.py    # MNIST demo — bad LR/init, agent catches all issues
├── tests/
│   ├── test_metrics.py
│   ├── test_agent.py
│   └── test_monitor.py
├── dashboard.py          # streamlit run dashboard.py
├── .github/workflows/ci.yml
├── requirements.txt
└── pyproject.toml
```

---

## ⚙️ Claude API (optional)

For richer natural-language summaries, set your Anthropic key:

```bash
export ANTHROPIC_API_KEY=sk-ant-...
```

Then enable it:

```python
agent = DiagnosticsAgent(store, use_claude_api=True)
```

Without the key, the agent uses the built-in rule engine — works fully offline.

---

## 🛠 Tech Stack

`Python` · `PyTorch` · `Streamlit` · `Plotly` · `pytest` · `GitHub Actions` · `Anthropic Claude API`

---

## 👤 Author

**Jattin Shah** — MSc Applied AI, TU Dresden  
[github.com/J4jatin](https://github.com/J4jatin) · [linkedin.com/in/jattin-shah](https://linkedin.com/in/jattin-shah) · jattinshahgli@gmail.com
