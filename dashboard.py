"""
PyTorchDoctor — Live Training Dashboard
Run: streamlit run dashboard.py
"""

import json
import time
from pathlib import Path

import plotly.graph_objects as go
import streamlit as st

METRICS_FILE = Path("pytorchdoctor_metrics") / "metrics.json"
REFRESH_INTERVAL = 2  # seconds

# -----------------------------------------------------------------------
# Page config
# -----------------------------------------------------------------------
st.set_page_config(
    page_title="PyTorchDoctor",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

# -----------------------------------------------------------------------
# Sidebar
# -----------------------------------------------------------------------
with st.sidebar:
    st.title("🩺 PyTorchDoctor")
    st.caption("AI-powered agentic ML training debugger")
    st.divider()

    auto_refresh = st.toggle("Auto-refresh every 2s", value=True)
    show_layer_norms = st.toggle("Show layer-wise grad norms", value=True)
    st.divider()
    st.markdown("**Severity legend**")
    st.markdown("🟢 OK  🟡 WARNING  🔴 CRITICAL")
    st.divider()
    st.caption("Start a training script to see live data here.")


# -----------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------

def load_metrics() -> dict:
    if not METRICS_FILE.exists():
        return {"steps": [], "updated_at": 0}
    try:
        return json.loads(METRICS_FILE.read_text())
    except Exception:
        return {"steps": [], "updated_at": 0}


def severity_color(sev: str) -> str:
    return {"OK": "#00c853", "WARNING": "#ffd600", "CRITICAL": "#d50000"}.get(sev, "#aaa")


def severity_emoji(sev: str) -> str:
    return {"OK": "🟢", "WARNING": "🟡", "CRITICAL": "🔴"}.get(sev, "⚪")


def run_agent_rules(steps: list[dict]) -> dict:
    """Lightweight rule-based agent that runs in the dashboard process."""
    if not steps:
        return {"overall": "OK", "issues": [], "summary": "No training data yet."}

    import math
    m = steps[-1]
    issues = []

    loss = m["loss"]
    grad_norm = m["grad_norm"]
    grad_max = m["grad_max"]
    dead_pct = m["dead_neuron_pct"]

    if math.isnan(loss) or math.isinf(loss):
        issues.append({"code": "NAN_LOSS", "severity": "CRITICAL",
                        "message": "Loss is NaN/Inf — training diverged.",
                        "fix": "Reduce LR 10×, add gradient clipping."})
    if grad_norm > 100:
        issues.append({"code": "EXPLODING_GRADIENT", "severity": "CRITICAL",
                        "message": f"Grad norm {grad_norm:.1f} — exploding gradients.",
                        "fix": "Add clip_grad_norm_(params, max_norm=1.0)."})
    elif grad_max > 1000:
        issues.append({"code": "GRADIENT_SPIKE", "severity": "WARNING",
                        "message": f"Max grad {grad_max:.1f} — layer instability.",
                        "fix": "Add layer normalization or batch normalization."})
    if 0 < grad_norm < 1e-4:
        issues.append({"code": "VANISHING_GRADIENT", "severity": "CRITICAL",
                        "message": f"Grad norm {grad_norm:.2e} — vanishing gradients.",
                        "fix": "Use GELU/ReLU activations, add residual connections."})
    if dead_pct >= 50:
        issues.append({"code": "DEAD_NEURONS", "severity": "CRITICAL",
                        "message": f"{dead_pct:.1f}% dead neurons — dying-ReLU collapse.",
                        "fix": "Switch to LeakyReLU, lower LR, check weight init."})
    elif dead_pct >= 20:
        issues.append({"code": "DEAD_NEURONS", "severity": "WARNING",
                        "message": f"{dead_pct:.1f}% dead neurons — early dying-ReLU.",
                        "fix": "Consider LeakyReLU (negative_slope=0.01)."})

    # Plateau check
    if len(steps) >= 10:
        window_losses = [s["loss"] for s in steps[-10:]]
        if abs(window_losses[0] - window_losses[-1]) < 0.001:
            issues.append({"code": "LOSS_PLATEAU", "severity": "WARNING",
                            "message": "No improvement in last 10 steps.",
                            "fix": "Reduce LR with scheduler (ReduceLROnPlateau)."})

    severities = [i["severity"] for i in issues]
    overall = "CRITICAL" if "CRITICAL" in severities else ("WARNING" if "WARNING" in severities else "OK")

    if overall == "OK":
        summary = f"Step {m['step']}: Training is healthy ✅  Loss={loss:.4f}"
    else:
        codes = ", ".join(i["code"] for i in issues)
        summary = f"Step {m['step']}: {overall} detected — {codes}. See fixes below."

    return {"overall": overall, "issues": issues, "summary": summary}


# -----------------------------------------------------------------------
# Main dashboard
# -----------------------------------------------------------------------

def render(data: dict):
    steps = data.get("steps", [])

    # ---- KPI row -------------------------------------------------------
    col1, col2, col3, col4, col5 = st.columns(5)
    diagnosis = run_agent_rules(steps)

    latest = steps[-1] if steps else {}
    col1.metric("Steps recorded", len(steps))
    col2.metric("Current loss", f"{latest.get('loss', 0):.4f}" if steps else "—")
    col3.metric("Grad norm", f"{latest.get('grad_norm', 0):.4f}" if steps else "—")
    col4.metric("Dead neurons", f"{latest.get('dead_neuron_pct', 0):.1f}%" if steps else "—")
    col5.metric("Memory (MB)", f"{latest.get('memory_mb', 0):.1f}" if steps else "—")

    st.divider()

    # ---- Agent diagnosis panel -----------------------------------------
    sev = diagnosis["overall"]
    emoji = severity_emoji(sev)
    color = severity_color(sev)

    st.markdown(f"### {emoji} AI Agent Diagnosis — **{sev}**")
    st.info(diagnosis["summary"])

    if diagnosis["issues"]:
        for issue in diagnosis["issues"]:
            with st.expander(
                f"{severity_emoji(issue['severity'])} {issue['code']} — {issue['message']}"
            ):
                st.markdown(f"**Fix:** {issue['fix']}")
    else:
        st.success("No issues detected. Your model is training well!")

    st.divider()

    if not steps:
        st.info("▶️  Run `python examples/broken_training.py` or `python examples/healthy_training.py` to start live data.")
        return

    # ---- Charts --------------------------------------------------------
    step_nums = [s["step"] for s in steps]
    losses = [s["loss"] for s in steps]
    gnorms = [s["grad_norm"] for s in steps]
    dead_pcts = [s["dead_neuron_pct"] for s in steps]

    left, right = st.columns(2)

    with left:
        fig_loss = go.Figure()
        fig_loss.add_trace(go.Scatter(x=step_nums, y=losses, mode="lines+markers",
                                      line=dict(color="#4fc3f7", width=2),
                                      name="Loss"))
        fig_loss.update_layout(title="Training Loss", xaxis_title="Step",
                               yaxis_title="Loss", template="plotly_dark",
                               height=300, margin=dict(l=40, r=10, t=40, b=40))
        st.plotly_chart(fig_loss, use_container_width=True)

    with right:
        fig_grad = go.Figure()
        fig_grad.add_trace(go.Scatter(x=step_nums, y=gnorms, mode="lines+markers",
                                       line=dict(color="#ef9a9a", width=2),
                                       name="Grad Norm"))
        fig_grad.add_hline(y=100, line_dash="dash", line_color="#d50000",
                           annotation_text="Explode threshold (100)")
        fig_grad.add_hline(y=0.0001, line_dash="dash", line_color="#ffd600",
                           annotation_text="Vanish threshold (1e-4)")
        fig_grad.update_layout(title="Gradient Norm", xaxis_title="Step",
                               yaxis_title="Norm (L2)", template="plotly_dark",
                               height=300, margin=dict(l=40, r=10, t=40, b=40))
        st.plotly_chart(fig_grad, use_container_width=True)

    left2, right2 = st.columns(2)

    with left2:
        fig_dead = go.Figure()
        fig_dead.add_trace(go.Scatter(x=step_nums, y=dead_pcts, mode="lines+markers",
                                       fill="tozeroy",
                                       line=dict(color="#ce93d8", width=2),
                                       name="Dead neurons %"))
        fig_dead.add_hline(y=50, line_dash="dash", line_color="#d50000",
                           annotation_text="Critical (50%)")
        fig_dead.add_hline(y=20, line_dash="dash", line_color="#ffd600",
                           annotation_text="Warning (20%)")
        fig_dead.update_layout(title="Dead Neuron %", xaxis_title="Step",
                               yaxis_title="%", yaxis_range=[0, 105],
                               template="plotly_dark",
                               height=300, margin=dict(l=40, r=10, t=40, b=40))
        st.plotly_chart(fig_dead, use_container_width=True)

    with right2:
        memories = [s["memory_mb"] for s in steps]
        fig_mem = go.Figure()
        fig_mem.add_trace(go.Scatter(x=step_nums, y=memories, mode="lines",
                                      line=dict(color="#80cbc4", width=2),
                                      name="Memory (MB)"))
        fig_mem.update_layout(title="Memory Usage (MB)", xaxis_title="Step",
                              yaxis_title="MB", template="plotly_dark",
                              height=300, margin=dict(l=40, r=10, t=40, b=40))
        st.plotly_chart(fig_mem, use_container_width=True)

    # ---- Layer-wise grad norms ----------------------------------------
    if show_layer_norms and latest.get("layer_grad_norms"):
        st.divider()
        st.markdown("### Layer-wise Gradient Norms (latest step)")
        layer_data = latest["layer_grad_norms"]
        if layer_data:
            names = list(layer_data.keys())
            values = list(layer_data.values())
            colors = ["#d50000" if v > 10 else "#ffd600" if v > 1 else "#00c853"
                      for v in values]
            fig_layers = go.Figure(go.Bar(x=names, y=values, marker_color=colors))
            fig_layers.update_layout(
                xaxis_tickangle=-45, template="plotly_dark",
                yaxis_title="Grad Norm", height=280,
                margin=dict(l=40, r=10, t=20, b=80),
            )
            st.plotly_chart(fig_layers, use_container_width=True)


# -----------------------------------------------------------------------
# Entry
# -----------------------------------------------------------------------

placeholder = st.empty()

if auto_refresh:
    while True:
        with placeholder.container():
            render(load_metrics())
        time.sleep(REFRESH_INTERVAL)
        st.rerun()
else:
    render(load_metrics())
    if st.button("🔄 Refresh now"):
        st.rerun()
