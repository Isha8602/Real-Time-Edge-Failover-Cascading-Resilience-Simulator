import copy
import time
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from edge_env import EdgeCascadeEnv
from plan_a_faillite import PlanA_FailLite
from plan_b_preplanned import PlanB_PrePlannedRoute
from plan_c_cero import PlanC_CERO

st.set_page_config(page_title="COSC 5756 Real-Time Edge Failover", layout="wide")
st.title("Real-Time Edge Failover & Cascading Resilience Simulator")
st.caption("Modular Live Comparison: Plan A (FailLite) | Plan B (Pre-Planned Route) | Plan C (CERO)")

def init_simulation(seed: int = 42):
    envs = {
        "Plan A (FailLite)": EdgeCascadeEnv(seed=seed, scenario="normal"),
        "Plan B (Pre-Planned)": EdgeCascadeEnv(seed=seed, scenario="normal"),
        "Plan C (CERO)": EdgeCascadeEnv(seed=seed, scenario="normal"),
    }
    with st.spinner("Initializing Plan A (ILP), Plan B (Static), and Plan C (CERO)..."):
        agents = {
            "Plan A (FailLite)": PlanA_FailLite(envs["Plan A (FailLite)"]),
            "Plan B (Pre-Planned)": PlanB_PrePlannedRoute(envs["Plan B (Pre-Planned)"]),
            "Plan C (CERO)": PlanC_CERO(envs["Plan C (CERO)"]),
        }
    st.session_state.envs = envs
    st.session_state.agents = agents
    st.session_state.tick = 0
    st.session_state.history = []
    st.session_state.running = False
    st.session_state.surge_ticks = 0
    st.session_state.manual_crash_node = None

if "envs" not in st.session_state:
    init_simulation()

with st.sidebar:
    st.header("Playback Controls")
    c1, c2 = st.columns(2)
    if c1.button("▶ Start", use_container_width=True):
        st.session_state.running = True
    if c2.button("⏸ Pause", use_container_width=True):
        st.session_state.running = False
    if st.button("🔄 Reset", use_container_width=True):
        init_simulation()
        st.rerun()

    tick_delay = st.slider("Tick Speed (sec / slot)", 0.05, 0.50, 0.12, 0.01)

    st.divider()
    st.header("Live Fault Injection")
    target_node = st.selectbox("Select Edge Server", list(range(8)), format_func=lambda x: f"Edge Server {x}")
    if st.button("💥 Crash Selected Server", use_container_width=True):
        st.session_state.manual_crash_node = target_node
    if st.button("⚡ Traffic Surge (20 slots)", use_container_width=True):
        st.session_state.surge_ticks = 20
    if st.button("🔥 Combo Crisis (Node 0 + Surge)", use_container_width=True):
        st.session_state.manual_crash_node = 0
        st.session_state.surge_ticks = 25

    if st.session_state.history:
        st.divider()
        csv_data = pd.DataFrame(st.session_state.history).to_csv(index=False).encode("utf-8")
        st.download_button("📥 Export Live Metrics (CSV)", csv_data, "realtime_failover_log.csv", "text/csv", use_container_width=True)

def step_all():
    envs, agents = st.session_state.envs, st.session_state.agents
    if st.session_state.manual_crash_node is not None:
        nid = st.session_state.manual_crash_node
        for e in envs.values():
            e.state_sir[nid] = 2
            e.stress[nid] = 1.0
        st.session_state.manual_crash_node = None

    lam = 10.0 if st.session_state.surge_ticks > 0 else 4.0
    if st.session_state.surge_ticks > 0:
        st.session_state.surge_ticks -= 1

    base_tasks = envs["Plan A (FailLite)"].generate_tasks(lam)
    row = {"Tick": st.session_state.tick, "Arrival_Rate": lam}

    for name, env in envs.items():
        if name == "Plan C (CERO)":
            agents[name].env = env
        decisions = agents[name].decide(copy.deepcopy(base_tasks))
        env.step(decisions)
        m = env.metrics
        row[f"{name}_MTTR"] = float(np.mean(m["mttr_samples_ms"])) if m["mttr_samples_ms"] else 0.0
        row[f"{name}_Loss"] = 100.0 * m["dropped_tasks"] / max(1, m["total_tasks"])
        row[f"{name}_Energy"] = m["energy_joules"]
        row[f"{name}_KR"] = 100.0 * m["key_tasks_completed"] / max(1, m["key_tasks_total"])

    st.session_state.history.append(row)
    st.session_state.tick += 1

if st.session_state.running:
    step_all()

st.info(f"**Time Slot:** {st.session_state.tick} | **Traffic Load:** {'SURGE (λ=10.0)' if st.session_state.surge_ticks > 0 else 'Normal (λ=4.0)'}")

cols = st.columns(3)
sir_colors = {0: "#2ecc71", 1: "#f39c12", 2: "#e74c3c"}
sir_labels = {0: "Healthy", 1: "Stressed", 2: "FAILED"}

for idx, (name, env) in enumerate(st.session_state.envs.items()):
    with cols[idx]:
        st.subheader(name)
        m = env.metrics
        m1, m2, m3 = st.columns(3)
        m1.metric("MTTR", f"{np.mean(m['mttr_samples_ms']) if m['mttr_samples_ms'] else 0.0:.1f} ms")
        m2.metric("Data Loss", f"{100.0 * m['dropped_tasks'] / max(1, m['total_tasks']):.1f}%")
        m3.metric("Energy", f"{m['energy_joules']:.0f} J")

        fig = go.Figure(go.Bar(
            x=[f"N{i}" for i in range(8)],
            y=env.stress,
            marker_color=[sir_colors[s] for s in env.state_sir],
            text=[f"{sir_labels[s]}<br>Q:{len(env.queues[i])}" for i, s in enumerate(env.state_sir)],
            textposition="auto",
        ))
        fig.update_layout(height=230, margin=dict(l=10, r=10, t=10, b=10), yaxis=dict(range=[0, 1.05], title="Stress (σ)"))
        st.plotly_chart(fig, use_container_width=True, key=f"bar_{name}_{st.session_state.tick}")

if st.session_state.history:
    df = pd.DataFrame(st.session_state.history)
    c_left, c_right = st.columns(2)
    with c_left:
        fig_kr = go.Figure()
        for name in st.session_state.envs:
            fig_kr.add_trace(go.Scatter(x=df["Tick"], y=df[f"{name}_KR"], mode="lines", name=name))
        fig_kr.update_layout(title="Key-Task Completion Rate (%)", height=270, yaxis=dict(range=[0, 105]))
        st.plotly_chart(fig_kr, use_container_width=True, key=f"kr_{st.session_state.tick}")

    with c_right:
        fig_loss = go.Figure()
        for name in st.session_state.envs:
            fig_loss.add_trace(go.Scatter(x=df["Tick"], y=df[f"{name}_Loss"], mode="lines", name=name))
        fig_loss.update_layout(title="Cumulative Data Loss (%)", height=270)
        st.plotly_chart(fig_loss, use_container_width=True, key=f"loss_{st.session_state.tick}")

if st.session_state.running:
    time.sleep(tick_delay)
    st.rerun()
