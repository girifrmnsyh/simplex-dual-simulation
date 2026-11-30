"""
charts.py
Komponen visualisasi: grafik batang RHS dan grafik biaya optimal.
"""
from __future__ import annotations
from typing import List
import numpy as np
import plotly.graph_objects as go
import streamlit as st

from src.models import IterationSnapshot, SolverResult, PrimalDualModel

# ---- Palet warna ----
COLOR_ACCENT     = "#ff5a20"
COLOR_SECONDARY  = "#121212"
COLOR_BG         = "#f5f2ed"
COLOR_FEASIBLE   = "#4caf50"
COLOR_INFEASIBLE = "#ff5a20"
COLOR_GRID       = "#e0dbd4"


def _make_rhs_chart(snap: IterationSnapshot, model: PrimalDualModel) -> go.Figure:
    """Grafik batang horizontal RHS — mengikuti iterasi aktif."""
    m = model.n_constraints
    rhs = snap.rhs[:m]
    n = model.n_vars
    basis_labels = [
        (model.var_names + [f"s{i+1}" for i in range(m)])[snap.basis[i]]
        for i in range(m)
    ]
    constraint_labels = model.constraint_names

    colors = [COLOR_INFEASIBLE if v < 0 else COLOR_FEASIBLE for v in rhs]
    text_labels = [f"{v:.4f}" for v in rhs]

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=rhs,
        y=[f"{cl}<br><sub>({bl})</sub>" for cl, bl in zip(constraint_labels, basis_labels)],
        orientation="h",
        marker_color=colors,
        text=text_labels,
        textposition="outside",
        cliponaxis=False,
    ))

    fig.add_vline(x=0, line_width=2, line_dash="dash", line_color=COLOR_SECONDARY)

    max_abs = max(abs(rhs).max(), 1.0)
    fig.update_layout(
        title=dict(
            text=f"RHS Kendala — Iterasi {snap.iteration}",
            font=dict(size=14, color=COLOR_SECONDARY),
        ),
        xaxis=dict(
            title="Nilai RHS",
            range=[-max_abs * 1.3, max_abs * 1.3],
            zeroline=True,
            zerolinecolor=COLOR_SECONDARY,
            gridcolor=COLOR_GRID,
        ),
        yaxis=dict(
            title="Kendala (Variabel Basis)",
            automargin=True,
            tickfont=dict(size=11),
        ),
        plot_bgcolor=COLOR_BG,
        paper_bgcolor=COLOR_BG,
        font=dict(color=COLOR_SECONDARY),
        margin=dict(l=20, r=60, t=50, b=20),
        height=max(300, m * 50),
    )
    return fig


def render_rhs_chart(model: PrimalDualModel, result: SolverResult):
    """Tampilkan grafik RHS mengikuti slider iterasi."""
    if not result.iterations:
        st.info("Tidak ada data iterasi untuk ditampilkan.")
        return

    n_iters = len(result.iterations)
    iter_idx = st.slider(
        "Iterasi (Grafik RHS)",
        min_value=0,
        max_value=n_iters - 1,
        value=0,
        step=1,
        format="Iterasi %d",
        key="rhs_slider",
    )

    snap = result.iterations[iter_idx]
    fig = _make_rhs_chart(snap, model)
    st.plotly_chart(fig, use_container_width=True)

    # Anotasi perubahan RHS antar iterasi
    if iter_idx > 0:
        prev_snap = result.iterations[iter_idx - 1]
        prev_rhs = prev_snap.rhs[:model.n_constraints]
        curr_rhs = snap.rhs[:model.n_constraints]
        deltas = curr_rhs - prev_rhs
        changed = [(model.constraint_names[i], prev_rhs[i], curr_rhs[i], deltas[i])
                   for i in range(model.n_constraints) if abs(deltas[i]) > 1e-9]
        if changed:
            st.markdown("**Perubahan RHS dari iterasi sebelumnya:**")
            for cname, prev_v, curr_v, delta in changed:
                arah = "naik" if delta > 0 else "turun"
                st.markdown(
                    f"- **{cname}**: {prev_v:.4f} → {curr_v:.4f} ({arah} {abs(delta):.4f})"
                )


def render_cost_chart(result: SolverResult, devices_names: List[str], cost_coefficients: np.ndarray):
    """Alias untuk render_cost_chart_full."""
    if result.status != "Optimal" or result.x_values is None:
        return
    render_cost_chart_full(devices_names, result.x_values, cost_coefficients)


def render_cost_chart_full(
    device_names: List[str],
    x_values: np.ndarray,
    cost_coefficients: np.ndarray,
):
    """Grafik donut biaya optimal per perangkat."""
    individual_costs = x_values[:len(device_names)] * cost_coefficients[:len(device_names)]
    total = individual_costs.sum()

    # Filter biaya > 0
    labels = []
    vals = []
    for name, cost in zip(device_names, individual_costs):
        if cost > 1e-9:
            labels.append(name)
            vals.append(cost)

    if not labels:
        st.info("Tidak ada biaya positif untuk ditampilkan.")
        return

    colors = [COLOR_ACCENT, COLOR_SECONDARY, "#a0998f", "#d4cfc8", "#7a7570", "#c8c0b4"]

    fig = go.Figure(go.Pie(
        labels=labels,
        values=vals,
        hole=0.5,
        marker=dict(colors=colors[:len(labels)], line=dict(color="#ffffff", width=2)),
        textinfo="label+percent",
        textfont=dict(size=12),
    ))

    fig.update_layout(
        title=dict(
            text=f"Distribusi Biaya Listrik Harian<br><sub>Total: Rp {total:,.2f}</sub>",
            font=dict(size=14, color=COLOR_SECONDARY),
        ),
        plot_bgcolor=COLOR_BG,
        paper_bgcolor=COLOR_BG,
        font=dict(color=COLOR_SECONDARY),
        showlegend=True,
        legend=dict(orientation="v", x=1.02, y=0.5),
        margin=dict(l=20, r=20, t=70, b=20),
        height=360,
    )
    st.plotly_chart(fig, use_container_width=True)
