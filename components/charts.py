"""
charts.py
Komponen visualisasi: grafik batang RHS, grafik biaya optimal, dan distribusi waktu pemakaian.
"""
from __future__ import annotations
from typing import List
import numpy as np
import plotly.graph_objects as go
import streamlit as st

from src.models import IterationSnapshot, SolverResult, PrimalDualModel
from src.formatters import format_number, format_rupiah

# ---- Palet warna adaptif tema ----
COLOR_ACCENT     = "#ff5a20"
COLOR_FEASIBLE   = "#3d9970"
COLOR_INFEASIBLE = "#ff5a20"


def _make_rhs_chart(snap: IterationSnapshot, model: PrimalDualModel) -> go.Figure:
    """Grafik batang horizontal RHS — mengikuti iterasi aktif."""
    m = model.n_constraints
    rhs = snap.rhs[:m]
    basis_labels = [
        (model.var_names + [f"s{i+1}" for i in range(m)])[snap.basis[i]]
        for i in range(m)
    ]
    constraint_labels = model.constraint_names

    colors = [COLOR_INFEASIBLE if v < -1e-9 else COLOR_FEASIBLE for v in rhs]
    text_labels = [format_number(v) for v in rhs]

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

    fig.add_vline(x=0, line_width=2, line_dash="dash", line_color="rgba(128, 128, 128, 0.75)")

    max_abs = max(abs(rhs).max(), 1.0)
    fig.update_layout(
        title=dict(
            text=f"RHS Kendala — Iterasi {snap.iteration}",
            font=dict(size=14),
        ),
        xaxis=dict(
            title="Nilai RHS",
            range=[-max_abs * 1.3, max_abs * 1.3],
            zeroline=True,
            zerolinecolor="rgba(128, 128, 128, 0.55)",
            gridcolor="rgba(128, 128, 128, 0.18)",
        ),
        yaxis=dict(
            title="Kendala (Variabel Basis)",
            automargin=True,
            tickfont=dict(size=11),
        ),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=20, r=60, t=50, b=20),
        height=max(320, m * 46),
    )
    return fig


def render_rhs_chart(model: PrimalDualModel, result: SolverResult, iter_idx: int):
    """Tampilkan grafik RHS pada iterasi ke-iter_idx."""
    if not result.iterations:
        st.info("Tidak ada data iterasi untuk ditampilkan.")
        return

    snap = result.iterations[iter_idx]
    fig = _make_rhs_chart(snap, model)
    st.plotly_chart(fig, use_container_width=True, theme="streamlit")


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

    labels = []
    vals = []
    for name, cost in zip(device_names, individual_costs):
        if cost > 1e-9:
            labels.append(name)
            vals.append(cost)

    if not labels:
        st.info("Tidak ada biaya positif untuk ditampilkan.")
        return

    colors = [COLOR_ACCENT, "#3d3935", "#8f887f", "#b8b1a7", "#6b6560", "#d4cfc8"]

    fig = go.Figure(go.Pie(
        labels=labels,
        values=vals,
        hole=0.5,
        marker=dict(colors=colors[:len(labels)], line=dict(color="rgba(255,255,255,0.35)", width=1.5)),
        textinfo="label+percent",
        textfont=dict(size=12),
        hovertemplate="%{label}<br>Rp %{value:,.0f} (%{percent})<extra></extra>",
    ))

    fig.update_layout(
        title=dict(
            text=f"Distribusi Biaya Listrik Harian<br><sub>Total: {format_rupiah(total)}</sub>",
            font=dict(size=14),
        ),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        showlegend=True,
        legend=dict(orientation="v", x=1.02, y=0.5),
        margin=dict(l=20, r=20, t=70, b=20),
        height=360,
    )
    st.plotly_chart(fig, use_container_width=True, theme="streamlit")


def render_duration_chart(
    device_names: List[str],
    x_values: np.ndarray,
):
    """Grafik batang (barplot) distribusi waktu pemakaian optimal (jam/hari), diurutkan dari tertinggi."""
    paired = [
        (name, max(0.0, float(x_values[i])))
        for i, name in enumerate(device_names)
    ]
    paired.sort(key=lambda item: item[1], reverse=True)

    sorted_names = [item[0] for item in paired]
    sorted_hours = [item[1] for item in paired]
    text_labels = [f"{format_number(h)} jam" for h in sorted_hours]

    max_hours = max(sorted_hours) if sorted_hours else 1.0
    y_upper = max(max_hours * 1.18, 1.0)

    fig = go.Figure(go.Bar(
        x=sorted_names,
        y=sorted_hours,
        marker_color=COLOR_ACCENT,
        text=text_labels,
        textposition="outside",
        cliponaxis=False,
        hovertemplate="%{x}<br>Durasi: %{text}<extra></extra>",
    ))

    fig.update_layout(
        title=dict(
            text="Distribusi Waktu Pemakaian Optimal (Jam/Hari)",
            font=dict(size=14),
        ),
        xaxis=dict(
            title="Perangkat",
            automargin=True,
        ),
        yaxis=dict(
            title="Durasi (Jam/Hari)",
            range=[0, y_upper],
            gridcolor="rgba(128, 128, 128, 0.18)",
        ),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=20, r=20, t=55, b=20),
        height=380,
    )
    st.plotly_chart(fig, use_container_width=True, theme="streamlit")
