"""
charts.py
Komponen visualisasi: grafik batang RHS, grafik biaya/kontribusi dual, dan distribusi waktu/variabel dual.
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
PIE_COLORS       = [COLOR_ACCENT, "#3d3935", "#8f887f", "#b8b1a7", "#6b6560", "#d4cfc8"]


def _make_rhs_chart(
    rhs: np.ndarray,
    basis_labels: List[str],
    constraint_labels: List[str],
    iteration: int,
) -> go.Figure:
    """Grafik batang horizontal RHS — mengikuti iterasi aktif."""
    m = len(constraint_labels)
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
            text=f"RHS Kendala — Iterasi {iteration}",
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


def render_rhs_chart(
    model: PrimalDualModel,
    result: SolverResult,
    iter_idx: int,
    mode: str = "Primal",
):
    """Tampilkan grafik RHS pada iterasi ke-iter_idx untuk mode Primal atau Dual."""
    if not result.iterations:
        st.info("Tidak ada data iterasi untuk ditampilkan.")
        return

    snap: IterationSnapshot = result.iterations[iter_idx]
    if mode == "Dual":
        m = model.n_vars
        all_vars = model.dual_var_names + [f"u{i+1}" for i in range(m)]
        constraint_labels = model.dual_constraint_names
    else:
        m = model.n_constraints
        all_vars = model.var_names + [f"s{i+1}" for i in range(m)]
        constraint_labels = model.constraint_names

    rhs = snap.rhs[:m]
    basis_labels = [all_vars[snap.basis[i]] for i in range(m)]
    fig = _make_rhs_chart(rhs, basis_labels, constraint_labels, snap.iteration)
    st.plotly_chart(fig, use_container_width=True, theme="streamlit")


def render_dual_objective_chart(result: SolverResult, iter_idx: int):
    """Grafik perkembangan nilai fungsi objektif Dual (W) per iterasi, menyorot iterasi aktif."""
    if not result.iterations:
        st.info("Tidak ada data iterasi untuk ditampilkan.")
        return

    iter_labels = [f"Iterasi {snap.iteration}" for snap in result.iterations]
    w_values = [float(snap.tableau[-1, -1]) for snap in result.iterations]
    text_labels = [format_rupiah(w) for w in w_values]

    bar_colors = [
        COLOR_ACCENT if i == iter_idx
        else ("rgba(255, 90, 32, 0.35)" if i < iter_idx else "rgba(128, 128, 128, 0.25)")
        for i in range(len(result.iterations))
    ]

    max_w = max(w_values) if w_values else 1.0
    y_upper = max(max_w * 1.18, 1.0)

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=iter_labels,
        y=w_values,
        marker_color=bar_colors,
        text=text_labels,
        textposition="outside",
        cliponaxis=False,
        hovertemplate="%{x}<br>Nilai W: %{text}<extra></extra>",
        name="Nilai W",
    ))
    fig.add_trace(go.Scatter(
        x=iter_labels,
        y=w_values,
        mode="lines+markers",
        line=dict(color="rgba(128, 128, 128, 0.55)", width=2, dash="dot"),
        marker=dict(
            size=[10 if i == iter_idx else 6 for i in range(len(w_values))],
            color=[COLOR_ACCENT if i == iter_idx else "rgba(128, 128, 128, 0.65)" for i in range(len(w_values))],
        ),
        hoverinfo="skip",
        showlegend=False,
    ))

    active_w = format_rupiah(w_values[iter_idx])
    active_iter = result.iterations[iter_idx].iteration
    fig.update_layout(
        title=dict(
            text=f"Fungsi Objektif Dual (W) — Iterasi {active_iter}: {active_w}",
            font=dict(size=14),
        ),
        xaxis=dict(title="Iterasi", automargin=True),
        yaxis=dict(
            title="Nilai Fungsi Objektif W (Rp)",
            range=[0, y_upper],
            gridcolor="rgba(128, 128, 128, 0.18)",
        ),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        showlegend=False,
        margin=dict(l=20, r=20, t=55, b=20),
        height=380,
    )
    st.plotly_chart(fig, use_container_width=True, theme="streamlit")


def _render_pie_chart(names: List[str], values: np.ndarray, title: str):
    """Grafik donut bersama untuk distribusi biaya Primal atau kontribusi nilai Dual."""
    total = float(values.sum())
    labels = []
    vals = []
    for name, val in zip(names, values):
        if val > 1e-9:
            labels.append(name)
            vals.append(float(val))

    if not labels:
        st.info("Tidak ada nilai positif untuk ditampilkan.")
        return

    colors = [PIE_COLORS[i % len(PIE_COLORS)] for i in range(len(labels))]
    fig = go.Figure(go.Pie(
        labels=labels,
        values=vals,
        hole=0.5,
        marker=dict(colors=colors, line=dict(color="rgba(255,255,255,0.35)", width=1.5)),
        textinfo="label+percent",
        textfont=dict(size=12),
        hovertemplate="%{label}<br>Rp %{value:,.0f} (%{percent})<extra></extra>",
    ))

    fig.update_layout(
        title=dict(
            text=f"{title}<br><sub>Total: {format_rupiah(total)}</sub>",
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


def _render_sorted_bar_chart(
    names: List[str],
    values: np.ndarray,
    title: str,
    x_label: str,
    y_label: str,
    unit_suffix: str = "",
):
    """Barplot vertikal terurut dari nilai tertinggi ke terendah."""
    paired = sorted(
        [(name, max(0.0, float(values[i]))) for i, name in enumerate(names)],
        key=lambda item: item[1],
        reverse=True,
    )
    sorted_names = [item[0] for item in paired]
    sorted_vals = [item[1] for item in paired]
    text_labels = [f"{format_number(v)}{unit_suffix}" for v in sorted_vals]

    max_val = max(sorted_vals) if sorted_vals else 1.0
    y_upper = max(max_val * 1.18, 1.0)

    fig = go.Figure(go.Bar(
        x=sorted_names,
        y=sorted_vals,
        marker_color=COLOR_ACCENT,
        text=text_labels,
        textposition="outside",
        cliponaxis=False,
        hovertemplate=f"%{{x}}<br>{y_label}: %{{text}}<extra></extra>",
    ))

    fig.update_layout(
        title=dict(text=title, font=dict(size=14)),
        xaxis=dict(title=x_label, automargin=True),
        yaxis=dict(
            title=y_label,
            range=[0, y_upper],
            gridcolor="rgba(128, 128, 128, 0.18)",
        ),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=20, r=20, t=55, b=20),
        height=380,
    )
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
    """Grafik donut biaya optimal per perangkat (Mode Primal)."""
    individual_costs = x_values[:len(device_names)] * cost_coefficients[:len(device_names)]
    _render_pie_chart(device_names, individual_costs, "Distribusi Biaya Listrik Harian")


def render_duration_chart(device_names: List[str], x_values: np.ndarray):
    """Barplot distribusi waktu pemakaian optimal (Mode Primal), urut tertinggi."""
    _render_sorted_bar_chart(
        device_names,
        x_values[:len(device_names)],
        title="Distribusi Waktu Pemakaian Optimal (Jam/Hari)",
        x_label="Perangkat",
        y_label="Durasi (Jam/Hari)",
        unit_suffix=" jam",
    )


def render_dual_contribution_chart(
    dual_labels: List[str],
    y_values: np.ndarray,
    dual_c: np.ndarray,
):
    """Grafik donut kontribusi tiap variabel dual terhadap nilai optimal W* (Mode Dual)."""
    contributions = y_values[:len(dual_labels)] * dual_c[:len(dual_labels)]
    _render_pie_chart(dual_labels, contributions, "Kontribusi Variabel Dual terhadap W*")


def render_dual_values_chart(dual_labels: List[str], y_values: np.ndarray):
    """Barplot nilai optimal variabel dual (shadow price) terurut dari tertinggi."""
    _render_sorted_bar_chart(
        dual_labels,
        y_values[:len(dual_labels)],
        title="Distribusi Nilai Variabel Dual Optimal (Shadow Price)",
        x_label="Variabel Dual",
        y_label="Nilai Optimal (y*)",
        unit_suffix="",
    )
