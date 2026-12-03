"""
app.py
Aplikasi Streamlit: Optimasi Biaya Listrik Hunian Berbasis Dual Simplex.
"""
from __future__ import annotations
import html
import pandas as pd
import streamlit as st

from src.models import Device, PrimalDualModel, SolverResult
from src.validation import validate_all
from src.formulation import build_primal_model
from src.solver import run_dual_simplex, run_dual_lp_simplex
from src.formatters import format_number, format_rupiah
from components.input_form import render_sidebar
from components.tableau_view import render_tableau_section
from components.charts import (
    render_rhs_chart,
    render_dual_objective_chart,
    render_cost_chart_full,
    render_duration_chart,
    render_dual_contribution_chart,
    render_dual_values_chart,
)

# ─────────────────────────────────────────────────────────────────────────────
# Konfigurasi halaman
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Optimasi Biaya Listrik — Dual Simplex",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────────────
# CSS kustom — adaptif terhadap tema terang maupun gelap (theme-proof)
# ─────────────────────────────────────────────────────────────────────────────
st.markdown(
    """
<style>
/* ── Variabel tema adaptif mengikuti konfigurasi Streamlit & browser ── */
:root {
    --app-accent: #ff5a20;
    --app-border: rgba(128, 128, 128, 0.25);
}

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    border-right: 1px solid var(--app-border);
}

/* ── Tombol ── */
.stButton > button {
    border-radius: 6px;
    font-weight: 600;
    letter-spacing: 0.02em;
    transition: opacity 0.2s;
}
.stButton > button:hover {
    opacity: 0.9;
}

/* ── Metric card ── */
[data-testid="stMetric"] {
    background-color: var(--secondary-background-color, #eae5dd);
    border: 1px solid var(--app-border);
    border-radius: 10px;
    padding: 1rem 1.2rem;
}
[data-testid="stMetricValue"] {
    color: var(--text-color, inherit);
    font-size: 1.45rem !important;
    font-weight: 700;
}
[data-testid="stMetricLabel"] {
    color: var(--text-color, inherit);
    opacity: 0.72;
    font-size: 0.78rem !important;
    text-transform: uppercase;
    letter-spacing: 0.06em;
}

/* ── Tab ── */
[data-testid="stTabs"] [role="tab"] {
    font-weight: 500;
    border-bottom: 2px solid transparent;
}
[data-testid="stTabs"] [aria-selected="true"] {
    color: var(--app-accent) !important;
    border-bottom: 2px solid var(--app-accent) !important;
}

/* ── Section header ── */
.section-header {
    font-size: 1.05rem;
    font-weight: 700;
    color: var(--text-color, inherit);
    letter-spacing: 0.04em;
    margin-bottom: 0.45rem;
    text-transform: uppercase;
}

/* ── Badge status (kontras eksplisit di tema terang & gelap) ── */
.badge-optimal    { background:#e8f5e9; color:#1b5e20; padding:3px 10px; border-radius:20px; font-weight:600; font-size:0.82rem; border:1px solid #a5d6a7; }
.badge-infeasible { background:#ffebee; color:#b71c1c; padding:3px 10px; border-radius:20px; font-weight:600; font-size:0.82rem; border:1px solid #ef9a9a; }
.badge-warning    { background:#fff3e0; color:#e65100; padding:3px 10px; border-radius:20px; font-weight:600; font-size:0.82rem; border:1px solid #ffcc80; }

/* ── Divider accent ── */
.accent-divider {
    height: 3px;
    background: linear-gradient(90deg, var(--app-accent), transparent);
    border-radius: 2px;
    margin: 0.5rem 0 1.2rem 0;
}

/* ── Info box adaptif tema ── */
.info-box {
    background-color: var(--secondary-background-color, #eae5dd);
    border: 1px solid var(--app-border);
    border-left: 4px solid var(--app-accent);
    border-radius: 6px;
    padding: 0.8rem 1rem;
    margin-bottom: 1rem;
    font-size: 0.9rem;
    color: var(--text-color, inherit);
}

/* ── Header title ── */
.app-kicker {
    font-size: 0.75rem;
    font-weight: 700;
    letter-spacing: 0.12em;
    color: var(--app-accent);
    text-transform: uppercase;
    margin-bottom: 0.3rem;
}
.app-title {
    margin: 0;
    font-size: 2rem;
    font-weight: 800;
    color: var(--text-color, inherit);
    line-height: 1.2;
}
.app-subtitle {
    font-size: 1rem;
    color: var(--text-color, inherit);
    opacity: 0.72;
    margin-top: 0.4rem;
}

/* ── Dataframe & Expander ── */
[data-testid="stDataFrame"] { border-radius: 8px; overflow: hidden; }
details summary { font-weight: 600; }
</style>
""",
    unsafe_allow_html=True,
)


STATUS_BADGE = {
    "Optimal":         '<span class="badge-optimal">Optimal</span>',
    "Infeasible":      '<span class="badge-infeasible">Infeasible</span>',
    "Iteration limit": '<span class="badge-warning">Batas Iterasi</span>',
    "Numerical issue": '<span class="badge-warning">Masalah Numerik</span>',
    "Invalid input":   '<span class="badge-infeasible">Input Tidak Valid</span>',
    "Unbounded":       '<span class="badge-warning">Unbounded</span>',
}

PIVOT_LEGEND_HTML = """
<div class="info-box">
Panduan warna tableau:
&nbsp;
<span style="background:#ffd8c9; color:#121212; padding:2px 8px; border-radius:4px; font-weight:500;">Baris Pivot</span>
&nbsp;
<span style="background:#e6e2da; color:#121212; padding:2px 8px; border-radius:4px; font-weight:500;">Kolom Pivot</span>
&nbsp;
<span style="background:#ff5a20; color:#ffffff; padding:2px 8px; border-radius:4px; font-weight:bold;">Elemen Pivot</span>
</div>
"""


def _latex_term(coeff: float, var_latex: str) -> str:
    if abs(coeff - 1.0) < 1e-9:
        return var_latex
    return f"{format_number(coeff)} {var_latex}"


def _describe_primal_constraint(cname: str) -> tuple[str, str]:
    if cname == "min_daya_harian":
        return "Minimal Daya Harian", "Rp/kWh"
    if cname.startswith("lb_"):
        return f"Min Jam {cname[3:]}", "Rp/jam"
    return cname, "Rp/unit"


def _render_proses_iterations(
    model: PrimalDualModel,
    result: SolverResult,
    mode: str,
    slider_key: str,
):
    if not result.iterations:
        st.info("Tidak ada iterasi untuk ditampilkan.")
        return

    n_iters = len(result.iterations)
    iter_idx = st.slider(
        "Pilih Iterasi",
        min_value=0,
        max_value=n_iters - 1,
        value=0,
        step=1,
        format="Iterasi %d",
        key=slider_key,
    )

    st.markdown('<div class="section-header">Iterasi Tabel</div>', unsafe_allow_html=True)
    st.markdown(PIVOT_LEGEND_HTML, unsafe_allow_html=True)
    render_tableau_section(model, result, iter_idx, mode=mode)

    st.markdown("---")
    if mode == "Dual":
        st.markdown('<div class="section-header">Iterasi Grafik Baris Objektif (W)</div>', unsafe_allow_html=True)
        render_dual_objective_chart(model, result, iter_idx)
    else:
        st.markdown('<div class="section-header">Iterasi Grafik RHS</div>', unsafe_allow_html=True)
        render_rhs_chart(model, result, iter_idx, mode=mode)


def _render_primal_section(
    devices: list[Device],
    model: PrimalDualModel,
    result: SolverResult,
    min_energy_kwh: float,
):
    badge_html = STATUS_BADGE.get(result.status, f'<span class="badge-warning">{result.status}</span>')
    tab_ringkasan, tab_proses = st.tabs(["Ringkasan", "Proses"])

    with tab_ringkasan:
        st.markdown(
            f'<div class="info-box">Status Solver: {badge_html} &nbsp;&nbsp; '
            f'Jumlah Iterasi: <strong>{result.num_iterations}</strong> &nbsp;&nbsp; '
            f'Minimal Daya Harian: <strong>{format_number(min_energy_kwh)} kWh</strong></div>',
            unsafe_allow_html=True,
        )

        if result.status == "Optimal" and result.x_values is not None:
            daily_cost = result.objective_value
            monthly_est = daily_cost * 30
            total_kwh = sum(
                (dev.power_watt / 1000.0) * float(result.x_values[i])
                for i, dev in enumerate(devices)
            )

            c1, c2, c3, c4 = st.columns(4)
            with c1:
                st.metric("Biaya Minimum / Hari", format_rupiah(daily_cost))
            with c2:
                st.metric("Estimasi Biaya 30 Hari", format_rupiah(monthly_est))
            with c3:
                st.metric("Total Energi Harian", f"{format_number(total_kwh)} kWh")
            with c4:
                st.metric("Iterasi Dual Simplex", result.num_iterations)

            st.markdown("---")
            st.markdown('<div class="section-header">Jadwal Pemakaian Optimal</div>', unsafe_allow_html=True)

            rows_opt = []
            for i, dev in enumerate(devices):
                xi = float(result.x_values[i])
                ci = model.c[i]
                energi_i = (dev.power_watt / 1000.0) * xi
                biaya_i = xi * ci
                rows_opt.append({
                    "Perangkat":                 dev.name,
                    "Daya (Watt)":               dev.power_watt,
                    "Durasi Optimal (Jam/Hari)": xi,
                    "Energi (kWh/Hari)":         energi_i,
                    "Biaya/Jam (Rp)":            ci,
                    "Biaya Harian (Rp)":         biaya_i,
                })

            df_opt = pd.DataFrame(rows_opt)
            styled_opt = df_opt.style.format({
                "Daya (Watt)":               format_number,
                "Durasi Optimal (Jam/Hari)": format_number,
                "Energi (kWh/Hari)":         format_number,
                "Biaya/Jam (Rp)":            format_rupiah,
                "Biaya Harian (Rp)":         format_rupiah,
            })
            st.dataframe(styled_opt, use_container_width=True, hide_index=True)

            st.markdown("---")
            st.markdown('<div class="section-header">Distribusi Biaya</div>', unsafe_allow_html=True)
            render_cost_chart_full([d.name for d in devices], result.x_values, model.c)

            st.markdown("---")
            st.markdown('<div class="section-header">Distribusi Waktu</div>', unsafe_allow_html=True)
            render_duration_chart([d.name for d in devices], result.x_values)

        elif result.status == "Infeasible":
            st.error("Model tidak memiliki solusi yang layak (Infeasible). Periksa kembali parameter input Anda.")
        else:
            st.warning(f"Solver mengembalikan status: **{result.status}**. Periksa input Anda.")

    with tab_proses:
        st.markdown('<div class="section-header">Model Matematika (Primal)</div>', unsafe_allow_html=True)

        var_legend = " &nbsp;|&nbsp; ".join(
            f"<strong>x<sub>{i+1}</sub></strong>: {html.escape(dev.name)}"
            for i, dev in enumerate(devices)
        )
        st.markdown(
            f'<div class="info-box">Variabel Keputusan (jam/hari): &nbsp; {var_legend}</div>',
            unsafe_allow_html=True,
        )

        n_vars = len(devices)
        obj_terms = " + ".join(
            _latex_term(float(model.c[i]), f"x_{{{i+1}}}") for i in range(n_vars)
        )
        st.markdown("**Fungsi Tujuan (Optimal):**")
        st.latex(rf"\min Z = {obj_terms}")

        energy_terms = " + ".join(
            _latex_term(dev.power_watt / 1000.0, f"x_{{{i+1}}}")
            for i, dev in enumerate(devices)
        )
        constraint_lines = [rf"{energy_terms} &\ge {format_number(min_energy_kwh)}"]
        for i, dev in enumerate(devices):
            if dev.min_hours > 0:
                constraint_lines.append(rf"x_{{{i+1}}} &\ge {format_number(dev.min_hours)}")

        nonneg_vars = ", ".join(f"x_{{{i+1}}}" for i in range(n_vars))
        constraint_lines.append(rf"{nonneg_vars} &\ge 0")

        st.markdown("**Fungsi Kendala:**")
        st.latex(r"\begin{aligned} " + r" \\ ".join(constraint_lines) + r" \end{aligned}")
        st.markdown("---")

        _render_proses_iterations(model, result, mode="Primal", slider_key="primal_proses_iter_slider")


def _render_dual_section(
    model: PrimalDualModel,
    dual_result: SolverResult,
    min_energy_kwh: float,
):
    badge_html = STATUS_BADGE.get(dual_result.status, f'<span class="badge-warning">{dual_result.status}</span>')
    tab_ringkasan, tab_proses = st.tabs(["Ringkasan", "Proses"])

    desc_units = [_describe_primal_constraint(cn) for cn in model.constraint_names]

    with tab_ringkasan:
        st.markdown(
            f'<div class="info-box">Status Solver Dual: {badge_html} &nbsp;&nbsp; '
            f'Jumlah Iterasi: <strong>{dual_result.num_iterations}</strong> &nbsp;&nbsp; '
            f'Minimal Daya Harian: <strong>{format_number(min_energy_kwh)} kWh</strong></div>',
            unsafe_allow_html=True,
        )

        if dual_result.status == "Optimal" and dual_result.x_values is not None:
            w_star = dual_result.objective_value
            monthly_w = w_star * 30
            z_star = dual_result.dual_objective if dual_result.dual_objective is not None else w_star

            c1, c2, c3, c4 = st.columns(4)
            with c1:
                st.metric("Nilai Optimal Dual (W*) / Hari", format_rupiah(w_star))
            with c2:
                st.metric("Estimasi Dual 30 Hari", format_rupiah(monthly_w))
            with c3:
                st.metric("Nilai Primal Pembanding (Z*)", format_rupiah(z_star))
            with c4:
                st.metric("Iterasi Simplex Dual", dual_result.num_iterations)

            st.markdown("---")
            st.markdown('<div class="section-header">Nilai Variabel Dual Optimal (Shadow Price)</div>', unsafe_allow_html=True)

            rows_dual = []
            chart_labels = []
            for i, dname in enumerate(model.dual_var_names):
                yi = float(dual_result.x_values[i])
                coeff_i = float(model.dual_c[i])
                contrib_i = yi * coeff_i
                desc_i, unit_i = desc_units[i]
                chart_labels.append(f"{dname} ({desc_i})")
                rows_dual.append({
                    "Variabel Dual":          dname,
                    "Kendala Primal Terkait": desc_i,
                    "Koefisien di W":         coeff_i,
                    "Nilai Optimal (y*)":     yi,
                    "Satuan":                 unit_i,
                    "Kontribusi ke W* (Rp)":  contrib_i,
                })

            df_dual = pd.DataFrame(rows_dual)
            styled_dual = df_dual.style.format({
                "Koefisien di W":        format_number,
                "Nilai Optimal (y*)":    format_number,
                "Kontribusi ke W* (Rp)": format_rupiah,
            })
            st.dataframe(styled_dual, use_container_width=True, hide_index=True)

            st.markdown("---")
            st.markdown('<div class="section-header">Distribusi Kontribusi Nilai Dual</div>', unsafe_allow_html=True)
            render_dual_contribution_chart(chart_labels, dual_result.x_values, model.dual_c)

            st.markdown("---")
            st.markdown('<div class="section-header">Distribusi Nilai Variabel Dual</div>', unsafe_allow_html=True)
            render_dual_values_chart(chart_labels, dual_result.x_values)

        elif dual_result.status == "Unbounded":
            st.error("Model Dual tidak terbatas (Unbounded). Periksa kembali parameter input Anda.")
        else:
            st.warning(f"Solver Dual mengembalikan status: **{dual_result.status}**. Periksa input Anda.")

    with tab_proses:
        st.markdown('<div class="section-header">Model Matematika (Dual)</div>', unsafe_allow_html=True)

        var_legend = " &nbsp;|&nbsp; ".join(
            f"<strong>y<sub>{i+1}</sub></strong>: {html.escape(desc_units[i][0])} ({desc_units[i][1]})"
            for i in range(model.n_constraints)
        )
        st.markdown(
            f'<div class="info-box">Variabel Dual (Shadow Price): &nbsp; {var_legend}</div>',
            unsafe_allow_html=True,
        )

        m_vars = model.n_constraints
        dual_obj_terms = " + ".join(
            _latex_term(float(model.dual_c[i]), f"y_{{{i+1}}}")
            for i in range(m_vars)
            if abs(model.dual_c[i]) > 1e-9
        )
        if not dual_obj_terms:
            dual_obj_terms = "0"

        st.markdown("**Fungsi Tujuan (Optimal):**")
        st.latex(rf"\max W = {dual_obj_terms}")

        dual_constraint_lines = []
        for i in range(model.n_vars):
            row_dA = model.dual_A[i]
            lhs_terms = " + ".join(
                _latex_term(float(row_dA[j]), f"y_{{{j+1}}}")
                for j in range(m_vars)
                if abs(row_dA[j]) > 1e-9
            )
            if not lhs_terms:
                lhs_terms = "0"
            dual_constraint_lines.append(rf"{lhs_terms} &\le {format_number(float(model.dual_b[i]))}")

        nonneg_dual = ", ".join(f"y_{{{j+1}}}" for j in range(m_vars))
        dual_constraint_lines.append(rf"{nonneg_dual} &\ge 0")

        st.markdown("**Fungsi Kendala:**")
        st.latex(r"\begin{aligned} " + r" \\ ".join(dual_constraint_lines) + r" \end{aligned}")
        st.markdown("---")

        _render_proses_iterations(model, dual_result, mode="Dual", slider_key="dual_proses_iter_slider")


# ─────────────────────────────────────────────────────────────────────────────
# Header aplikasi
# ─────────────────────────────────────────────────────────────────────────────
st.markdown(
    """
<div style="padding: 1.2rem 0 0.4rem 0;">
  <div class="app-kicker">Tugas Kuliah — Riset Operasional</div>
  <h1 class="app-title">Optimasi Biaya Listrik Hunian</h1>
  <div class="app-subtitle">
    Metode Dual Simplex — Minimisasi Biaya Konsumsi Listrik Harian
  </div>
</div>
<div class="accent-divider"></div>
""",
    unsafe_allow_html=True,
)


# ─────────────────────────────────────────────────────────────────────────────
# Sidebar: input
# ─────────────────────────────────────────────────────────────────────────────
device_df, tariff, min_energy_kwh = render_sidebar()


# ─────────────────────────────────────────────────────────────────────────────
# Validasi input
# ─────────────────────────────────────────────────────────────────────────────
is_valid, errors = validate_all(device_df, tariff, min_energy_kwh)

if not is_valid:
    st.markdown('<div class="section-header">Validasi Input</div>', unsafe_allow_html=True)
    for err in errors:
        st.error(err)
    st.stop()


# ─────────────────────────────────────────────────────────────────────────────
# Konversi DataFrame ke list Device & bangun model Primal-Dual
# ─────────────────────────────────────────────────────────────────────────────
device_df_clean = device_df.reset_index(drop=True)
devices: list[Device] = [
    Device(
        name=str(row["Nama Perangkat"]).strip(),
        power_watt=float(row["Daya (Watt)"]),
        min_hours=float(row["Min Jam/Hari"]),
    )
    for _, row in device_df_clean.iterrows()
]

model = build_primal_model(devices, tariff, min_energy_kwh)


# ─────────────────────────────────────────────────────────────────────────────
# Tombol switcher Section Primal / Section Dual
# ─────────────────────────────────────────────────────────────────────────────
if "view_mode" not in st.session_state:
    st.session_state["view_mode"] = "Primal"

col_mode_info, col_btn_primal, col_btn_dual = st.columns([6, 1.5, 1.5])
with col_mode_info:
    active_desc = (
        "Primal (Minimisasi Biaya Listrik)"
        if st.session_state["view_mode"] == "Primal"
        else "Dual (Maksimasi Nilai Bayangan)"
    )
    st.markdown(
        f'<div class="info-box" style="margin-bottom:0;">Section Aktif: <strong>{active_desc}</strong></div>',
        unsafe_allow_html=True,
    )
with col_btn_primal:
    if st.button(
        "Section Primal",
        type="primary" if st.session_state["view_mode"] == "Primal" else "secondary",
        use_container_width=True,
    ):
        st.session_state["view_mode"] = "Primal"
        st.rerun()
with col_btn_dual:
    if st.button(
        "Section Dual",
        type="primary" if st.session_state["view_mode"] == "Dual" else "secondary",
        use_container_width=True,
    ):
        st.session_state["view_mode"] = "Dual"
        st.rerun()


# ─────────────────────────────────────────────────────────────────────────────
# Render section aktif (Primal atau Dual)
# ─────────────────────────────────────────────────────────────────────────────
if st.session_state["view_mode"] == "Primal":
    primal_result = run_dual_simplex(model)
    _render_primal_section(devices, model, primal_result, min_energy_kwh)
else:
    dual_result = run_dual_lp_simplex(model)
    _render_dual_section(model, dual_result, min_energy_kwh)


# ─────────────────────────────────────────────────────────────────────────────
# Footer
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown(
    '<div style="text-align:center; opacity:0.65; font-size:0.8rem; padding:0.5rem 0;">'
    'Aplikasi Optimasi Biaya Listrik — Dual Simplex | Tugas Riset Operasional'
    '</div>',
    unsafe_allow_html=True,
)
