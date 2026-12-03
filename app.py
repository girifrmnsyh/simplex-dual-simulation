"""
app.py
Aplikasi Streamlit: Optimasi Biaya Listrik Hunian Berbasis Dual Simplex.
"""
from __future__ import annotations
import html
import pandas as pd
import streamlit as st

from src.models import Device
from src.validation import validate_all
from src.formulation import build_primal_model
from src.solver import run_dual_simplex
from src.formatters import format_number, format_rupiah
from components.input_form import render_sidebar
from components.tableau_view import render_tableau_section
from components.charts import render_rhs_chart, render_cost_chart_full, render_duration_chart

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

/* ── Tombol utama ── */
.stButton > button {
    background-color: var(--app-accent);
    color: #ffffff;
    border: none;
    border-radius: 6px;
    font-weight: 600;
    letter-spacing: 0.03em;
    transition: opacity 0.2s;
}
.stButton > button:hover {
    opacity: 0.88;
    color: #ffffff;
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
# Konversi DataFrame ke list Device
# ─────────────────────────────────────────────────────────────────────────────
device_df_clean = device_df.reset_index(drop=True)
devices: list[Device] = []
for _, row in device_df_clean.iterrows():
    devices.append(Device(
        name=str(row["Nama Perangkat"]).strip(),
        power_watt=float(row["Daya (Watt)"]),
        min_hours=float(row["Min Jam/Hari"]),
    ))


# ─────────────────────────────────────────────────────────────────────────────
# Formulasi dan solver
# ─────────────────────────────────────────────────────────────────────────────
model = build_primal_model(devices, tariff, min_energy_kwh)
result = run_dual_simplex(model)

cost_coefficients = model.c


# ─────────────────────────────────────────────────────────────────────────────
# Status solver
# ─────────────────────────────────────────────────────────────────────────────
STATUS_BADGE = {
    "Optimal":         '<span class="badge-optimal">Optimal</span>',
    "Infeasible":      '<span class="badge-infeasible">Infeasible</span>',
    "Iteration limit": '<span class="badge-warning">Batas Iterasi</span>',
    "Numerical issue": '<span class="badge-warning">Masalah Numerik</span>',
    "Invalid input":   '<span class="badge-infeasible">Input Tidak Valid</span>',
    "Unbounded":       '<span class="badge-warning">Unbounded</span>',
}
badge_html = STATUS_BADGE.get(result.status, f'<span class="badge-warning">{result.status}</span>')


# ─────────────────────────────────────────────────────────────────────────────
# Tab utama (2 navbar: Ringkasan & Proses)
# ─────────────────────────────────────────────────────────────────────────────
tab_ringkasan, tab_proses = st.tabs([
    "Ringkasan",
    "Proses",
])


# ═══════════════════════════════════════════════════════════════════════════
# TAB 1 — Ringkasan
# ═══════════════════════════════════════════════════════════════════════════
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
            ci = cost_coefficients[i]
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
        render_cost_chart_full(
            [d.name for d in devices],
            result.x_values,
            cost_coefficients,
        )

        st.markdown("---")
        st.markdown('<div class="section-header">Distribusi Waktu</div>', unsafe_allow_html=True)
        render_duration_chart(
            [d.name for d in devices],
            result.x_values,
        )

    elif result.status == "Infeasible":
        st.error(
            "Model tidak memiliki solusi yang layak (Infeasible). "
            "Periksa kembali parameter input Anda."
        )
    else:
        st.warning(f"Solver mengembalikan status: **{result.status}**. Periksa input Anda.")


# ═══════════════════════════════════════════════════════════════════════════
# TAB 2 — Proses (Model Matematika + Iterasi Tabel & Grafik RHS)
# ═══════════════════════════════════════════════════════════════════════════
with tab_proses:
    st.markdown('<div class="section-header">Model Matematika</div>', unsafe_allow_html=True)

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
        f"{format_number(model.c[i])} x_{{{i+1}}}" for i in range(n_vars)
    )
    st.markdown("**Fungsi Tujuan (Optimal):**")
    st.latex(rf"\min Z = {obj_terms}")

    energy_terms = " + ".join(
        f"{format_number(dev.power_watt / 1000.0)} x_{{{i+1}}}"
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

    if not result.iterations:
        st.info("Tidak ada iterasi untuk ditampilkan.")
    else:
        n_iters = len(result.iterations)
        iter_idx = st.slider(
            "Pilih Iterasi",
            min_value=0,
            max_value=n_iters - 1,
            value=0,
            step=1,
            format="Iterasi %d",
            key="proses_iter_slider",
        )

        st.markdown('<div class="section-header">Iterasi Tabel</div>', unsafe_allow_html=True)
        st.markdown(
            """
<div class="info-box">
Panduan warna tableau:
&nbsp;
<span style="background:#ffd8c9; color:#121212; padding:2px 8px; border-radius:4px; font-weight:500;">Baris Pivot</span>
&nbsp;
<span style="background:#e6e2da; color:#121212; padding:2px 8px; border-radius:4px; font-weight:500;">Kolom Pivot</span>
&nbsp;
<span style="background:#ff5a20; color:#ffffff; padding:2px 8px; border-radius:4px; font-weight:bold;">Elemen Pivot</span>
</div>
""",
            unsafe_allow_html=True,
        )
        render_tableau_section(model, result, iter_idx)

        st.markdown("---")
        st.markdown('<div class="section-header">Iterasi Grafik RHS</div>', unsafe_allow_html=True)
        render_rhs_chart(model, result, iter_idx)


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
