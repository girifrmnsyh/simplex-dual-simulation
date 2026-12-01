"""
app.py
Aplikasi Streamlit: Optimasi Biaya Listrik Hunian Berbasis Dual Simplex.
"""
from __future__ import annotations
import pandas as pd
import streamlit as st

from src.models import Device
from src.validation import validate_all
from src.formulation import build_primal_model
from src.solver import run_dual_simplex
from src.dual import verify_strong_duality, shadow_price_table
from components.input_form import render_sidebar
from components.tableau_view import render_tableau_section
from components.charts import render_rhs_chart, render_cost_chart_full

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
        category=str(row["Kategori"]).strip(),
        power_watt=float(row["Daya (Watt)"]),
        min_hours=float(row["Min Jam/Hari"]),
        max_hours=float(row["Maks Jam/Hari"]),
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
# Tab utama
# ─────────────────────────────────────────────────────────────────────────────
tab_ringkasan, tab_iterasi, tab_rhs, tab_dualitas = st.tabs([
    "Ringkasan Hasil",
    "Iterasi Tableau",
    "Grafik RHS",
    "Formulasi Primal-Dual",
])


# ═══════════════════════════════════════════════════════════════════════════
# TAB 1 — Ringkasan Hasil
# ═══════════════════════════════════════════════════════════════════════════
with tab_ringkasan:
    st.markdown(
        f'<div class="info-box">Status Solver: {badge_html} &nbsp;&nbsp; '
        f'Jumlah Iterasi: <strong>{result.num_iterations}</strong> &nbsp;&nbsp; '
        f'Minimal Daya Harian: <strong>{min_energy_kwh:.2f} kWh</strong></div>',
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
            st.metric("Biaya Minimum / Hari", f"Rp {daily_cost:,.2f}")
        with c2:
            st.metric("Estimasi Biaya 30 Hari", f"Rp {monthly_est:,.2f}")
        with c3:
            st.metric("Total Energi Harian", f"{total_kwh:.2f} kWh")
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
                "Kategori":                  dev.category,
                "Daya (Watt)":               dev.power_watt,
                "Durasi Optimal (Jam/Hari)": round(xi, 4),
                "Energi (kWh/Hari)":         round(energi_i, 4),
                "Biaya/Jam (Rp)":            round(ci, 4),
                "Biaya Harian (Rp)":         round(biaya_i, 4),
            })

        df_opt = pd.DataFrame(rows_opt)
        st.dataframe(df_opt, use_container_width=True, hide_index=True)

        st.markdown("---")
        st.markdown('<div class="section-header">Distribusi Biaya</div>', unsafe_allow_html=True)
        render_cost_chart_full(
            [d.name for d in devices],
            result.x_values,
            cost_coefficients,
        )

    elif result.status == "Infeasible":
        max_possible_kwh = sum((d.power_watt / 1000.0) * d.max_hours for d in devices)
        st.error(
            f"Model tidak memiliki solusi yang layak (Infeasible). "
            f"Kapasitas energi maksimum seluruh perangkat saat ini hanya **{max_possible_kwh:.2f} kWh/hari**, "
            f"sedangkan minimal daya listrik harian yang diminta adalah **{min_energy_kwh:.2f} kWh/hari**."
        )
        with st.expander("Detail Iterasi Terakhir"):
            if result.iterations:
                snap = result.iterations[-1]
                st.write(snap.explanation)
    else:
        st.warning(f"Solver mengembalikan status: **{result.status}**. Periksa input Anda.")


# ═══════════════════════════════════════════════════════════════════════════
# TAB 2 — Iterasi Tableau
# ═══════════════════════════════════════════════════════════════════════════
with tab_iterasi:
    st.markdown('<div class="section-header">Tableau Dual Simplex per Iterasi</div>', unsafe_allow_html=True)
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
    render_tableau_section(model, result)


# ═══════════════════════════════════════════════════════════════════════════
# TAB 3 — Grafik RHS
# ═══════════════════════════════════════════════════════════════════════════
with tab_rhs:
    st.markdown('<div class="section-header">Kelayakan Primal per Iterasi</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="info-box">'
        'RHS negatif menunjukkan pelanggaran kelayakan primal (primal-infeasible). '
        'Dual Simplex memperbaiki satu pelanggaran per iterasi hingga semua RHS menjadi nonnegatif.'
        '</div>',
        unsafe_allow_html=True,
    )
    render_rhs_chart(model, result)


# ═══════════════════════════════════════════════════════════════════════════
# TAB 4 — Formulasi Primal-Dual
# ═══════════════════════════════════════════════════════════════════════════
with tab_dualitas:
    st.markdown('<div class="section-header">Formulasi Primal</div>', unsafe_allow_html=True)

    with st.expander("Model Primal (Minimisasi)", expanded=True):
        n = model.n_vars
        m = model.n_constraints

        obj_terms = " + ".join(
            f"{model.c[i]:.4f} x_{{{i+1}}}" for i in range(n)
        )
        st.markdown(f"**Fungsi Tujuan:**  min Z = {obj_terms}")

        st.markdown("**Variabel Keputusan:**")
        for i, name in enumerate(model.var_names):
            st.markdown(f"- x_{{{i+1}}} = durasi pemakaian *{name}* (jam/hari)")

        st.markdown("**Kendala (Bentuk Standar ≤):**")
        for i in range(m):
            row_A = model.A[i]
            rhs_val = model.b[i]
            terms = " + ".join(
                f"({row_A[j]:.4g}) x_{{{j+1}}}" for j in range(n) if abs(row_A[j]) > 1e-9
            )
            st.markdown(f"- {model.constraint_names[i]}: {terms} ≤ {rhs_val:.4g}")

    st.markdown("---")
    st.markdown('<div class="section-header">Formulasi Dual</div>', unsafe_allow_html=True)

    with st.expander("Model Dual (Maksimasi)", expanded=True):
        dual_obj_terms = " + ".join(
            f"({model.dual_c[i]:.4g}) y_{{{i+1}}}" for i in range(m)
        )
        st.markdown(f"**Fungsi Tujuan Dual:**  max W = {dual_obj_terms}")

        st.markdown("**Hubungan variabel Dual dengan kendala Primal:**")
        for i, dname in enumerate(model.dual_var_names):
            st.markdown(f"- {dname} berkorespondensi dengan kendala primal: *{model.constraint_names[i]}*")

        st.markdown("**Kendala Dual** (-A^T y ≤ c):")
        for i, dc_name in enumerate(model.dual_constraint_names):
            row_dA = model.dual_A[i]
            rhs_val = model.dual_b[i]
            terms = " + ".join(
                f"({row_dA[j]:.4g}) y_{{{j+1}}}" for j in range(m) if abs(row_dA[j]) > 1e-9
            )
            st.markdown(f"- {dc_name}: {terms} ≤ {rhs_val:.4f}")

    st.markdown("---")
    st.markdown('<div class="section-header">Shadow Price dan Strong Duality</div>', unsafe_allow_html=True)

    if result.status == "Optimal" and result.shadow_prices is not None:
        sp_rows = shadow_price_table(model, result)
        df_sp = pd.DataFrame(sp_rows)
        st.dataframe(df_sp, use_container_width=True, hide_index=True)

        st.markdown(
            '<div class="info-box">'
            'Shadow price (harga bayangan) menunjukkan seberapa besar perubahan nilai optimal Z '
            'jika batas kanan (RHS) kendala berubah sebesar satu satuan. '
            'Untuk kendala <code>min_daya_harian</code>, shadow price bernilai positif sebesar tarif per kWh '
            'ketika kendala aktif, yang artinya kenaikan target energi harian 1 kWh menaikkan biaya minimum sebesar nilai tersebut.'
            '</div>',
            unsafe_allow_html=True,
        )

        st.markdown("---")
        st.markdown('<div class="section-header">Verifikasi Strong Duality</div>', unsafe_allow_html=True)

        sd = verify_strong_duality(result)
        c_sd1, c_sd2, c_sd3 = st.columns(3)
        with c_sd1:
            st.metric("Nilai Optimal Primal (Z*)", f"Rp {sd['primal_obj']:,.4f}" if sd['primal_obj'] is not None else "-")
        with c_sd2:
            st.metric("Nilai Optimal Dual (W*)", f"Rp {sd['dual_obj']:,.4f}" if sd['dual_obj'] is not None else "-")
        with c_sd3:
            gap_label = f"{sd['gap']:.2e}" if sd['gap'] is not None else "-"
            st.metric("|Z* - W*|", gap_label)

        if sd["verified"]:
            st.success(
                f"Strong Duality TERPENUHI: |Z* - W*| = {sd['gap']:.2e} ≤ ε = {sd['epsilon']:.2e}"
            )
        else:
            st.error(sd["note"])

        with st.expander("Penjelasan Konvensi Strong Duality"):
            st.markdown(
                f"""
Teorema Strong Duality menyatakan bahwa jika masalah Primal dan Dual sama-sama memiliki solusi optimal, maka nilai optimalnya identik:

**Z* = W***

Verifikasi numerik menggunakan toleransi ε = `{sd['epsilon']}`:

| Kondisi | Keterangan |
|---|---|
| \\|Z* - W*\\| ≤ ε | Strong Duality terpenuhi |

**Konvensi tanda yang digunakan:**
- Primal: minimisasi, semua kendala dikonversi ke bentuk standar `A x ≤ b` (dengan `x ≥ 0`)
- Dual: maksimasi `W = -b^T y`, kendala `-A^T y ≤ c`, dengan `y ≥ 0`
- Shadow price = nilai variabel dual `y_i` di solusi optimal = reduced cost variabel slack `s_i` pada baris objective tableau akhir
"""
            )
    else:
        st.info(f"Verifikasi Strong Duality hanya tersedia pada status Optimal. Status saat ini: {result.status}")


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
