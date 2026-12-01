"""
input_form.py
Komponen sidebar untuk input parameter global dan tabel perangkat.
"""
from __future__ import annotations
import pandas as pd
import streamlit as st


DEFAULT_DEVICES = pd.DataFrame([
    {"Nama Perangkat": "Kipas Angin",   "Kategori": "Pendingin",     "Daya (Watt)": 50,  "Min Jam/Hari": 3, "Maks Jam/Hari": 20},
    {"Nama Perangkat": "Laptop",        "Kategori": "Produktivitas", "Daya (Watt)": 60,  "Min Jam/Hari": 2, "Maks Jam/Hari": 8},
    {"Nama Perangkat": "Handphone",     "Kategori": "Lainnya",       "Daya (Watt)": 38,  "Min Jam/Hari": 1, "Maks Jam/Hari": 5},
    {"Nama Perangkat": "Rice Cooker",   "Kategori": "Dapur",         "Daya (Watt)": 120, "Min Jam/Hari": 0, "Maks Jam/Hari": 3},
    {"Nama Perangkat": "Panci Listrik", "Kategori": "Dapur",         "Daya (Watt)": 150, "Min Jam/Hari": 0, "Maks Jam/Hari": 1},
])

COLUMN_CONFIG = {
    "Nama Perangkat":  st.column_config.TextColumn("Nama Perangkat", required=True),
    "Kategori":        st.column_config.SelectboxColumn(
                           "Kategori",
                           options=["Pendingin", "Produktivitas", "Dapur", "Hiburan", "Pencahayaan", "Lainnya"],
                           required=True,
                       ),
    "Daya (Watt)":     st.column_config.NumberColumn("Daya (Watt)", min_value=0.1, step=1.0, format="%.1f", required=True),
    "Min Jam/Hari":    st.column_config.NumberColumn("Min Jam/Hari", min_value=0.0, max_value=24.0, step=0.5, format="%.1f", required=True),
    "Maks Jam/Hari":   st.column_config.NumberColumn("Maks Jam/Hari", min_value=0.0, max_value=24.0, step=0.5, format="%.1f", required=True),
}


def render_sidebar() -> tuple[pd.DataFrame, float, float]:
    """
    Render sidebar dan kembalikan (df_perangkat, tarif, min_energy_kwh).
    """
    with st.sidebar:
        st.markdown("## Parameter Global")
        st.markdown("---")

        tariff = st.number_input(
            "Tarif Listrik (Rp/kWh)",
            min_value=0.0,
            value=1444.70,
            step=10.0,
            format="%.2f",
            help="Sesuaikan dengan golongan tarif PLN Anda.",
        )

        min_energy_kwh = st.number_input(
            "Minimal Daya Listrik (kWh) Harian",
            min_value=0.0,
            value=1.0,
            step=0.5,
            format="%.2f",
            help="Kebutuhan minimal konsumsi energi listrik harian (default 1,00 kWh).",
        )

        st.markdown("---")
        st.markdown("### Daftar Perangkat")
        st.caption("Tambah, ubah, atau hapus perangkat sesuai kebutuhan.")

        if "device_df" not in st.session_state:
            st.session_state["device_df"] = DEFAULT_DEVICES.copy()

        edited_df = st.data_editor(
            st.session_state["device_df"],
            column_config=COLUMN_CONFIG,
            num_rows="dynamic",
            use_container_width=True,
            key="device_editor",
        )

        # Simpan perubahan ke session_state
        st.session_state["device_df"] = edited_df

        if st.button("Reset ke Data Awal", use_container_width=True):
            st.session_state["device_df"] = DEFAULT_DEVICES.copy()
            st.rerun()

    return edited_df, tariff, min_energy_kwh
