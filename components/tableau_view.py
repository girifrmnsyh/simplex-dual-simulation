"""
tableau_view.py
Komponen untuk menampilkan tableau iterasi Dual Simplex secara interaktif.
"""
from __future__ import annotations
from typing import List
import numpy as np
import pandas as pd
import streamlit as st

from src.models import IterationSnapshot, SolverResult, PrimalDualModel


# ---- Warna pivot ----
COLOR_PIVOT_CELL = "#ff5a20"
COLOR_PIVOT_ROW  = "#ffd8c9"
COLOR_PIVOT_COL  = "#e6e2da"
COLOR_OBJ_ROW    = "#f0ece4"


def _build_col_names(model: PrimalDualModel) -> List[str]:
    n = model.n_vars
    m = model.n_constraints
    return model.var_names + [f"s{i+1}" for i in range(m)] + ["RHS"]


def _style_tableau(df: pd.DataFrame, pivot_row: int | None, pivot_col: int | None) -> pd.io.formats.style.Styler:
    """Terapkan warna pivot pada DataFrame tableau."""
    n_rows, n_cols = df.shape
    rhs_col_idx = n_cols - 1

    def highlighter(data: pd.DataFrame):
        styles = pd.DataFrame("", index=data.index, columns=data.columns)

        if pivot_row is not None and pivot_col is not None:
            # Baris pivot
            styles.iloc[pivot_row, :] = f"background-color: {COLOR_PIVOT_ROW};"
            # Kolom pivot
            styles.iloc[:, pivot_col] = f"background-color: {COLOR_PIVOT_COL};"
            # Sel pivot
            styles.iloc[pivot_row, pivot_col] = (
                f"background-color: {COLOR_PIVOT_CELL}; color: white; font-weight: bold;"
            )

        # Baris objective (terakhir)
        styles.iloc[-1, :] = f"background-color: {COLOR_OBJ_ROW}; font-style: italic;"
        if pivot_row is not None and pivot_col is not None:
            # Jangan timpa highlight pivot jika berlaku di baris objective
            pass

        return styles

    styler = df.style.apply(highlighter, axis=None).format("{:.4f}")
    return styler


def render_tableau_section(model: PrimalDualModel, result: SolverResult):
    """Render tab Iterasi Tableau dengan slider dan tabel berwarna."""
    if not result.iterations:
        st.info("Tidak ada iterasi untuk ditampilkan.")
        return

    col_names = _build_col_names(model)
    n = model.n_vars
    m = model.n_constraints

    n_iters = len(result.iterations)

    st.markdown("#### Navigasi Iterasi")
    iter_idx = st.slider(
        "Pilih Iterasi",
        min_value=0,
        max_value=n_iters - 1,
        value=0,
        step=1,
        format="Iterasi %d",
        key="iter_slider",
    )

    snap: IterationSnapshot = result.iterations[iter_idx]

    # Penjelasan iterasi
    with st.container():
        st.info(snap.explanation)

    col1, col2, col3 = st.columns(3)
    with col1:
        pivot_leaving = snap.leaving_var if snap.leaving_var else "-"
        st.metric("Leaving Variable", pivot_leaving)
    with col2:
        pivot_entering = snap.entering_var if snap.entering_var else "-"
        st.metric("Entering Variable", pivot_entering)
    with col3:
        status_label = "Optimal" if snap.pivot_row is None and snap.pivot_col is None else "Pivot"
        st.metric("Status Iterasi", status_label)

    st.markdown("---")
    st.markdown("**Tableau**")

    # Buat DataFrame dari tableau
    T = snap.tableau
    basis_names = [col_names[b] for b in snap.basis] + ["Objective (Z)"]

    tableau_data = np.vstack([T[:m, :], T[m, :]])
    df_tableau = pd.DataFrame(
        tableau_data,
        index=basis_names,
        columns=col_names,
    )

    pivot_r = snap.pivot_row
    pivot_c = snap.pivot_col

    styled = _style_tableau(df_tableau, pivot_r, pivot_c)
    st.dataframe(styled, use_container_width=True, height=400)

    # Tampilkan reduced costs
    st.markdown("**Reduced Cost (Cj - Zj)**")
    rc_df = pd.DataFrame(
        [snap.reduced_costs],
        columns=col_names[:-1],
        index=["Cj - Zj"],
    )
    st.dataframe(rc_df.style.format("{:.4f}"), use_container_width=True)

    # Tampilkan rasio jika ada
    if snap.ratios is not None:
        st.markdown("**Rasio Pemilihan Entering Variable**")
        ratio_vals = snap.ratios[:-1] if len(snap.ratios) > len(col_names) - 1 else snap.ratios
        ratio_display = []
        for j, r in enumerate(ratio_vals):
            ratio_display.append({
                "Variabel": col_names[j],
                "Rasio": "inf" if np.isinf(r) else f"{r:.6f}",
                "Dipilih": "Ya" if j == snap.pivot_col else "",
            })
        ratio_df = pd.DataFrame(ratio_display)
        st.dataframe(ratio_df, use_container_width=True, hide_index=True)
