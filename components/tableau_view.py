"""
tableau_view.py
Komponen untuk menampilkan tableau iterasi Primal dan Dual secara interaktif.
"""
from __future__ import annotations
from typing import List
import pandas as pd
import streamlit as st

from src.models import IterationSnapshot, SolverResult, PrimalDualModel
from src.formatters import format_number


# ---- Warna pivot ----
COLOR_PIVOT_CELL = "#ff5a20"
COLOR_PIVOT_ROW  = "#ffd8c9"
COLOR_PIVOT_COL  = "#e6e2da"
COLOR_OBJ_ROW    = "#f0ece4"


def _build_col_names(model: PrimalDualModel, mode: str) -> tuple[List[str], int, str]:
    if mode == "Dual":
        m = model.n_vars
        cols = model.dual_var_names + [f"u{i+1}" for i in range(m)] + ["RHS"]
        return cols, m, "Objective (W)"
    m = model.n_constraints
    cols = model.var_names + [f"s{i+1}" for i in range(m)] + ["RHS"]
    return cols, m, "Objective (Z)"


def _style_tableau(df: pd.DataFrame, pivot_row: int | None, pivot_col: int | None) -> pd.io.formats.style.Styler:
    """Terapkan warna pivot pada DataFrame tableau."""
    def highlighter(data: pd.DataFrame):
        styles = pd.DataFrame("", index=data.index, columns=data.columns)

        if pivot_row is not None and pivot_col is not None:
            # Baris pivot (teks gelap eksplisit agar terbaca di tema terang & gelap)
            styles.iloc[pivot_row, :] = f"background-color: {COLOR_PIVOT_ROW}; color: #121212;"
            # Kolom pivot
            styles.iloc[:, pivot_col] = f"background-color: {COLOR_PIVOT_COL}; color: #121212;"
            # Sel pivot
            styles.iloc[pivot_row, pivot_col] = (
                f"background-color: {COLOR_PIVOT_CELL}; color: #ffffff; font-weight: bold;"
            )

        # Baris objective (terakhir)
        styles.iloc[-1, :] = f"background-color: {COLOR_OBJ_ROW}; color: #121212; font-style: italic;"
        return styles

    return df.style.apply(highlighter, axis=None).format(format_number)


def render_tableau_section(
    model: PrimalDualModel,
    result: SolverResult,
    iter_idx: int,
    mode: str = "Primal",
):
    """Render tabel tableau pada iterasi ke-iter_idx untuk mode Primal atau Dual."""
    if not result.iterations:
        st.info("Tidak ada iterasi untuk ditampilkan.")
        return

    col_names, _, obj_label = _build_col_names(model, mode)
    snap: IterationSnapshot = result.iterations[iter_idx]
    basis_names = [col_names[b] for b in snap.basis] + [obj_label]

    df_tableau = pd.DataFrame(
        snap.tableau,
        index=basis_names,
        columns=col_names,
    )
    df_tableau.index.name = "Basis"

    styled = _style_tableau(df_tableau, snap.pivot_row, snap.pivot_col)
    st.dataframe(styled, use_container_width=True)
