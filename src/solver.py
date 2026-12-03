"""
solver.py
Implementasi Dual Simplex kustom dengan perekaman riwayat iterasi lengkap.

Konvensi
=========
- Tableau bentuk minimisasi: baris objective berisi reduced cost c_j - Z_j.
- Dual-feasible: semua reduced cost >= 0.
- Primal-feasible: semua RHS >= 0.
- Leaving variable: baris dengan RHS paling negatif (paling infeasible).
- Entering variable: kolom j di mana a_{r,j} < 0, minimisasi rasio |rc_j / a_{r,j}|.
  Rasio terkecil (non-negatif) dipilih; tie-breaking: indeks kolom terkecil.
- Toleransi numerik: FEASIBILITY_TOL = 1e-9, RATIO_TOL = 1e-9.
"""
from __future__ import annotations
from typing import List, Optional, Tuple
import numpy as np

from src.models import IterationSnapshot, SolverResult, PrimalDualModel
from src.formulation import build_initial_tableau

FEASIBILITY_TOL = 1e-9
RATIO_TOL = 1e-9
MAX_ITERATIONS = 500


def _all_col_names(model: PrimalDualModel) -> List[str]:
    return model.var_names + [f"s{i+1}" for i in range(model.n_constraints)]


def _basis_names(basis: List[int], col_names: List[str]) -> List[str]:
    return [col_names[b] for b in basis]


def _compute_reduced_costs(T: np.ndarray, m: int) -> np.ndarray:
    """Baris objective dari tableau (sudah ter-update setiap iterasi)."""
    return T[m, :-1].copy()


def _select_leaving(T: np.ndarray, m: int) -> Optional[int]:
    """
    Pilih baris leaving: RHS paling negatif.
    Kembalikan None jika semua RHS >= 0 (primal-feasible => optimal).
    """
    rhs = T[:m, -1]
    most_neg = np.min(rhs)
    if most_neg >= -FEASIBILITY_TOL:
        return None
    candidates = np.where(rhs < -FEASIBILITY_TOL)[0]
    # tie-break: indeks baris terkecil
    return int(candidates[np.argmin(rhs[candidates])])


def _select_entering(
    T: np.ndarray, leaving_row: int, m: int, n_cols: int
) -> Tuple[Optional[int], Optional[np.ndarray]]:
    """
    Pilih kolom entering menggunakan aturan Dual Simplex.
    Kolom j dipilih jika a_{leaving_row, j} < 0.
    Rasio = reduced_cost_j / |a_{leaving_row, j}|  (harus >= 0).
    Pilih j dengan rasio minimum; tie-break indeks terkecil.
    Kembalikan (entering_col, rasio_array) atau (None, None) jika infeasible.
    """
    pivot_row_entries = T[leaving_row, :-1]  # exclude RHS
    rc = T[m, :-1]

    ratios = np.full(n_cols, np.inf)
    for j in range(n_cols):
        if pivot_row_entries[j] < -RATIO_TOL:
            if rc[j] >= -FEASIBILITY_TOL:
                ratios[j] = max(0.0, float(rc[j])) / abs(float(pivot_row_entries[j]))

    if np.all(np.isinf(ratios)):
        return None, None

    min_ratio = float(np.min(ratios))
    tie_candidates = np.where(ratios <= min_ratio + RATIO_TOL)[0]
    entering = int(tie_candidates[0])
    return entering, ratios


def _pivot(T: np.ndarray, pivot_row: int, pivot_col: int) -> np.ndarray:
    """Lakukan operasi baris elementer (Gauss-Jordan) pada tableau."""
    T = T.copy()
    pivot_elem = T[pivot_row, pivot_col]
    if abs(pivot_elem) < 1e-15:
        raise ValueError("Pivot element mendekati nol — masalah numerik.")
    T[pivot_row] = T[pivot_row] / pivot_elem
    for i in range(T.shape[0]):
        if i != pivot_row:
            T[i] -= T[i, pivot_col] * T[pivot_row]
    return T


def run_dual_simplex(model: PrimalDualModel) -> SolverResult:
    """
    Jalankan Dual Simplex dan kembalikan SolverResult dengan riwayat iterasi.
    """
    n = model.n_vars
    m = model.n_constraints
    col_names = _all_col_names(model)
    n_cols = len(col_names)
    constraint_names = model.constraint_names

    T, basis = build_initial_tableau(model)
    iterations: List[IterationSnapshot] = []

    # --- Validasi dual-feasibility awal ---
    rc_init = _compute_reduced_costs(T, m)
    if np.any(rc_init[:n] < -FEASIBILITY_TOL):
        return SolverResult(
            status="Invalid input",
            objective_value=None,
            x_values=None,
            iterations=[],
            num_iterations=0,
            variable_names=model.var_names,
            constraint_names=constraint_names,
        )

    iter_count = 0

    while iter_count < MAX_ITERATIONS:
        rc = _compute_reduced_costs(T, m)
        rhs = T[:m, -1].copy()

        leaving_row = _select_leaving(T, m)

        if leaving_row is None:
            # Optimal
            snap = IterationSnapshot(
                iteration=iter_count,
                tableau=T.copy(),
                basis=basis[:],
                rhs=rhs,
                reduced_costs=rc,
                ratios=None,
                pivot_row=None,
                pivot_col=None,
                leaving_var=None,
                entering_var=None,
                explanation="Semua nilai RHS >= 0. Solusi optimal tercapai.",
            )
            iterations.append(snap)
            break

        entering_col, ratios = _select_entering(T, leaving_row, m, n_cols)

        if entering_col is None:
            # Model infeasible
            snap = IterationSnapshot(
                iteration=iter_count,
                tableau=T.copy(),
                basis=basis[:],
                rhs=rhs,
                reduced_costs=rc,
                ratios=None,
                pivot_row=leaving_row,
                pivot_col=None,
                leaving_var=col_names[basis[leaving_row]],
                entering_var=None,
                explanation=(
                    f"Baris leaving: {col_names[basis[leaving_row]]} (RHS = {rhs[leaving_row]:.6f}). "
                    "Tidak ada kolom pivot yang valid — model INFEASIBLE."
                ),
            )
            iterations.append(snap)
            return SolverResult(
                status="Infeasible",
                objective_value=None,
                x_values=None,
                iterations=iterations,
                num_iterations=iter_count,
                variable_names=model.var_names,
                constraint_names=constraint_names,
            )

        leaving_name = col_names[basis[leaving_row]]
        entering_name = col_names[entering_col]
        ratio_val = ratios[entering_col]

        explanation = (
            f"Iterasi {iter_count + 1}: "
            f"Leaving = {leaving_name} (baris {leaving_row + 1}, RHS = {rhs[leaving_row]:.6f}). "
            f"Entering = {entering_name} (kolom {entering_col + 1}, rasio = {ratio_val:.6f}). "
            f"Elemen pivot = {T[leaving_row, entering_col]:.6f}."
        )

        snap = IterationSnapshot(
            iteration=iter_count,
            tableau=T.copy(),
            basis=basis[:],
            rhs=rhs,
            reduced_costs=rc,
            ratios=ratios,
            pivot_row=leaving_row,
            pivot_col=entering_col,
            leaving_var=leaving_name,
            entering_var=entering_name,
            explanation=explanation,
        )
        iterations.append(snap)

        try:
            T = _pivot(T, leaving_row, entering_col)
        except ValueError as e:
            return SolverResult(
                status="Numerical issue",
                objective_value=None,
                x_values=None,
                iterations=iterations,
                num_iterations=iter_count,
                variable_names=model.var_names,
                constraint_names=constraint_names,
            )

        basis[leaving_row] = entering_col
        iter_count += 1

    else:
        return SolverResult(
            status="Iteration limit",
            objective_value=None,
            x_values=None,
            iterations=iterations,
            num_iterations=iter_count,
            variable_names=model.var_names,
            constraint_names=constraint_names,
        )

    # Ekstrak solusi
    x_values = np.zeros(n)
    for i, b in enumerate(basis):
        if b < n:
            x_values[b] = T[i, -1]

    obj_val = float(model.c @ x_values)

    # Shadow prices = nilai variabel dual = reduced cost variabel slack
    shadow_prices = np.zeros(m)
    rc_final = T[m, :-1]
    for j in range(m):
        slack_col = n + j
        shadow_prices[j] = rc_final[slack_col]

    # Nilai objective dual = (-b)^T * shadow_prices = dual_c^T * shadow_prices
    dual_obj = float(model.dual_c @ shadow_prices)

    return SolverResult(
        status="Optimal",
        objective_value=obj_val,
        x_values=x_values,
        iterations=iterations,
        num_iterations=iter_count,
        variable_names=model.var_names,
        constraint_names=constraint_names,
        shadow_prices=shadow_prices,
        dual_objective=dual_obj,
    )


def run_dual_lp_simplex(model: PrimalDualModel) -> SolverResult:
    """
    Selesaikan model Dual LP (maksimasi: max -b^T y s.t. -A^T y <= c, y >= 0)
    menggunakan metode Simplex standar dan kembalikan riwayat iterasinya.
    Baris objective menggunakan konvensi Z_j - C_j (optimal jika semua Z_j - C_j >= 0).
    """
    m_vars = model.n_constraints
    n_cons = model.n_vars
    col_names = model.dual_var_names + [f"u{i+1}" for i in range(n_cons)]
    constraint_names = model.dual_constraint_names

    if np.any(model.dual_b < -FEASIBILITY_TOL):
        return SolverResult(
            status="Invalid input",
            objective_value=None,
            x_values=None,
            iterations=[],
            num_iterations=0,
            variable_names=model.dual_var_names,
            constraint_names=constraint_names,
        )

    T = np.zeros((n_cons + 1, m_vars + n_cons + 1), dtype=float)
    T[:n_cons, :m_vars] = model.dual_A
    T[:n_cons, m_vars:m_vars + n_cons] = np.eye(n_cons)
    T[:n_cons, -1] = model.dual_b
    T[n_cons, :m_vars] = -model.dual_c

    basis = list(range(m_vars, m_vars + n_cons))
    iterations: List[IterationSnapshot] = []
    iter_count = 0

    while iter_count < MAX_ITERATIONS:
        rc = _compute_reduced_costs(T, n_cons)
        rhs = T[:n_cons, -1].copy()

        min_rc = float(np.min(rc))
        if min_rc >= -FEASIBILITY_TOL:
            iterations.append(IterationSnapshot(
                iteration=iter_count,
                tableau=T.copy(),
                basis=basis[:],
                rhs=rhs,
                reduced_costs=rc,
                ratios=None,
                pivot_row=None,
                pivot_col=None,
                leaving_var=None,
                entering_var=None,
                explanation="Semua nilai Zj - Cj >= 0. Solusi optimal Dual tercapai.",
            ))
            break

        enter_candidates = np.where(rc < -FEASIBILITY_TOL)[0]
        entering_col = int(enter_candidates[np.argmin(rc[enter_candidates])])

        col_entries = T[:n_cons, entering_col]
        ratios = np.full(n_cons, np.inf)
        for i in range(n_cons):
            if col_entries[i] > RATIO_TOL and rhs[i] >= -FEASIBILITY_TOL:
                ratios[i] = max(0.0, float(rhs[i])) / float(col_entries[i])

        if np.all(np.isinf(ratios)):
            entering_name = col_names[entering_col]
            iterations.append(IterationSnapshot(
                iteration=iter_count,
                tableau=T.copy(),
                basis=basis[:],
                rhs=rhs,
                reduced_costs=rc,
                ratios=ratios,
                pivot_row=None,
                pivot_col=entering_col,
                leaving_var=None,
                entering_var=entering_name,
                explanation=f"Kolom entering {entering_name} tidak memiliki rasio positif — model UNBOUNDED.",
            ))
            return SolverResult(
                status="Unbounded",
                objective_value=None,
                x_values=None,
                iterations=iterations,
                num_iterations=iter_count,
                variable_names=model.dual_var_names,
                constraint_names=constraint_names,
            )

        min_ratio = float(np.min(ratios))
        tie_rows = np.where(ratios <= min_ratio + RATIO_TOL)[0]
        leaving_row = int(tie_rows[0])

        leaving_name = col_names[basis[leaving_row]]
        entering_name = col_names[entering_col]

        iterations.append(IterationSnapshot(
            iteration=iter_count,
            tableau=T.copy(),
            basis=basis[:],
            rhs=rhs,
            reduced_costs=rc,
            ratios=ratios,
            pivot_row=leaving_row,
            pivot_col=entering_col,
            leaving_var=leaving_name,
            entering_var=entering_name,
            explanation=(
                f"Iterasi {iter_count + 1}: Entering = {entering_name}, "
                f"Leaving = {leaving_name}, Rasio = {ratios[entering_col]:.6f}."
            ),
        ))

        try:
            T = _pivot(T, leaving_row, entering_col)
        except ValueError:
            return SolverResult(
                status="Numerical issue",
                objective_value=None,
                x_values=None,
                iterations=iterations,
                num_iterations=iter_count,
                variable_names=model.dual_var_names,
                constraint_names=constraint_names,
            )

        basis[leaving_row] = entering_col
        iter_count += 1
    else:
        return SolverResult(
            status="Iteration limit",
            objective_value=None,
            x_values=None,
            iterations=iterations,
            num_iterations=iter_count,
            variable_names=model.dual_var_names,
            constraint_names=constraint_names,
        )

    y_values = np.zeros(m_vars)
    for i, b in enumerate(basis):
        if b < m_vars:
            y_values[b] = T[i, -1]

    obj_val = float(model.dual_c @ y_values)
    primal_shadow = np.array([T[n_cons, m_vars + j] for j in range(n_cons)], dtype=float)
    primal_obj = float(model.dual_b @ primal_shadow)

    return SolverResult(
        status="Optimal",
        objective_value=obj_val,
        x_values=y_values,
        iterations=iterations,
        num_iterations=iter_count,
        variable_names=model.dual_var_names,
        constraint_names=constraint_names,
        shadow_prices=primal_shadow,
        dual_objective=primal_obj,
    )
