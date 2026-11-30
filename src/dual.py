"""
dual.py
Fungsi untuk menampilkan formulasi Dual dan verifikasi Strong Duality.
"""
from __future__ import annotations
import numpy as np
from src.models import PrimalDualModel, SolverResult

STRONG_DUALITY_EPS = 1e-6


def verify_strong_duality(result: SolverResult) -> dict:
    """
    Verifikasi Strong Duality: |Z* - W*| <= epsilon.
    Kembalikan dict berisi nilai, selisih, status, dan epsilon yang digunakan.
    """
    if result.status != "Optimal":
        return {
            "verified": False,
            "primal_obj": None,
            "dual_obj": None,
            "gap": None,
            "epsilon": STRONG_DUALITY_EPS,
            "note": f"Solver tidak mencapai status Optimal ({result.status}).",
        }

    z = result.objective_value
    w = result.dual_objective
    gap = abs(z - w)
    verified = gap <= STRONG_DUALITY_EPS

    return {
        "verified": verified,
        "primal_obj": z,
        "dual_obj": w,
        "gap": gap,
        "epsilon": STRONG_DUALITY_EPS,
        "note": (
            f"|Z* - W*| = {gap:.2e} <= {STRONG_DUALITY_EPS:.2e}  =>  Strong Duality TERPENUHI"
            if verified
            else f"|Z* - W*| = {gap:.2e} > {STRONG_DUALITY_EPS:.2e}  =>  Strong Duality TIDAK terpenuhi"
        ),
    }


def shadow_price_table(model: PrimalDualModel, result: SolverResult) -> list[dict]:
    """
    Kembalikan list of dict berisi label kendala dan shadow price-nya.
    Shadow price dari kendala batas bawah lb: nilai >= 0.
    Shadow price dari kendala batas atas ub: nilai >= 0.
    """
    rows = []
    if result.shadow_prices is None:
        return rows
    for i, cname in enumerate(model.constraint_names):
        rows.append({
            "Kendala": cname,
            "Shadow Price (Rp/jam)": float(result.shadow_prices[i]),
        })
    return rows
