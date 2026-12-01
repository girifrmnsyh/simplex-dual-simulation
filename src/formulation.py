"""
formulation.py
Membangun model LP (Primal) dari daftar Device, kemudian menurunkan model Dual-nya.

Konvensi Tableau yang Digunakan
================================
Fungsi tujuan : min Z = c^T x
Semua kendala dikonversi ke bentuk   a_i^T x <= b_i   (dengan b_i bisa negatif)
Variabel slack s_i ditambahkan sehingga: a_i^T x + s_i = b_i
Tableau disusun sebagai:

    [A | I | b]       <- baris kendala (m baris)
    [c | 0 | 0]       <- baris objective (indeks m)

Reduced cost baris objective = c_j - Z_j  (konvensi minimisasi).
Dual-feasible jika semua reduced cost >= 0 pada iterasi awal.
Primal-feasible jika semua b_i >= 0.

Konvensi Dualitas
=================
Primal : min Z = c^T x    s.t.   A x <= b,   x >= 0
Dual   : max W = -b^T y   s.t.  -A^T y <= c, y >= 0
Nilai variabel dual y_i sama dengan shadow price (reduced cost variabel slack s_i pada solusi optimal).
"""
from __future__ import annotations
from typing import List, Tuple
import numpy as np

from src.models import Device, PrimalDualModel


def build_primal_model(
    devices: List[Device],
    tariff: float,
    min_energy_kwh: float,
) -> PrimalDualModel:
    """
    Bangun model LP Primal dari daftar Device.

    Variabel keputusan: x_i = durasi pemakaian perangkat ke-i (jam/hari)

    Kendala per perangkat:
        (a) -x_i <= -L_i     (batas bawah, mengubah >= menjadi <=)
        (b)  x_i <= U_i      (batas atas)

    Kendala minimal daya listrik harian (kWh):
        (c) -sum((P_i / 1000) * x_i) <= -min_energy_kwh
            (ekuivalen dengan sum((P_i / 1000) * x_i) >= min_energy_kwh)

    Jumlah kendala = 2*n + 1.
    """
    n = len(devices)
    costs = np.array([d.cost_per_hour(tariff) for d in devices], dtype=float)
    energy_coeffs = np.array([d.power_watt / 1000.0 for d in devices], dtype=float)

    rows_A = []
    rows_b = []
    c_names = []
    senses = []

    for i, dev in enumerate(devices):
        # -x_i <= -L_i
        row_lb = np.zeros(n)
        row_lb[i] = -1.0
        rows_A.append(row_lb)
        rows_b.append(-dev.min_hours)
        c_names.append(f"lb_{dev.name}")
        senses.append("<=")

        # x_i <= U_i
        row_ub = np.zeros(n)
        row_ub[i] = 1.0
        rows_A.append(row_ub)
        rows_b.append(dev.max_hours)
        c_names.append(f"ub_{dev.name}")
        senses.append("<=")

    # Kendala minimal daya listrik harian: -sum((P_i/1000) * x_i) <= -min_energy_kwh
    rows_A.append(-energy_coeffs)
    rows_b.append(-float(min_energy_kwh))
    c_names.append("min_daya_harian")
    senses.append("<=")

    A = np.array(rows_A, dtype=float)
    b = np.array(rows_b, dtype=float)
    m = A.shape[0]

    var_names = [d.name for d in devices]

    # Turunkan model Dual:
    # Primal: min c^T x   s.t.  A x <= b,   x >= 0
    # Dual  : max -b^T y  s.t. -A^T y <= c, y >= 0
    dual_c = -b.copy()           # koefisien fungsi tujuan dual: max (-b)^T y
    dual_A = -A.T.copy()         # matriks kendala dual (n x m): (-A^T) y <= c
    dual_b = costs.copy()        # RHS dual: c
    dual_var_names = [f"y_{i+1}" for i in range(m)]
    dual_constraint_names = [f"dual_{v}" for v in var_names]

    return PrimalDualModel(
        n_vars=n,
        n_constraints=m,
        c=costs,
        A=A,
        b=b,
        var_names=var_names,
        constraint_names=c_names,
        constraint_senses=senses,
        dual_c=dual_c,
        dual_A=dual_A,
        dual_b=dual_b,
        dual_var_names=dual_var_names,
        dual_constraint_names=dual_constraint_names,
    )


def build_initial_tableau(model: PrimalDualModel) -> Tuple[np.ndarray, List[int]]:
    """
    Bangun tableau awal dengan variabel slack.

    Kolom: [x_1 ... x_n | s_1 ... s_m | RHS]
    Baris: [kendala_1 ... kendala_m | objective]

    Basis awal: s_1 ... s_m  (indeks n sampai n+m-1)
    Baris objective (baris ke-m): [c | 0 | 0]

    Dual-feasible karena semua c_i >= 0 (biaya per jam >= 0).
    """
    n = model.n_vars
    m = model.n_constraints

    T = np.zeros((m + 1, n + m + 1), dtype=float)

    # Baris kendala
    T[:m, :n] = model.A
    T[:m, n:n + m] = np.eye(m)
    T[:m, -1] = model.b

    # Baris objective: reduced cost = c_j - Z_j
    T[m, :n] = model.c

    basis = list(range(n, n + m))
    return T, basis
