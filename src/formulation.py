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
"""
from __future__ import annotations
from typing import List, Tuple
import numpy as np

from src.models import Device, PrimalDualModel


def build_primal_model(
    devices: List[Device],
    tariff: float,
    fan_target: float,
    fan_device_index: int,          # indeks perangkat kipas angin dalam list devices
) -> PrimalDualModel:
    """
    Bangun model LP Primal dari daftar Device.

    Variabel keputusan: x_i = durasi pemakaian perangkat ke-i (jam/hari)

    Kendala per perangkat:
        (a) -x_i <= -L_i     (batas bawah, mengubah >= menjadi <=)
        (b)  x_i <= U_i      (batas atas)

    Kendala target kipas:
        (c) -x_fan <= -H_fan  (target minimum kipas)

    Jumlah kendala = 2*n + 1  (1 untuk target kipas).
    Namun kendala (c) redundan jika fan_target == 0, kita tetap sertakan agar konsisten.
    """
    n = len(devices)
    costs = np.array([d.cost_per_hour(tariff) for d in devices], dtype=float)

    # Bangun A dan b untuk n perangkat x 2 kendala batas + 1 kendala kipas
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

    # Kendala target kipas: -x_fan <= -H_fan
    row_fan = np.zeros(n)
    row_fan[fan_device_index] = -1.0
    rows_A.append(row_fan)
    rows_b.append(-fan_target)
    c_names.append(f"target_kipas")
    senses.append("<=")

    A = np.array(rows_A, dtype=float)
    b = np.array(rows_b, dtype=float)
    m = A.shape[0]

    var_names = [d.name for d in devices]

    # Turunkan model Dual
    # Primal: min c^T x  s.t. Ax <= b, x >= 0
    # Dual  : max b^T y  s.t. A^T y <= c, y >= 0  (karena primal minimisasi dengan <=)
    # Karena semua kendala primal bertipe <=, variabel dual y_i >= 0.
    dual_c = b.copy()           # koefisien fungsi tujuan dual: max b^T y
    dual_A = A.T.copy()         # (n x m)
    dual_b = costs.copy()       # RHS dual: A^T y <= c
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

    # Tableau berukuran (m+1) x (n+m+1)
    T = np.zeros((m + 1, n + m + 1), dtype=float)

    # Baris kendala
    T[:m, :n] = model.A
    T[:m, n:n + m] = np.eye(m)
    T[:m, -1] = model.b

    # Baris objective: reduced cost = c_j - Z_j
    # Pada basis awal (slack basis), Z_j = 0, jadi reduced cost = c_j
    T[m, :n] = model.c

    basis = list(range(n, n + m))
    return T, basis
