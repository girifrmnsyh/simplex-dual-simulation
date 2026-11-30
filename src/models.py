"""
models.py
Dataclass definitions for devices, solver results, and iteration snapshots.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Optional
import numpy as np


@dataclass
class Device:
    """Represents a single electrical device."""
    name: str
    category: str
    power_watt: float          # Watt
    min_hours: float           # Jam minimum per hari
    max_hours: float           # Jam maksimum per hari

    def cost_per_hour(self, tariff: float) -> float:
        """Biaya pemakaian per jam (Rp)."""
        return (self.power_watt / 1000.0) * tariff


@dataclass
class IterationSnapshot:
    """Menyimpan satu snapshot tableau pada iterasi Dual Simplex."""
    iteration: int
    tableau: np.ndarray          # shape (m+1, n+m+1) termasuk baris objective
    basis: List[int]             # indeks kolom variabel yang ada di basis
    rhs: np.ndarray              # nilai RHS setiap baris
    reduced_costs: np.ndarray    # Cj - Zj (atau Zj - Cj sesuai konvensi)
    ratios: Optional[np.ndarray] # rasio saat memilih entering variable
    pivot_row: Optional[int]     # indeks baris pivot (None jika optimal/infeasible)
    pivot_col: Optional[int]     # indeks kolom pivot (None jika optimal/infeasible)
    leaving_var: Optional[str]   # nama variabel yang keluar dari basis
    entering_var: Optional[str]  # nama variabel yang masuk ke basis
    explanation: str             # penjelasan singkat iterasi ini


@dataclass
class SolverResult:
    """Hasil akhir solver Dual Simplex."""
    status: str                            # 'Optimal', 'Infeasible', dll.
    objective_value: Optional[float]       # nilai Z* (None jika tidak optimal)
    x_values: Optional[np.ndarray]        # nilai variabel keputusan
    iterations: List[IterationSnapshot] = field(default_factory=list)
    num_iterations: int = 0
    variable_names: List[str] = field(default_factory=list)
    constraint_names: List[str] = field(default_factory=list)
    shadow_prices: Optional[np.ndarray] = None   # dual variables / shadow price
    dual_objective: Optional[float] = None


@dataclass
class PrimalDualModel:
    """Menyimpan formulasi Primal dan Dual yang sudah diturunkan."""
    # Primal
    n_vars: int
    n_constraints: int
    c: np.ndarray              # koefisien fungsi tujuan (1 x n)
    A: np.ndarray              # matriks kendala (m x n)
    b: np.ndarray              # RHS kendala (m,)
    var_names: List[str]
    constraint_names: List[str]
    constraint_senses: List[str]   # '<=' untuk setiap kendala dalam bentuk standar

    # Dual
    dual_c: np.ndarray         # koefisien fungsi tujuan dual (1 x m)
    dual_A: np.ndarray         # matriks kendala dual (n x m)
    dual_b: np.ndarray         # RHS dual (n,)
    dual_var_names: List[str]
    dual_constraint_names: List[str]
