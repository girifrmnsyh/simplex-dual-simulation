"""
test_solver.py
Unit test untuk Dual Simplex solver pada berbagai test case.
Jalankan dengan: python -m pytest tests/ -v
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pytest
from src.models import Device
from src.formulation import build_primal_model
from src.solver import run_dual_simplex
from src.dual import verify_strong_duality


def make_default_devices():
    return [
        Device("Kipas Angin",           "Pendingin",      50,  0,  18),
        Device("Laptop dan Monitor",    "Produktivitas",  90,  6,  16),
        Device("Rice Cooker Mode Warm", "Dapur",          70,  4,  12),
    ]


TARIFF = 1444.70
FAN_IDX = 0


# ── Test 1: Model dengan solusi optimal ──────────────────────────────────────
def test_optimal_solution():
    devices = make_default_devices()
    model = build_primal_model(devices, TARIFF, 12.0, FAN_IDX)
    result = run_dual_simplex(model)
    assert result.status == "Optimal"
    assert result.objective_value is not None
    assert result.objective_value >= 0
    # Solusi harus memenuhi batas
    for i, dev in enumerate(devices):
        xi = result.x_values[i]
        assert xi >= dev.min_hours - 1e-6, f"x_{i} < min: {xi} < {dev.min_hours}"
        assert xi <= dev.max_hours + 1e-6, f"x_{i} > max: {xi} > {dev.max_hours}"


# ── Test 2: Target kipas = 0 ─────────────────────────────────────────────────
def test_fan_target_zero():
    devices = make_default_devices()
    model = build_primal_model(devices, TARIFF, 0.0, FAN_IDX)
    result = run_dual_simplex(model)
    assert result.status == "Optimal"
    # Kipas boleh di batas bawah (min 0 jam)
    assert result.x_values[FAN_IDX] >= -1e-6


# ── Test 3: Target kipas = batas maksimum kipas ───────────────────────────────
def test_fan_target_at_max():
    devices = make_default_devices()
    fan_max = devices[FAN_IDX].max_hours  # 18
    model = build_primal_model(devices, TARIFF, fan_max, FAN_IDX)
    result = run_dual_simplex(model)
    assert result.status == "Optimal"
    assert abs(result.x_values[FAN_IDX] - fan_max) < 1e-4


# ── Test 4: Target kipas melebihi batas maksimum → infeasible ────────────────
def test_fan_target_exceeds_max():
    devices = make_default_devices()
    fan_max = devices[FAN_IDX].max_hours  # 18
    # target 20 jam, tapi max hanya 18 → infeasible
    model = build_primal_model(devices, TARIFF, 20.0, FAN_IDX)
    result = run_dual_simplex(model)
    assert result.status == "Infeasible"


# ── Test 5: Jam min > jam max → validasi harus menolak (cek dari validation.py)
def test_min_greater_than_max_validation():
    import pandas as pd
    from src.validation import validate_devices
    df = pd.DataFrame([{
        "Nama Perangkat": "Kipas Angin",
        "Kategori": "Pendingin",
        "Daya (Watt)": 50,
        "Min Jam/Hari": 15,
        "Maks Jam/Hari": 10,  # min > max
    }])
    ok, errors = validate_devices(df)
    assert not ok
    assert any("maksimum" in e.lower() or "minimum" in e.lower() for e in errors)


# ── Test 6: Model dengan RHS negatif di tableau awal (terpenuhi secara alami) ─
def test_negative_rhs_initial():
    # Jika min_hours > 0, baris lb menghasilkan RHS = -min_hours < 0
    devices = make_default_devices()
    model = build_primal_model(devices, TARIFF, 12.0, FAN_IDX)
    from src.formulation import build_initial_tableau
    T, basis = build_initial_tableau(model)
    # Periksa ada RHS negatif di awal
    rhs = T[:model.n_constraints, -1]
    assert np.any(rhs < 0), "Harus ada RHS negatif di tableau awal untuk kasus ini"
    # Solver tetap harus optimal
    result = run_dual_simplex(model)
    assert result.status == "Optimal"


# ── Test 7: Model infeasible (konflik kendala secara eksplisit) ───────────────
def test_infeasible_explicit():
    # Perangkat dengan min > max akan membuat infeasible setelah masuk solver
    # Karena kita bypass validation, langsung bangun model dengan min > max
    devices = [Device("Kipas Angin", "Pendingin", 50, 20, 18)]  # min > max!
    model = build_primal_model(devices, TARIFF, 0.0, 0)
    result = run_dual_simplex(model)
    assert result.status == "Infeasible"


# ── Test 8: Degenerasi (rasio pivot sama) ─────────────────────────────────────
def test_degenerate_case():
    # Buat dua perangkat identik agar rasio tie-breaking aktif
    devices = [
        Device("Kipas A", "Pendingin", 50, 5, 10),
        Device("Kipas B", "Pendingin", 50, 5, 10),
    ]
    model = build_primal_model(devices, TARIFF, 5.0, 0)
    result = run_dual_simplex(model)
    assert result.status in ("Optimal", "Infeasible")


# ── Test 10: Verifikasi Strong Duality ───────────────────────────────────────
def test_strong_duality():
    devices = make_default_devices()
    model = build_primal_model(devices, TARIFF, 12.0, FAN_IDX)
    result = run_dual_simplex(model)
    assert result.status == "Optimal"
    sd = verify_strong_duality(result)
    assert sd["verified"], f"Strong Duality gagal: {sd['note']}"
    assert sd["gap"] < 1e-6


if __name__ == "__main__":
    # Jalankan test secara manual
    tests = [
        test_optimal_solution,
        test_fan_target_zero,
        test_fan_target_at_max,
        test_fan_target_exceeds_max,
        test_min_greater_than_max_validation,
        test_negative_rhs_initial,
        test_infeasible_explicit,
        test_degenerate_case,
        test_strong_duality,
    ]
    for t in tests:
        try:
            t()
            print(f"  PASS  {t.__name__}")
        except AssertionError as e:
            print(f"  FAIL  {t.__name__}: {e}")
        except Exception as e:
            print(f"  ERROR {t.__name__}: {e}")
