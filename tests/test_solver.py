"""
test_solver.py
Unit test untuk Dual Simplex solver pada berbagai test case.
Jalankan dengan: python -m pytest tests/ -v
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd
from src.models import Device
from src.formulation import build_primal_model, build_initial_tableau
from src.solver import run_dual_simplex
from src.dual import verify_strong_duality
from src.validation import validate_devices, validate_min_energy
from src.formatters import format_number, format_rupiah


def make_default_devices():
    return [
        Device("Kipas Angin",   50,  3, 20),
        Device("Laptop",        60,  2, 8),
        Device("Handphone",     38,  1, 5),
        Device("Rice Cooker",   120, 0, 3),
        Device("Panci Listrik", 150, 0, 1),
    ]


TARIFF = 1445.0


# ── Test 1: Model dengan solusi optimal (default 1.0 kWh) ────────────────────
def test_optimal_solution():
    devices = make_default_devices()
    model = build_primal_model(devices, TARIFF, 1.0)
    result = run_dual_simplex(model)
    assert result.status == "Optimal"
    assert result.objective_value is not None
    assert abs(result.objective_value - 1.0 * TARIFF) < 1e-4

    total_kwh = 0.0
    for i, dev in enumerate(devices):
        xi = result.x_values[i]
        assert xi >= dev.min_hours - 1e-6, f"x_{i} < min: {xi} < {dev.min_hours}"
        assert xi <= dev.max_hours + 1e-6, f"x_{i} > max: {xi} > {dev.max_hours}"
        total_kwh += (dev.power_watt / 1000.0) * xi
    assert total_kwh >= 1.0 - 1e-6


# ── Test 2: Minimal daya = 0 kWh ─────────────────────────────────────────────
def test_min_energy_zero():
    devices = make_default_devices()
    model = build_primal_model(devices, TARIFF, 0.0)
    result = run_dual_simplex(model)
    assert result.status == "Optimal"
    expected_obj = sum(d.cost_per_hour(TARIFF) * d.min_hours for d in devices)
    assert abs(result.objective_value - expected_obj) < 1e-4


# ── Test 3: Minimal daya = kapasitas maksimum semua perangkat (2.18 kWh) ─────
def test_min_energy_at_max_capacity():
    devices = make_default_devices()
    max_kwh = sum((d.power_watt / 1000.0) * d.max_hours for d in devices)  # 2.18 kWh
    model = build_primal_model(devices, TARIFF, max_kwh)
    result = run_dual_simplex(model)
    assert result.status == "Optimal"
    for i, dev in enumerate(devices):
        assert abs(result.x_values[i] - dev.max_hours) < 1e-4


# ── Test 4: Minimal daya melebihi kapasitas maksimum → Infeasible ────────────
def test_min_energy_exceeds_max_capacity():
    devices = make_default_devices()
    model = build_primal_model(devices, TARIFF, 3.0)  # max hanya 2.18 kWh
    result = run_dual_simplex(model)
    assert result.status == "Infeasible"


# ── Test 5: Jam min > jam max → validasi harus menolak ───────────────────────
def test_min_greater_than_max_validation():
    df = pd.DataFrame([{
        "Nama Perangkat": "Kipas Angin",
        "Daya (Watt)": 50,
        "Min Jam/Hari": 15,
        "Maks Jam/Hari": 10,
    }])
    ok, errors = validate_devices(df)
    assert not ok
    assert any("maksimum" in e.lower() or "minimum" in e.lower() for e in errors)


# ── Test 6: Minimal daya negatif → validasi harus menolak ────────────────────
def test_negative_min_energy_validation():
    ok, errors = validate_min_energy(-1.0)
    assert not ok
    assert len(errors) > 0


# ── Test 7: Model dengan RHS negatif di tableau awal ─────────────────────────
def test_negative_rhs_initial():
    devices = make_default_devices()
    model = build_primal_model(devices, TARIFF, 1.0)
    T, _ = build_initial_tableau(model)
    rhs = T[:model.n_constraints, -1]
    assert np.any(rhs < 0), "Harus ada RHS negatif di tableau awal"
    result = run_dual_simplex(model)
    assert result.status == "Optimal"


# ── Test 8: Model infeasible (konflik kendala secara eksplisit) ───────────────
def test_infeasible_explicit():
    devices = [Device("Kipas Angin", 50, 20, 18)]  # min > max!
    model = build_primal_model(devices, TARIFF, 0.0)
    result = run_dual_simplex(model)
    assert result.status == "Infeasible"


# ── Test 9: Kasus degenerasi / rasio pivot sama ──────────────────────────────
def test_degenerate_case():
    devices = [
        Device("Perangkat A", 50, 5, 10),
        Device("Perangkat B", 50, 5, 10),
    ]
    model = build_primal_model(devices, TARIFF, 0.8)
    result = run_dual_simplex(model)
    assert result.status == "Optimal"
    sd = verify_strong_duality(result)
    assert sd["verified"]


# ── Test 10: Verifikasi Strong Duality di berbagai skenario ──────────────────
def test_strong_duality():
    devices = make_default_devices()
    for target_kwh in [0.0, 0.308, 1.0, 2.18]:
        model = build_primal_model(devices, TARIFF, target_kwh)
        result = run_dual_simplex(model)
        assert result.status == "Optimal", f"Gagal optimal pada target {target_kwh} kWh"
        sd = verify_strong_duality(result)
        assert sd["verified"], f"Strong Duality gagal pada {target_kwh} kWh: {sd['note']}"
        assert sd["gap"] < 1e-6


# ── Test 11: Verifikasi format angka konsisten ───────────────────────────────
def test_formatters():
    assert format_rupiah(1444.7) == "Rp 1,445"
    assert format_rupiah(43350.0) == "Rp 43,350"
    assert format_number(18.0) == "18"
    assert format_number(-0.0000001) == "0"
    assert format_number(1.5000) == "1.5"
    assert format_number(3.111111) == "3.1111"


if __name__ == "__main__":
    tests = [
        test_optimal_solution,
        test_min_energy_zero,
        test_min_energy_at_max_capacity,
        test_min_energy_exceeds_max_capacity,
        test_min_greater_than_max_validation,
        test_negative_min_energy_validation,
        test_negative_rhs_initial,
        test_infeasible_explicit,
        test_degenerate_case,
        test_strong_duality,
        test_formatters,
    ]
    for t in tests:
        try:
            t()
            print(f"  PASS  {t.__name__}")
        except AssertionError as e:
            print(f"  FAIL  {t.__name__}: {e}")
        except Exception as e:
            print(f"  ERROR {t.__name__}: {e}")
