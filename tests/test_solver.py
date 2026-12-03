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
from src.solver import run_dual_simplex, run_dual_lp_simplex
from src.dual import verify_strong_duality
from src.validation import validate_devices, validate_min_energy
from src.formatters import format_number, format_rupiah


def make_default_devices():
    return [
        Device("Rice Cooker",    100, 4),
        Device("Charger Laptop", 65,  5),
        Device("Kipas Angin",    45,  8),
    ]


TARIFF = 1352.0


# ── Test 1: Model dengan solusi optimal (default 1.47 kWh) ───────────────────
def test_optimal_solution():
    devices = make_default_devices()
    model = build_primal_model(devices, TARIFF, 1.47)
    result = run_dual_simplex(model)
    assert result.status == "Optimal"
    assert result.objective_value is not None
    assert abs(result.objective_value - 1.47 * TARIFF) < 1e-4

    total_kwh = 0.0
    for i, dev in enumerate(devices):
        xi = result.x_values[i]
        assert xi >= dev.min_hours - 1e-6, f"x_{i} < min: {xi} < {dev.min_hours}"
        total_kwh += (dev.power_watt / 1000.0) * xi
    assert total_kwh >= 1.47 - 1e-6


# ── Test 2: Minimal daya = 0 kWh ─────────────────────────────────────────────
def test_min_energy_zero():
    devices = make_default_devices()
    model = build_primal_model(devices, TARIFF, 0.0)
    result = run_dual_simplex(model)
    assert result.status == "Optimal"
    expected_obj = sum(d.cost_per_hour(TARIFF) * d.min_hours for d in devices)
    assert abs(result.objective_value - expected_obj) < 1e-4


# ── Test 3: Minimal daya di bawah total energi minimum perangkat (non-binding)
def test_min_energy_below_base_load():
    devices = make_default_devices()
    model = build_primal_model(devices, TARIFF, 0.5)  # base load = 1.085 kWh
    result = run_dual_simplex(model)
    assert result.status == "Optimal"
    expected_obj = sum(d.cost_per_hour(TARIFF) * d.min_hours for d in devices)
    assert abs(result.objective_value - expected_obj) < 1e-4
    # Kendala min_daya_harian tidak aktif => shadow price = 0
    assert abs(result.shadow_prices[-1]) < 1e-6


# ── Test 4: Semua perangkat min_hours = 0 (kendala non-negativitas murni) ────
def test_all_zero_min_hours():
    devices = [
        Device("Perangkat A", 100, 0),
        Device("Perangkat B", 50,  0),
    ]
    model = build_primal_model(devices, TARIFF, 0.5)
    assert model.n_constraints == 1
    result = run_dual_simplex(model)
    assert result.status == "Optimal"
    assert abs(result.objective_value - 0.5 * TARIFF) < 1e-4
    sd = verify_strong_duality(result)
    assert sd["verified"]


# ── Test 5: Jam min negatif → validasi harus menolak ─────────────────────────
def test_negative_min_hours_validation():
    df = pd.DataFrame([{
        "Nama Perangkat": "Kipas Angin",
        "Daya (Watt)": 45,
        "Min Jam/Hari": -2,
    }])
    ok, errors = validate_devices(df)
    assert not ok
    assert any("negatif" in e.lower() for e in errors)


# ── Test 6: Minimal daya negatif → validasi harus menolak ────────────────────
def test_negative_min_energy_validation():
    ok, errors = validate_min_energy(-1.0)
    assert not ok
    assert len(errors) > 0


# ── Test 7: Model dengan RHS negatif di tableau awal ─────────────────────────
def test_negative_rhs_initial():
    devices = make_default_devices()
    model = build_primal_model(devices, TARIFF, 1.47)
    T, _ = build_initial_tableau(model)
    rhs = T[:model.n_constraints, -1]
    assert np.any(rhs < 0), "Harus ada RHS negatif di tableau awal"
    result = run_dual_simplex(model)
    assert result.status == "Optimal"


# ── Test 8: Kasus degenerasi / rasio pivot sama ──────────────────────────────
def test_degenerate_case():
    devices = [
        Device("Perangkat A", 50, 5),
        Device("Perangkat B", 50, 5),
    ]
    model = build_primal_model(devices, TARIFF, 0.8)
    result = run_dual_simplex(model)
    assert result.status == "Optimal"
    sd = verify_strong_duality(result)
    assert sd["verified"]


# ── Test 9: Verifikasi Strong Duality di berbagai skenario ───────────────────
def test_strong_duality():
    devices = make_default_devices()
    for target_kwh in [0.0, 0.5, 1.085, 1.47, 3.0]:
        model = build_primal_model(devices, TARIFF, target_kwh)
        result = run_dual_simplex(model)
        assert result.status == "Optimal", f"Gagal optimal pada target {target_kwh} kWh"
        sd = verify_strong_duality(result)
        assert sd["verified"], f"Strong Duality gagal pada {target_kwh} kWh: {sd['note']}"
        assert sd["gap"] < 1e-6


# ── Test 10: Verifikasi format angka konsisten ───────────────────────────────
def test_formatters():
    assert format_rupiah(1352.0) == "Rp 1,352"
    assert format_rupiah(1987.44) == "Rp 1,987"
    assert format_number(18.0) == "18"
    assert format_number(-0.0000001) == "0"
    assert format_number(1.4700) == "1.47"
    assert format_number(3.111111) == "3.1111"


# ── Test 11: Solver LP Dual (Simplex Maksimasi) konsisten dengan Primal ───────
def test_dual_lp_simplex_consistency():
    devices = make_default_devices()
    for target_kwh in [0.0, 0.5, 1.47, 3.0]:
        model = build_primal_model(devices, TARIFF, target_kwh)
        primal_res = run_dual_simplex(model)
        dual_res = run_dual_lp_simplex(model)
        assert primal_res.status == "Optimal"
        assert dual_res.status == "Optimal"
        assert abs(primal_res.objective_value - dual_res.objective_value) < 1e-6
        # Nilai optimal variabel dual harus cocok dengan shadow price primal
        assert np.allclose(dual_res.x_values, primal_res.shadow_prices, atol=1e-6)


if __name__ == "__main__":
    tests = [
        test_optimal_solution,
        test_min_energy_zero,
        test_min_energy_below_base_load,
        test_all_zero_min_hours,
        test_negative_min_hours_validation,
        test_negative_min_energy_validation,
        test_negative_rhs_initial,
        test_degenerate_case,
        test_strong_duality,
        test_formatters,
        test_dual_lp_simplex_consistency,
    ]
    for t in tests:
        try:
            t()
            print(f"  PASS  {t.__name__}")
        except AssertionError as e:
            print(f"  FAIL  {t.__name__}: {e}")
        except Exception as e:
            print(f"  ERROR {t.__name__}: {e}")
