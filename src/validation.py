"""
validation.py
Fungsi validasi input perangkat dan parameter global.
"""
from __future__ import annotations
from typing import List, Tuple
import pandas as pd


ValidationResult = Tuple[bool, List[str]]


def validate_tariff(tariff: float) -> ValidationResult:
    errors = []
    if tariff < 0:
        errors.append("Tarif listrik tidak boleh negatif.")
    return len(errors) == 0, errors


def validate_min_energy(min_energy_kwh: float) -> ValidationResult:
    errors = []
    if min_energy_kwh < 0:
        errors.append("Minimal daya listrik harian (kWh) tidak boleh negatif.")
    return len(errors) == 0, errors


def validate_devices(df: pd.DataFrame) -> ValidationResult:
    """
    Validasi seluruh baris tabel perangkat.
    Mengembalikan (is_valid, list_of_error_messages).
    """
    errors: List[str] = []

    if df.empty:
        errors.append("Tabel perangkat tidak boleh kosong.")
        return False, errors

    for idx, row in df.iterrows():
        prefix = f"Perangkat '{row['Nama Perangkat']}' (baris {idx + 1})"

        name = str(row["Nama Perangkat"]).strip()
        if not name:
            errors.append(f"Baris {idx + 1}: Nama perangkat tidak boleh kosong.")

        try:
            power = float(row["Daya (Watt)"])
            if power <= 0:
                errors.append(f"{prefix}: Daya harus lebih besar dari 0.")
        except (ValueError, TypeError):
            errors.append(f"{prefix}: Daya harus berupa angka.")
            continue

        try:
            min_h = float(row["Min Jam/Hari"])
            if min_h < 0:
                errors.append(f"{prefix}: Jam minimum tidak boleh negatif.")
        except (ValueError, TypeError):
            errors.append(f"{prefix}: Jam minimum harus berupa angka.")
            min_h = None

        try:
            max_h = float(row["Maks Jam/Hari"])
            if max_h > 24:
                errors.append(f"{prefix}: Jam maksimum tidak boleh melebihi 24 jam/hari.")
        except (ValueError, TypeError):
            errors.append(f"{prefix}: Jam maksimum harus berupa angka.")
            max_h = None

        if min_h is not None and max_h is not None:
            if max_h < min_h:
                errors.append(
                    f"{prefix}: Jam maksimum ({max_h}) harus lebih besar atau sama dengan "
                    f"jam minimum ({min_h})."
                )

    # Cek duplikasi nama
    names = [str(r["Nama Perangkat"]).strip() for _, r in df.iterrows() if str(r["Nama Perangkat"]).strip()]
    if len(names) != len(set(names)):
        errors.append("Nama perangkat tidak boleh duplikat.")

    return len(errors) == 0, errors


def validate_all(
    df: pd.DataFrame,
    tariff: float,
    min_energy_kwh: float,
) -> ValidationResult:
    """Gabungan semua validasi input."""
    all_errors: List[str] = []

    _, e1 = validate_tariff(tariff)
    all_errors.extend(e1)

    _, e2 = validate_min_energy(min_energy_kwh)
    all_errors.extend(e2)

    _, e3 = validate_devices(df)
    all_errors.extend(e3)

    return len(all_errors) == 0, all_errors
