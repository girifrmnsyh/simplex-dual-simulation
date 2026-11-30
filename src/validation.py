"""
validation.py
Fungsi validasi input perangkat dan parameter global.
"""
from __future__ import annotations
from typing import List, Tuple, Optional
import pandas as pd


ValidationResult = Tuple[bool, List[str]]


def validate_tariff(tariff: float) -> ValidationResult:
    errors = []
    if tariff < 0:
        errors.append("Tarif listrik tidak boleh negatif.")
    return len(errors) == 0, errors


def validate_fan_target(target_hours: float, fan_max: Optional[float]) -> ValidationResult:
    errors = []
    if target_hours < 0 or target_hours > 24:
        errors.append("Target pemakaian kipas angin harus berada dalam rentang 0 sampai 24 jam/hari.")
    if fan_max is not None and target_hours > fan_max:
        errors.append(
            f"Target pemakaian kipas angin ({target_hours} jam) melebihi batas maksimum "
            f"kipas angin ({fan_max} jam). Naikkan batas maksimum atau turunkan target."
        )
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


def find_fan_row(df: pd.DataFrame) -> Optional[int]:
    """Mengembalikan indeks baris kipas angin (berdasarkan kategori 'Pendingin'), atau None."""
    fans = df[df["Kategori"].str.strip().str.lower() == "pendingin"]
    if fans.empty:
        return None
    return fans.index[0]


def validate_all(
    df: pd.DataFrame,
    tariff: float,
    fan_target: float,
) -> ValidationResult:
    """Gabungan semua validasi."""
    all_errors: List[str] = []

    ok1, e1 = validate_tariff(tariff)
    all_errors.extend(e1)

    ok2, e2 = validate_devices(df)
    all_errors.extend(e2)

    # Hanya validasi fan_target jika tabel valid
    fan_idx = find_fan_row(df) if ok2 else None
    fan_max = None
    if fan_idx is not None:
        try:
            fan_max = float(df.loc[fan_idx, "Maks Jam/Hari"])
        except Exception:
            pass

    if fan_idx is None and fan_target > 0:
        all_errors.append(
            "Tidak ada perangkat berkategori 'Pendingin' (kipas angin). "
            "Tambahkan kipas angin atau atur target kipas menjadi 0."
        )
    else:
        ok3, e3 = validate_fan_target(fan_target, fan_max)
        all_errors.extend(e3)

    return len(all_errors) == 0, all_errors
