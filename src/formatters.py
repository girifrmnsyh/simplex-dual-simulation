"""
formatters.py
Helper pemformatan angka agar konsisten di seluruh UI.
- Angka Rupiah: dibulatkan tanpa desimal.
- Angka non-Rupiah: bulat jika tidak ada desimal, atau maksimal 4 angka di belakang koma.
"""
from __future__ import annotations


def format_rupiah(val: float, with_prefix: bool = True) -> str:
    """Format nilai Rupiah sebagai bilangan bulat tanpa angka di belakang koma."""
    rounded = int(round(float(val)))
    formatted = f"{rounded:,}"
    return f"Rp {formatted}" if with_prefix else formatted


def format_number(val: float, max_decimals: int = 4) -> str:
    """
    Format angka non-Rupiah:
    - Bulat jika tidak ada angka di belakang koma (setelah pembulatan ke max_decimals).
    - Maksimal `max_decimals` angka di belakang koma tanpa trailing zero.
    """
    rounded = round(float(val), max_decimals)
    if abs(rounded) < 10 ** (-max_decimals - 1):
        return "0"
    s = f"{rounded:.{max_decimals}f}".rstrip("0").rstrip(".")
    return "0" if s in ("", "-0", "-") else s
