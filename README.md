# Optimasi Biaya Listrik Hunian — Dual Simplex

Aplikasi web berbasis **Streamlit** untuk meminimalkan biaya konsumsi listrik harian pada hunian skala mikro (kos/kontrakan) menggunakan algoritma **Dual Simplex**.

## Fitur Utama

- Parameter global: Tarif Listrik (Rp/kWh) dan Minimal Daya Listrik (kWh) Harian (default `2.00 kWh`)
- Input perangkat elektronik yang fleksibel (tambah, ubah, hapus)
- Solver Dual Simplex kustom dengan perekaman riwayat setiap iterasi
- Visualisasi tableau interaktif dengan highlight pivot (baris, kolom, elemen)
- Grafik RHS per iterasi untuk memantau kelayakan primal
- Formulasi Primal dan Dual lengkap (`min c^T x, A x <= b` dan `max -b^T y, -A^T y <= c`)
- Shadow price setiap kendala dan verifikasi Strong Duality dengan toleransi numerik
- Desain adaptif tema browser & Streamlit (aman di mode terang maupun gelap)

## Cara Menjalankan Lokal

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy ke Streamlit Cloud

1. Push repo ke GitHub.
2. Buka [share.streamlit.io](https://share.streamlit.io).
3. Hubungkan repo -> pilih `app.py` -> klik **Deploy**.

`.streamlit/config.toml` dan `requirements.txt` sudah tersedia untuk konfigurasi tema dan dependensi.

## Struktur Direktori

```text
simplex-dual-simulation/
├── .streamlit/
│   └── config.toml         # Konfigurasi tema Streamlit
├── app.py                  # Entry point Streamlit
├── requirements.txt
├── README.md
├── src/
│   ├── models.py           # Dataclass: Device, IterationSnapshot, SolverResult
│   ├── validation.py       # Validasi input
│   ├── formulation.py      # Bangun model Primal-Dual dan tableau awal
│   ├── solver.py           # Implementasi Dual Simplex
│   └── dual.py             # Strong Duality dan shadow price
├── components/
│   ├── input_form.py       # Sidebar input
│   ├── tableau_view.py     # Tampilan tableau interaktif
│   └── charts.py           # Grafik RHS dan biaya
└── tests/
    └── test_solver.py      # Unit test
```

## Konvensi Dual Simplex & Dualitas

| Aspek | Konvensi |
|---|---|
| Model Primal | Minimisasi `Z = c^T x`, kendala batas `-x_i <= -L_i`, `x_i <= U_i`, dan kendala energi `-sum((P_i/1000) x_i) <= -E_min` |
| Model Dual | Maksimasi `W = -b^T y`, kendala `-A^T y <= c`, `y >= 0` |
| Baris objective | Reduced cost = `Cj - Zj` |
| Dual-feasible awal | Semua reduced cost `>= 0` |
| Leaving variable | Baris RHS paling negatif |
| Entering variable | Minimum rasio `rc_j / |a_rj|` untuk `a_rj < 0` |
| Tie-breaking | Indeks baris/kolom terkecil |
| Toleransi feasibility | `1e-9` |
| Toleransi duality | `1e-6` |

## Dependensi

| Paket | Versi Minimum |
|---|---|
| streamlit | 1.35.0 |
| numpy | 1.26.0 |
| pandas | 2.1.0 |
| plotly | 5.20.0 |
