# Optimasi Biaya Listrik Hunian — Dual Simplex

Aplikasi web berbasis **Streamlit** untuk meminimalkan biaya konsumsi listrik harian pada hunian skala mikro (kos/kontrakan) menggunakan algoritma **Dual Simplex**.

## Fitur Utama

- Parameter global: Tarif Listrik (Rp/kWh) dan Minimal Daya Listrik (kWh) Harian (default `1.00 kWh`)
- Data awal 5 perangkat: Kipas Angin (50W, 3-20 jam), Laptop (60W, 2-8 jam), Handphone (38W, 1-5 jam), Rice Cooker (120W, 0-3 jam), dan Panci Listrik (150W, 0-1 jam)
- Input perangkat elektronik yang fleksibel (tambah, ubah, hapus)
- Solver Dual Simplex kustom dengan perekaman riwayat setiap iterasi
- Tampilan 2 tab ringkas: **Ringkasan** dan **Proses** (satu slider iterasi menggerakkan Iterasi Tabel dan Iterasi Grafik RHS secara bersamaan)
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

## Dependensi

| Paket | Versi Minimum |
|---|---|
| streamlit | 1.35.0 |
| numpy | 1.26.0 |
| pandas | 2.1.0 |
| plotly | 5.20.0 |
