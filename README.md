# Optimasi Biaya Listrik Hunian — Dual Simplex

Aplikasi web berbasis **Streamlit** untuk meminimalkan biaya konsumsi listrik harian pada hunian skala mikro (kos/kontrakan) menggunakan algoritma **Dual Simplex**.

## Fitur Utama

- Parameter global: Tarif Listrik (default `Rp 1,352/kWh`) dan Minimal Daya Listrik Harian (default `1.47 kWh`)
- Data awal 3 perangkat: Rice Cooker (`100W`, `>= 4 jam`), Charger Laptop (`65W`, `>= 5 jam`), dan Kipas Angin (`45W`, `>= 8 jam`)
- Input perangkat elektronik yang fleksibel (tambah, ubah, hapus) tanpa batas maksimum 24 jam, dengan syarat non-negativitas `x_i >= 0`
- Solver Dual Simplex kustom (Primal) dan Simplex Maksimasi (Dual) dengan perekaman riwayat setiap iterasi
- Tombol pengalih langsung antara **Section Primal** dan **Section Dual**, masing-masing memiliki tab **Ringkasan** dan **Proses** (model matematika LaTeX + satu slider untuk Iterasi Tabel dan Iterasi Grafik RHS)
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
│   ├── dual.py             # Strong Duality dan shadow price
│   └── formatters.py       # Helper format Rupiah & angka konsisten
├── components/
│   ├── input_form.py       # Sidebar input
│   ├── tableau_view.py     # Tampilan tableau interaktif
│   └── charts.py           # Grafik RHS, biaya, dan distribusi waktu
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
