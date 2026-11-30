# Optimasi Biaya Listrik Hunian — Dual Simplex

Aplikasi web berbasis **Streamlit** untuk meminimalkan biaya konsumsi listrik harian pada hunian skala mikro (kos/kontrakan) menggunakan algoritma **Dual Simplex**.

## Fitur Utama

- Input perangkat elektronik yang fleksibel (tambah, ubah, hapus)
- Solver Dual Simplex kustom dengan perekaman riwayat setiap iterasi
- Visualisasi tableau interaktif dengan highlight pivot (baris, kolom, elemen)
- Grafik RHS per iterasi untuk memantau kelayakan primal
- Formulasi Primal dan Dual lengkap
- Shadow price setiap kendala
- Verifikasi Strong Duality dengan toleransi numerik

## Cara Menjalankan Lokal

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy ke Streamlit Cloud

1. Push repo ke GitHub.
2. Buka [share.streamlit.io](https://share.streamlit.io).
3. Hubungkan repo → pilih `app.py` → klik **Deploy**.

Tidak diperlukan konfigurasi tambahan. `requirements.txt` sudah mencakup semua dependensi.

## Struktur Direktori

```
simplex-dual-simulation/
├── app.py                  # Entry point Streamlit
├── requirements.txt
├── README.md
├── src/
│   ├── models.py           # Dataclass: Device, IterationSnapshot, SolverResult
│   ├── validation.py       # Validasi input
│   ├── formulation.py      # Bangun model Primal dan tableau awal
│   ├── solver.py           # Implementasi Dual Simplex
│   └── dual.py             # Strong Duality dan shadow price
├── components/
│   ├── input_form.py       # Sidebar input
│   ├── tableau_view.py     # Tampilan tableau interaktif
│   └── charts.py           # Grafik RHS dan biaya
└── tests/
    └── test_solver.py      # Unit test 10 test case
```

## Konvensi Dual Simplex

| Aspek | Konvensi |
|---|---|
| Bentuk model | Minimisasi, semua kendala kurang dari atau sama dengan |
| Baris objective | Reduced cost = Cj minus Zj |
| Dual-feasible awal | Semua reduced cost >= 0 |
| Leaving variable | Baris RHS paling negatif |
| Entering variable | Minimum rasio rc_j dibagi abs(a_rj) untuk a_rj < 0 |
| Tie-breaking | Indeks baris/kolom terkecil |
| Toleransi feasibility | 1e-9 |
| Toleransi duality | 1e-6 |

## Dependensi

| Paket | Versi Minimum |
|---|---|
| streamlit | 1.35.0 |
| numpy | 1.26.0 |
| pandas | 2.1.0 |
| plotly | 5.20.0 |
