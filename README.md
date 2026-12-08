# Prediksi debit Sungai James di Cartersville

Repositori ini berisi alur prakiraan debit harian untuk pos USGS 02035000 (Sungai James di Cartersville, Virginia) dengan horizon satu, dua, dan tiga hari. Model utamanya CNN-LSTM dengan ketidakpastian MC Dropout. Pembandingnya LSTM, CNN, LSTM temporal, dan ARIMA. Tensor input memakai delapan hari input, 17 pos dalam urutan jarak alir ke outlet, dan 13 kanal.

| Bagian | Tanggal target |
| --- | --- |
| Latih | 9 Januari 2000 sampai 1 Juli 2017 |
| Validasi | 2 Juli 2017 sampai 1 April 2021 |
| Uji | 2 April 2021 sampai 31 Desember 2024 |

## Struktur folder

    cnn-lstm-mcdropout-streamflow/
    ├── notebooks/            notebook 01–06
    ├── src/, scripts/        kode preprocessing, model, evaluasi, dan pengunduh
    ├── docs/references.md    indeks keputusan dan kutipan jurnal pendukungnya
    ├── figures/              gambar PNG
    ├── results/              tabel CSV dan JSON hasil pencarian, validasi, dan uji
    │   └── modeling_cache/   dibuat notebook 03 dan 05 (tidak disertakan, ±240 MB)
    ├── models/               bobot model, dibuat notebook 03 dan 05 (tidak disertakan, ±1,3 GB)
    └── data/
        ├── raw/              dibuat notebook 01 (±1,4 GB); hanya gagesii/attributes.csv disertakan
        └── processed/        tensor input, dibuat notebook 02 (±13 MB)

Folder yang tidak disertakan dibuat otomatis saat notebook dijalankan. Bobot model tidak dirilis terpisah.

## Persiapan

Gunakan Python 3.12.

    python3.12 -m venv .venv
    source .venv/bin/activate
    python -m pip install -r requirements.txt

Notebook 01 memerlukan akun NASA Earthdata untuk Daymet (ORNL DAAC) dan NLDAS-2 (GES DISC). Akun perlu memiliki akses ke kedua pusat data tersebut. Instal `curl` dan simpan kredensial untuk `urs.earthdata.nasa.gov` di `~/.netrc` dengan mode berkas 0600. Jika tersedia, `curl` juga memuat sesi dari `~/.urs_cookies`.

Pelatihan (notebook 03 dan 05) memakai TensorFlow dengan GPU. Untuk Linux dengan GPU NVIDIA, instal pustaka CUDA TensorFlow di lingkungan yang sama, lalu pastikan GPU terdeteksi:

    python -m pip install 'tensorflow[and-cuda]==2.20.0'
    python -c 'import tensorflow as tf; print(tf.config.list_physical_devices("GPU"))'

## Urutan menjalankan

Jalankan dari root repositori, berurutan dari 01 sampai 06. Notebook dapat dieksekusi dengan `jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 notebooks/<nama>.ipynb`. Sakelar notebook dapat diubah di sel pertama, atau lewat `papermill -p <SAKELAR> True`.

| Notebook | Hasil |
| --- | --- |
| `01_data_acquisition` | Data mentah di `data/raw/`: debit dan quality code NWIS, jaringan NLDI/NHDPlus, DEM 3DEP, hujan GHCN-Daily dan HPD, Daymet, gridMET, NLDAS-2 |
| `02_preprocessing` | Tensor `train_h1.npz` sampai `test_h3.npz` dan `metadata.json` di `data/processed/`, beserta gambar pemilihan data |
| `03_modeling_and_uncertainty` | Pencarian hiperparameter, pelatihan final 8 seed per model dan horizon, MC Dropout, serta evaluasi validasi di `results/` |
| `04_test_evaluation` | Evaluasi satu kali pada periode uji: tabel `results/test_*` dan gambar `figures/test_*` |
| `05_diagnostics` | Diagnostik hujan masa depan observasi pada periode validasi |
| `06_manuscript_figures` | Gambar naskah `figures/manuscript_fig*` |

### Notebook 01 dan 02

Notebook 01 menjalankan pengunduh di `scripts/` sesuai dependensi. Daftar kandidat membekukan lingkup studi: 23 pos debit dari penelusuran hulu NLDI dan 53 stasiun GHCN-Daily dari inventaris `PRCP` dalam 50 km dari batas DAS. Baris koordinat kandidat GHCN memakai format `ghcnd-stations.txt`.

- Berkas yang lolos pemeriksaan dipakai ulang, dan unduhan yang terputus dicoba kembali per berkas.
- Pemeriksaan berkas mencakup format, identitas sumber bila tersedia, dan kalender untuk seri dengan kalender lengkap.
- Bila sudah ada salinan lokal dari sumber yang sama, `STREAMFLOW_RAW_SEED` dapat menunjuk ke direktori arsip mentah tersebut.

Notebook 02 menyimpan tensor dalam `data/processed/`. Setiap NPZ berisi `X`, `y`, tanggal target, tanggal input, urutan pos, dan nama kanal.

- Hujan berasal dari 41 stasiun GHCN-Daily dengan cakupan latih minimal 95% (33 bacaan pagi dan 8 hari yang sama). Nilainya diinterpolasi IDW ke tiap pos, lalu ditransformasi log10(√P + 0,1) sebelum standardisasi.
- Semua kanal distandardisasi dengan rerata dan simpangan baku latih, termasuk kanal debit dan target. Parameter untuk mengembalikan target ke m³/s ada di `metadata.json`, pada pos 02035000.
- Histori input boleh melintasi batas pembagian selama semua hari input mendahului hari target.

### Notebook 03: pemodelan dan validasi

Sakelar `RUN_SEARCH` menjalankan pencarian hiperparameter, dan `RUN_FINAL` menjalankan pelatihan final. Keduanya bawaan `False`. Dengan nilai bawaan, tabel dan gambar dibangun dari hasil tersimpan di `results/`, `results/modeling_cache/`, dan `models/`.

Karena bobot dan cache tidak disertakan, menjalankan notebook 03–05 dari nol memerlukan pelatihan ulang dengan GPU. Konfigurasi terpilih sudah tersimpan di `results/selected_configurations.json`, sehingga pencarian tidak perlu diulang:

    papermill notebooks/03_modeling_and_uncertainty.ipynb results/final_run.ipynb -p RUN_SEARCH False -p RUN_FINAL True
    papermill notebooks/05_diagnostics.ipynb results/diagnostic_run.ipynb -p RUN_DIAGNOSTIC True

Hasil latih ulang dapat berbeda sedikit dari angka di `results/`, karena operasi GPU tidak sepenuhnya deterministik. `results/modeling_cache/` menyimpan hasil per run, sehingga pelatihan yang terputus dapat dilanjutkan.

### Notebook 04: evaluasi uji

Aturan evaluasi uji ditetapkan sebelum data uji dibuka: metrik, pasangan model dan uji signifikansi (bootstrap blok berpasangan 192 hari dengan koreksi Bonferroni), analisis tambahan, serta gambar. Semua aturan itu dijelaskan di notebook 03 dan 04.

- `RUN_TEST = False`: notebook berhenti di akhir sel pengaturan, sebelum tensor uji atau baris uji catatan debit outlet dibaca. Fungsi pembaca data uji juga menolak dijalankan.
- `RUN_TEST = True`: notebook mengevaluasi periode uji. Notebook tersimpan dengan nilai ini dan keluaran evaluasinya.
- `REUSE_FORECASTS = True` (bawaan): prakiraan dibaca dari `results/test_predictions.csv`, `test_medians.csv`, dan `test_noise_variance_check.csv`, dan hasil oklusi dari `results/test_occlusion_*.csv`. Dengan begitu notebook dapat dijalankan tanpa bobot model dan tanpa mengambil sampel MC lagi. Metrik, bootstrap, dan gambar tetap dihitung dari prakiraan tersebut.
- `REUSE_FORECASTS = False`: prakiraan dihitung ulang dengan 1.000 lintasan MC Dropout per seed dan oklusi. Pilihan ini memerlukan bobot di `models/`.

### Notebook 05 dan 06

Notebook 05 melatih model diagnostik dengan `RUN_DIAGNOSTIC = True` (24 run, GPU). Dengan nilai bawaan `False`, notebook membaca bobot dan keluaran tersimpan. Bila bobot itu belum ada, notebook berhenti dengan pesan, tanpa error.

Notebook 06 menyusun gambar naskah dari tabel `results/`, data notebook 01 dan 02, dan tabel keluaran notebook 05.

Notebook 04 (dengan `REUSE_FORECASTS = True`) dan 06 tidak memerlukan bobot model, tetapi memerlukan `data/` dari notebook 01 dan 02.

## Sumber dan ketentuan data

| Sumber | Penggunaan dan ketentuan |
| --- | --- |
| [USGS Water Services](https://waterservices.usgs.gov/), [NLDI](https://api.water.usgs.gov/nldi/), [NHDPlus](https://www.epa.gov/waterdata/nhdplus-national-hydrography-dataset-plus), [3DEP](https://www.usgs.gov/3d-elevation-program), [GAGES-II](https://data.usgs.gov/datacatalog/data/USGS%3A1d623649-ccb9-4238-8add-3174bc322fdf) | Debit, jaringan, batas DAS, elevasi, dan metadata. Produk pemerintah AS umumnya domain publik. Gunakan atribusi dan periksa ketentuan pada produk masing-masing. |
| [NOAA GHCN-Daily](https://www.ncei.noaa.gov/products/land-based-station/global-historical-climatology-network-daily) | Hujan titik. Cantumkan sumber NOAA dan ikuti ketentuan kontributor dalam metadata GHCN-Daily. |
| [Daymet V4 R1](https://doi.org/10.3334/ORNLDAAC/2129) dan [gridMET](https://www.climatologylab.org/gridmet.html) | Iklim rerata DAS dan pengisi hari kabisat. Gunakan ketentuan serta sitasi produk pada halaman penyedia. |
| [NASA NLDAS-2 Noah](https://www.earthdata.nasa.gov/data/catalog/ges-disc-nldas-noah0125-h-2.0) | Soil moisture rerata DAS pada awal hari lokal berikutnya, kedalaman 0–10 dan 0–100 cm. Data Earthdata tersedia berdasarkan kebijakan data terbuka NASA. Cantumkan sitasi produk dan GES DISC. |

Lima kanal statis mencakup luas, elevasi, lereng, hujan tahunan, dan indeks aliran dasar. Atribut tersebut dihitung dari poligon, DEM, Daymet, dan debit latih. GAGES-II dipakai untuk konteks pos dan sebagai pembanding indeks aliran dasar.
