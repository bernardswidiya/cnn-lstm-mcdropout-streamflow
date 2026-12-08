# Prediksi debit Sungai James di Cartersville

Alur ini menyiapkan masukan prediksi debit harian untuk pos USGS 02035000. Tensor menggunakan delapan hari masukan, 17 pos dalam urutan jarak alur ke outlet, dan 13 kanal. Target berjarak satu, dua, atau tiga hari dari hari masukan terakhir.

## Menjalankan

Gunakan Python 3.12. Akun NASA Earthdata perlu memiliki akses ke NASA GES DISC serta ORNL DAAC. Instal `curl` dan simpan kredensial Earthdata untuk `urs.earthdata.nasa.gov` di `~/.netrc` dengan mode berkas 0600. Jika tersedia, `curl` juga memuat sesi dari `~/.urs_cookies`.

    python3.12 -m venv .venv
    source .venv/bin/activate
    python -m pip install -r requirements.txt
    jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 notebooks/01_data_acquisition.ipynb
    jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 notebooks/02_preprocessing.ipynb

Notebook pertama menjalankan pengunduh sesuai dependensi. Daftar kandidat membekukan lingkup studi, dengan 23 pos debit dari penelusuran hulu NLDI dan 53 stasiun GHCN-Daily dari inventaris PRCP dalam 50 km dari batas DAS. Baris koordinat kandidat GHCN menggunakan format ghcnd-stations.txt. Pengunduh dapat dijalankan kembali dari root. Berkas yang lolos pemeriksaan dipakai ulang. Salinan kecil tabel karakteristik GAGES-II untuk pos studi disertakan bersama kode. Unduhan yang terputus dicoba kembali per berkas. Bila sudah ada salinan lokal dari sumber yang sama, STREAMFLOW_RAW_SEED dapat menunjuk ke direktori arsip mentah tersebut. Pemeriksaan berkas mencakup format, identitas sumber bila tersedia, dan kalender untuk seri dengan kalender lengkap.

Notebook kedua menyimpan train_h1.npz sampai test_h3.npz dan metadata.json dalam data/processed/. Setiap NPZ berisi X, y, tanggal target, tanggal masukan, urutan pos, dan nama kanal. Hujan berasal dari 41 stasiun GHCN-Daily dengan cakupan latih minimal 95% (33 bacaan pagi dan 8 hari yang sama), diinterpolasi IDW ke tiap pos, lalu ditransformasi log10(√P + 0,1) sebelum standardisasi. Semua kanal distandardisasi dengan rerata dan simpangan baku latih; kanal debit dan target memakai satuan baku. Parameter untuk mengembalikan target ke m³/s berada di metadata.json pada pos 02035000. Histori masukan boleh melintasi batas pembagian selama semua hari masukan mendahului hari target. Berkas PNG disimpan dalam figures/ pada 300 dpi.

| Bagian | Tanggal target |
| --- | --- |
| Latih | 9 Januari 2000 sampai 1 Juli 2017 |
| Validasi | 2 Juli 2017 sampai 1 April 2021 |
| Uji | 2 April 2021 sampai 31 Desember 2024 |

## Sumber dan ketentuan data

| Sumber | Penggunaan dan ketentuan |
| --- | --- |
| [USGS Water Services](https://waterservices.usgs.gov/), [NLDI](https://api.water.usgs.gov/nldi/), [NHDPlus](https://www.epa.gov/waterdata/nhdplus-national-hydrography-dataset-plus), [3DEP](https://www.usgs.gov/3d-elevation-program), [GAGES-II](https://data.usgs.gov/datacatalog/data/USGS%3A1d623649-ccb9-4238-8add-3174bc322fdf) | Debit, jaringan, batas DAS, elevasi, dan metadata. Produk pemerintah AS umumnya domain publik. Gunakan atribusi dan periksa ketentuan pada produk masing-masing. |
| [NOAA GHCN-Daily](https://www.ncei.noaa.gov/products/land-based-station/global-historical-climatology-network-daily) | Hujan titik. Cantumkan sumber NOAA dan ikuti ketentuan kontributor dalam metadata GHCN-Daily. |
| [Daymet V4 R1](https://doi.org/10.3334/ORNLDAAC/2129) dan [gridMET](https://www.climatologylab.org/gridmet.html) | Iklim rata-rata DAS dan pengisi hari kabisat. Gunakan ketentuan serta sitasi produk pada halaman penyedia. |
| [NASA NLDAS-2 Noah](https://www.earthdata.nasa.gov/data/catalog/ges-disc-nldas-noah0125-h-2.0) | Kelembapan tanah rata-rata DAS pada awal hari lokal berikutnya, kedalaman 0–10 dan 0–100 cm. Data Earthdata tersedia berdasarkan kebijakan data terbuka NASA. Cantumkan sitasi produk dan GES DISC. |

Lima kanal statis mencakup luas, elevasi, lereng, hujan tahunan, dan indeks aliran dasar. Atribut tersebut dihitung dari poligon, DEM, Daymet, serta debit latih. GAGES-II dipakai untuk konteks pos dan pembanding indeks aliran dasar.

## Pemodelan dan ketidakpastian

Setelah notebook 02, jalankan notebook 03 dari root. Pelatihan memakai TensorFlow dengan GPU pada setiap proses. Untuk Linux dengan GPU NVIDIA, instal pustaka CUDA TensorFlow di lingkungan yang sama. Pastikan daftar perangkat menampilkan GPU.

    python -m pip install 'tensorflow[and-cuda]==2.20.0'
    python -c 'import tensorflow as tf; print(tf.config.list_physical_devices("GPU"))'
    papermill notebooks/03_modeling_and_uncertainty.ipynb results/search_run.ipynb -p RUN_SEARCH True -p RUN_FINAL False
    papermill notebooks/03_modeling_and_uncertainty.ipynb results/final_run.ipynb -p RUN_SEARCH False -p RUN_FINAL True
    papermill notebooks/03_modeling_and_uncertainty.ipynb results/render_run.ipynb -p RUN_SEARCH False -p RUN_FINAL False

Tahap ketiga membaca CSV dan JSON yang dibuat oleh dua tahap pertama serta membuka kembali tensor latih dan validasi. `results/modeling_cache/` menyimpan hasil per run agar pelatihan dapat dilanjutkan. Bobot final berada di `models/`, prediksi dan metrik validasi berada di `results/`, dan figur 300 dpi berada di `figures/`. Simpan cache dan bobot secara lokal bila ingin melanjutkan pelatihan.
