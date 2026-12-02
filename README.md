# Analisis Diskriminan Sentra Industri Manufaktur Provinsi di Indonesia 2024

Fungsi diskriminan yang memisahkan 38 provinsi ke dalam sentra industri utama, sentra industri penyangga, dan non-sentra berdasarkan karakter tenaga kerja industri besar dan sedang (IBS) tahun 2024.

Notebook hasil: https://raihanmsyufie.github.io/diskriminan-sentra-industri-2024/

## Isi repositori

| File | Isi |
|---|---|
| `analisis_diskriminan_m5.ipynb` | Notebook analisis (Python) |
| `analisis_diskriminan_m5.py` | Isi notebook dalam bentuk script (format percent `# %%`) |
| `analisis_diskriminan_m5.html` | Hasil eksekusi notebook |
| `data_ibs_2024.csv` | Data IBS 38 provinsi (ribu rupiah dan orang) |
| `provinsi_38.geojson` | Batas wilayah 38 provinsi untuk peta |
| `index.html` | Halaman notebook dengan panel samping |

## Variabel

| Variabel | Keterangan |
|---|---|
| Y | Kelompok sentra industri dari pangsa nilai tambah bruto (NTB) IBS provinsi: peringkat 1-13 sentra industri utama, 14-25 sentra industri penyangga, 26-38 non-sentra |
| X1 | Produktivitas tenaga kerja, NTB per pekerja (juta rupiah) |
| X2 | Upah per pekerja dalam skala ln (juta rupiah) |
| X3 | Proporsi pekerja perempuan (%) |
| X4 | Proporsi pekerja produksi (%) |

Data bersumber dari Badan Pusat Statistik, *Statistik Industri Manufaktur Indonesia 2024* (Tabel 4.1.2, 4.2.2, 4.3.2, dan 4.6.2).

## Menjalankan ulang

Taruh `analisis_diskriminan_m5.ipynb`, `data_ibs_2024.csv`, dan `provinsi_38.geojson` dalam satu folder, lalu jalankan semua sel di VS Code atau Jupyter. Paket yang belum terpasang (`scikit-learn`, `factor_analyzer`, dan lainnya) diinstal otomatis oleh sel pertama.
