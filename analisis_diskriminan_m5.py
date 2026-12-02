# %% [markdown]
# # Analisis Diskriminan Sentra Industri Manufaktur Provinsi di Indonesia Tahun 2024
#
# Membentuk fungsi diskriminan yang memisahkan 38 provinsi ke dalam sentra industri utama, sentra industri penyangga, dan non-sentra berdasarkan karakter tenaga kerja industri besar dan sedang (IBS).

# %% [markdown]
# ## 1. Preparasi Data
#
# - Data berasal dari publikasi Badan Pusat Statistik, *Statistik Industri Manufaktur Indonesia 2024* (Tabel 4.1.2, 4.2.2, 4.3.2, dan 4.6.2), berisi 38 provinsi.
# - Kolom yang dibaca adalah jumlah perusahaan, tenaga kerja (total, perempuan, produksi), pengeluaran untuk pekerja, dan nilai tambah bruto (NTB) atas harga pasar dalam ribu rupiah.
# - Nama kolom diseragamkan dan teks dirapikan, tanpa imputasi karena tidak ada data hilang.

# %%
import importlib.util, subprocess, sys
for paket, modul in [("pandas", "pandas"), ("numpy", "numpy"), ("scipy", "scipy"), ("matplotlib", "matplotlib"),
                     ("scikit-learn", "sklearn"), ("factor_analyzer", "factor_analyzer"), ("openpyxl", "openpyxl")]:
    if importlib.util.find_spec(modul) is None:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", paket], check=True)
import re
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats, linalg
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.model_selection import LeaveOneOut, cross_val_predict
from factor_analyzer.factor_analyzer import calculate_bartlett_sphericity
from IPython.display import display

pd.set_option("display.float_format", "{:.3f}".format)
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "Times"],
                     "font.size": 10, "axes.titlesize": 11, "figure.dpi": 110})

# %%
def baca_csv(path):
    contoh = path.read_text(encoding="utf-8-sig", errors="ignore")[:2000]
    sep = ";" if contoh.count(";") > contoh.count(",") else ","
    return pd.read_csv(path, sep=sep, decimal="," if sep == ";" else ".", encoding="utf-8-sig", dtype={"kode": str})

def rapikan_nama(kolom):
    return re.sub(r"[^0-9a-z]+", "_", str(kolom).strip().lower()).strip("_")

def teks(seri):
    return pd.api.types.is_object_dtype(seri) or pd.api.types.is_string_dtype(seri)

def ke_angka(seri):
    t = seri.astype(str).str.strip()
    t = t.str.replace(r"\.(?=\d{3}(\D|$))", "", regex=True).str.replace(",", ".", regex=False)
    angka = pd.to_numeric(t, errors="coerce")
    return angka if angka.notna().sum() == seri.notna().sum() else seri

def bersihkan(df):
    df = df.copy()
    df.columns = [rapikan_nama(k) for k in df.columns]
    for k in df.columns:
        if teks(df[k]) and k != "kode":
            df[k] = ke_angka(df[k].str.strip().str.replace(r"\s+", " ", regex=True))
            if teks(df[k]):
                df[k] = df[k].str.title().str.replace("Di ", "DI ", regex=False).str.replace("Dki ", "DKI ", regex=False)
    return df.drop_duplicates().reset_index(drop=True)

data = {}
for path in sorted(Path.cwd().iterdir()):
    if not path.is_file() or path.name.startswith(("~$", ".")):
        continue
    if path.suffix.lower() in (".xlsx", ".xls"):
        for sheet, df in pd.read_excel(path, sheet_name=None).items():
            data[f"{path.stem}_{sheet}"] = bersihkan(df)
    elif path.suffix.lower() == ".csv":
        data[path.stem] = bersihkan(baca_csv(path))

# %%
for nama, df in data.items():
    display(df.head().style.set_caption(nama).format(precision=3, thousands=".").hide(axis="index"))

# %% [markdown]
# ### 1.1 Variabel Penelitian
#
# - Kelompok (Y) dibentuk dari pangsa NTB IBS provinsi terhadap total nasional. Provinsi diurutkan dari pangsa terbesar, lalu dibagi tiga kelompok berukuran hampir sama, yaitu 13 teratas sentra industri utama, 12 berikutnya sentra industri penyangga, dan 13 sisanya non-sentra.
# - Empat prediktor menggambarkan karakter tenaga kerja, bukan ukuran industri, sehingga tidak tumpang tindih dengan dasar pembentukan kelompok.
# - $X_1$ produktivitas tenaga kerja = NTB / tenaga kerja (juta rupiah per pekerja).
# - $X_2$ upah per pekerja dalam skala ln, yaitu ln(pengeluaran untuk pekerja / tenaga kerja), karena sebaran upah per pekerja menjulur ke kanan.
# - $X_3$ proporsi pekerja perempuan dan $X_4$ proporsi pekerja produksi terhadap seluruh tenaga kerja (%).

# %%
ibs = data["data_ibs_2024"].copy()
ibs["pangsa_ntb"] = ibs["ntb_ribu_rp"] / ibs["ntb_ribu_rp"].sum() * 100
ibs["peringkat"] = ibs["pangsa_ntb"].rank(ascending=False).astype(int)
ibs["y"] = np.select([ibs["peringkat"] <= 13, ibs["peringkat"] <= 25], [1, 2], 3)
nama_kelompok = {1: "Sentra Industri Utama", 2: "Sentra Industri Penyangga", 3: "Non-Sentra"}
ibs["kelompok"] = ibs["y"].map(nama_kelompok)

ibs["x1"] = ibs["ntb_ribu_rp"] / ibs["tenaga_kerja"] / 1000
ibs["x2"] = np.log(ibs["upah_total_ribu_rp"] / ibs["tenaga_kerja"] / 1000)
ibs["x3"] = ibs["tenaga_kerja_perempuan"] / ibs["tenaga_kerja"] * 100
ibs["x4"] = ibs["tenaga_kerja_produksi"] / ibs["tenaga_kerja"] * 100

prediktor = ["x1", "x2", "x3", "x4"]
label = {"x1": "Produktivitas (juta Rp/pekerja)", "x2": "ln Upah per pekerja",
         "x3": "Pekerja perempuan (%)", "x4": "Pekerja produksi (%)"}
urutan = list(nama_kelompok.values())
warna = {"Sentra Industri Utama": "#1f4e79", "Sentra Industri Penyangga": "#e07b00", "Non-Sentra": "#2e8b57"}

batas = ibs.groupby("kelompok")["pangsa_ntb"].agg(["count", "min", "max"]).loc[urutan]
batas.columns = ["Jumlah provinsi", "Pangsa NTB minimum (%)", "Pangsa NTB maksimum (%)"]
display(batas)

# %% [markdown]
# - Sentra industri utama mencakup provinsi dengan pangsa NTB minimal 1,167%, dari Jawa Barat (27,730%) hingga Kalimantan Tengah.
# - Sentra industri penyangga berada pada rentang 0,178% sampai 1,067%, sedangkan non-sentra seluruhnya di bawah 0,15%.

# %% [markdown]
# ## 2. Analisis
#
# ### 2.1 Karakteristik Data

# %%
deskriptif = ibs.groupby("kelompok")[prediktor].agg(["mean", "std", "min", "max"]).loc[urutan].T
deskriptif.index = [f"{label[v]} | {s}" for v, s in deskriptif.index]
deskriptif["Total"] = [ibs[v].agg(s) for v in prediktor for s in ["mean", "std", "min", "max"]]
display(deskriptif)

# %%
fig, ax = plt.subplots(1, 4, figsize=(12, 3.4))
for i, v in enumerate(prediktor):
    isi = [ibs.loc[ibs["kelompok"] == k, v] for k in urutan]
    kotak = ax[i].boxplot(isi, patch_artist=True, widths=0.6, medianprops={"color": "black"})
    for kt, k in zip(kotak["boxes"], urutan):
        kt.set_facecolor(warna[k]); kt.set_alpha(0.75)
    ax[i].set_xticks([1, 2, 3], ["Utama", "Penyangga", "Non-Sentra"])
    ax[i].set_title(label[v])
fig.tight_layout()
plt.show()

# %%
tertinggi = pd.DataFrame({label[v]: [f"{ibs.loc[ibs[v].idxmax(), 'provinsi']} ({ibs[v].max():.3f})",
                                     f"{ibs.loc[ibs[v].idxmin(), 'provinsi']} ({ibs[v].min():.3f})"] for v in prediktor},
                         index=["Tertinggi", "Terendah"]).T
display(tertinggi)

# %% [markdown]
# - Produktivitas tenaga kerja turun dari sentra industri utama ke non-sentra, dengan rata-rata non-sentra kurang dari separuh rata-rata sentra utama.
# - Upah per pekerja tertinggi berada di sentra utama, sedangkan penyangga dan non-sentra hampir sama.
# - Proporsi pekerja produksi sentra utama (79,185%) sedikit di atas dua kelompok lainnya (sekitar 74%), sedangkan proporsi pekerja perempuan mirip antarkelompok dengan sebaran yang lebar.

# %% [markdown]
# ### 2.2 Pemeriksaan Asumsi
#
# #### 2.2.1 Outlier Multivariat
#
# - Amatan dinyatakan outlier jika $d_j^2 > \chi^2_{4;\,0,001}$ (konvensi kelas $\alpha$ = 0,001).

# %%
n, p, g = len(ibs), len(prediktor), ibs["y"].nunique()
X = ibs[prediktor]
selisih = X - X.mean()
ibs["d2"] = np.einsum("ij,jk,ik->i", selisih.values, np.linalg.inv(X.cov().values), selisih.values)
chi_outlier = stats.chi2.ppf(1 - 0.001, p)
display(pd.DataFrame({"d² maksimum": [ibs["d2"].max()], "Provinsi": [ibs.loc[ibs["d2"].idxmax(), "provinsi"]],
                      "χ² (4; 0,001)": [chi_outlier], "Jumlah outlier": [(ibs["d2"] > chi_outlier).sum()]}).style.format(precision=3).hide(axis="index"))

# %% [markdown]
# - Jarak Mahalanobis terbesar milik Gorontalo (9,895), masih di bawah titik kritis 18,467, sehingga tidak ada outlier multivariat dan seluruh 38 provinsi dipakai.
#
# #### 2.2.2 Distribusi Normal Multivariat
#
# - $H_0$: data berdistribusi normal multivariat.
# - $H_1$: data tidak berdistribusi normal multivariat.
# - $\alpha$ = 0,05. $H_0$ ditolak jika $|z| > z_{0,025}$ = 1,960, dengan $z = (\hat p - 0,5)/\sqrt{0,25/n}$ dan $\hat p$ proporsi $d_j^2 \le \chi^2_{4;\,0,5}$.

# %%
chi_tengah = stats.chi2.ppf(0.5, p)
p_topi = (ibs["d2"] <= chi_tengah).mean()
z_prop = (p_topi - 0.5) / np.sqrt(0.25 / n)
kuantil = stats.chi2.ppf((np.arange(1, n + 1) - 0.5) / n, p)
r_qq, p_qq = stats.pearsonr(np.sort(ibs["d2"]), kuantil)
display(pd.DataFrame({"χ² (4; 0,5)": [chi_tengah], "Proporsi d² ≤ χ²": [p_topi], "z": [z_prop], "z tabel": [stats.norm.ppf(0.975)], "p-value z": [2 * stats.norm.sf(abs(z_prop))],
                      "Korelasi Q-Q": [r_qq], "p-value korelasi": [p_qq]}).style.format(precision=3).hide(axis="index"))

fig, ax = plt.subplots(figsize=(4.6, 3.6))
ax.scatter(kuantil, np.sort(ibs["d2"]), color="#1f4e79", s=22)
ax.plot([0, kuantil.max()], [0, kuantil.max()], color="grey", lw=1, ls="--")
ax.set_xlabel("Kuantil khi-kuadrat (db = 4)")
ax.set_ylabel("Jarak Mahalanobis kuadrat terurut")
fig.tight_layout()
plt.show()

# %% [markdown]
# - Proporsi 0,447 menghasilkan $|z|$ = 0,649 < 1,960 (p-value 0,516), keputusannya **gagal tolak $H_0$**, data berdistribusi normal multivariat.
# - Titik pada plot Q-Q mengikuti garis diagonal dengan korelasi 0,977 yang signifikan, sehingga mendukung keputusan tersebut.
#
# #### 2.2.3 Dependensi Antarvariabel (Bartlett)
#
# - $H_0$: matriks korelasi sama dengan matriks identitas (antarvariabel independen).
# - $H_1$: matriks korelasi tidak sama dengan matriks identitas (antarvariabel dependen).
# - $\alpha$ = 0,05. $H_0$ ditolak jika $\chi^2 > \chi^2_{6;\,0,05}$ atau p-value < 0,05.

# %%
chi_bartlett, p_bartlett = calculate_bartlett_sphericity(X)
display(X.rename(columns=label).corr())
display(pd.DataFrame({"χ² hitung": [chi_bartlett], "db": [p * (p - 1) // 2], "χ² tabel": [stats.chi2.ppf(0.95, p * (p - 1) / 2)],
                      "p-value": [p_bartlett]}).style.format(precision=3).hide(axis="index"))

# %% [markdown]
# - $\chi^2$ = 29,269 > 12,592 dan p-value < 0,001, keputusannya **tolak $H_0$**, keempat variabel saling berkorelasi.
# - Korelasi terkuat ada di antara produktivitas dan proporsi pekerja perempuan (−0,625), disusul upah per pekerja dan proporsi pekerja perempuan (−0,404).
#
# #### 2.2.4 Homogenitas Matriks Varians Kovarians (Box's M)
#
# - $H_0$: $\Sigma_1 = \Sigma_2 = \Sigma_3$ (matriks varians kovarians ketiga kelompok homogen).
# - $H_1$: minimal ada satu $\Sigma_l$ yang berbeda.
# - $\alpha$ = 0,05. $H_0$ ditolak jika p-value < 0,05.

# %%
kelompok = [ibs.loc[ibs["y"] == k, prediktor] for k in [1, 2, 3]]
n_k = np.array([len(k) for k in kelompok])
S_k = [k.cov().values for k in kelompok]
S_pooled = sum((nk - 1) * Sk for nk, Sk in zip(n_k, S_k)) / (n - g)

log_det = pd.DataFrame({"Kelompok": urutan + ["Pooled within-groups"], "Rank": [p] * 4,
                        "Log determinan": [np.linalg.slogdet(S)[1] for S in S_k + [S_pooled]]})
display(log_det.style.format(precision=3).hide(axis="index"))

# Pendekatan F Box's M ditulis langsung karena belum ada fungsi pustaka Python yang mengeluarkan versi F seperti SPSS
M = (n - g) * np.linalg.slogdet(S_pooled)[1] - sum((nk - 1) * np.linalg.slogdet(Sk)[1] for nk, Sk in zip(n_k, S_k))
c1 = (np.sum(1 / (n_k - 1)) - 1 / (n - g)) * (2 * p**2 + 3 * p - 1) / (6 * (p + 1) * (g - 1))
c2 = (np.sum(1 / (n_k - 1) ** 2) - 1 / (n - g) ** 2) * (p - 1) * (p + 2) / (6 * (g - 1))
db1 = p * (p + 1) * (g - 1) / 2
db2 = (db1 + 2) / abs(c2 - c1**2)
F_box = M * (1 - c1 - db1 / db2) / db1
p_box = stats.f.sf(F_box, db1, db2)
display(pd.DataFrame({"Box's M": [M], "F": [F_box], "db1": [db1], "db2": [db2], "F tabel": [stats.f.ppf(0.95, db1, db2)], "p-value": [p_box]}).style.format(precision=3).hide(axis="index"))

# %% [markdown]
# - Log determinan ketiga kelompok berdekatan dengan log determinan gabungan.
# - Box's M = 24,725 dengan F = 1,028 < 1,573 dan p-value 0,424 > 0,05, keputusannya **gagal tolak $H_0$**, matriks varians kovarians ketiga kelompok homogen sehingga fungsi diskriminan linear layak dipakai.

# %% [markdown]
# ### 2.3 Pengujian Perbedaan Rata-Rata Antarkelompok (Wilks' Lambda)
#
# - $H_0$: $\mu_{1} = \mu_{2} = \mu_{3}$ pada variabel ke-$i$.
# - $H_1$: minimal ada satu rata-rata kelompok yang berbeda.
# - $\alpha$ = 0,05. $H_0$ ditolak jika $F > F_{2;\,35;\,0,05}$ atau p-value < 0,05.

# %%
uji_rata = []
for v in prediktor:
    F, p_val = stats.f_oneway(*[k[v] for k in kelompok])
    jk_dalam = sum(((k[v] - k[v].mean()) ** 2).sum() for k in kelompok)
    jk_total = ((ibs[v] - ibs[v].mean()) ** 2).sum()
    uji_rata.append([label[v], jk_dalam / jk_total, F, g - 1, n - g, p_val])
uji_rata = pd.DataFrame(uji_rata, columns=["Variabel", "Wilks' Lambda", "F", "db1", "db2", "p-value"])
uji_rata["Keputusan"] = np.where(uji_rata["p-value"] < 0.05, "Tolak H0", "Gagal tolak H0")
display(uji_rata.style.format(precision=3).hide(axis="index"))
print(f"F tabel (2; 35; 0,05) = {stats.f.ppf(0.95, g - 1, n - g):.3f}")

# %% [markdown]
# - Hanya produktivitas ($X_1$) yang berbeda signifikan antarkelompok ($F$ = 4,595 > 3,267, p-value 0,017) dengan Wilks' Lambda terkecil (0,792).
# - Upah per pekerja ($X_2$), proporsi pekerja perempuan ($X_3$), dan pekerja produksi ($X_4$) tidak berbeda signifikan bila diuji sendiri, tetapi tetap disertakan karena pemisahan dinilai dari kombinasi keempat variabel (Subbab 2.5).

# %% [markdown]
# ### 2.4 Pemeriksaan Fungsi Diskriminan (Eigenvalue dan Korelasi Kanonik)
#
# - Fungsi diskriminan kanonik diperoleh dari nilai eigen $\mathbf W^{-1}\mathbf B$, dengan $\mathbf B$ matriks jumlah kuadrat antarkelompok dan $\mathbf W$ matriks jumlah kuadrat dalam kelompok.
# - Banyak fungsi maksimum adalah min($g$ − 1, $p$) = 2.

# %%
rata_total = X.mean().values
W = sum((k - k.mean()).T.values @ (k - k.mean()).values for k in kelompok)
B = sum(len(k) * np.outer(k.mean().values - rata_total, k.mean().values - rata_total) for k in kelompok)
eigen, vektor = linalg.eigh(B, W)
urut = np.argsort(eigen)[::-1][: g - 1]
eigen, vektor = eigen[urut], vektor[:, urut]

tabel_eigen = pd.DataFrame({"Fungsi": [1, 2], "Eigenvalue": eigen, "% Varians": eigen / eigen.sum() * 100,
                            "% Kumulatif": np.cumsum(eigen) / eigen.sum() * 100,
                            "Korelasi kanonik": np.sqrt(eigen / (1 + eigen))})
tabel_eigen["Korelasi kanonik kuadrat"] = tabel_eigen["Korelasi kanonik"] ** 2
display(tabel_eigen.style.format(precision=3).hide(axis="index"))

# %% [markdown]
# - Fungsi 1 memiliki eigenvalue 1,215 dan memegang 88,194% keragaman antarkelompok. Korelasi kanoniknya 0,741, sehingga 54,9% keragaman skor fungsi 1 dijelaskan oleh perbedaan kelompok.
# - Fungsi 2 hanya menyumbang 11,806% dengan korelasi kanonik 0,374.

# %% [markdown]
# ### 2.5 Pengujian Signifikansi Fungsi Diskriminan
#
# - $H_0$: fungsi diskriminan ke-$k$ dan seterusnya tidak mampu membedakan kelompok.
# - $H_1$: fungsi diskriminan ke-$k$ dan seterusnya mampu membedakan kelompok.
# - $\alpha$ = 0,05. Statistik uji Bartlett $\chi^2 = -\left(n - 1 - \frac{p + g}{2}\right)\ln\Lambda$, $H_0$ ditolak jika p-value < 0,05.

# %%
uji_fungsi = []
for k in range(g - 1):
    lam = np.prod(1 / (1 + eigen[k:]))
    chi = -(n - 1 - (p + g) / 2) * np.log(lam)
    db = (p - k) * (g - k - 1)
    uji_fungsi.append([f"{k + 1} sampai 2" if k == 0 else "2", lam, chi, db, stats.chi2.ppf(0.95, db), stats.chi2.sf(chi, db)])
uji_fungsi = pd.DataFrame(uji_fungsi, columns=["Uji fungsi", "Wilks' Lambda", "χ² hitung", "db", "χ² tabel", "p-value"])
uji_fungsi["Keputusan"] = np.where(uji_fungsi["p-value"] < 0.05, "Tolak H0", "Gagal tolak H0")
display(uji_fungsi.style.format(precision=3).hide(axis="index"))

# %% [markdown]
# - Fungsi 1 sampai 2 memberikan $\Lambda$ = 0,388 dan $\chi^2$ = 31,694 > 15,507 (p-value < 0,001), keputusannya **tolak $H_0$**, model diskriminan signifikan memisahkan ketiga kelompok.
# - Setelah fungsi 1 dikeluarkan, fungsi 2 memberikan $\chi^2$ = 5,049 < 7,815 (p-value 0,168), keputusannya **gagal tolak $H_0$**, sehingga pemisahan terutama dibawa oleh fungsi 1.

# %% [markdown]
# ### 2.6 Kontribusi Variabel Prediktor
#
# - Koefisien terstandardisasi menunjukkan bobot relatif tiap variabel dalam fungsi, sedangkan matriks struktur menunjukkan korelasi tiap variabel dengan skor fungsi (pooled within-groups).

# %%
koef = vektor * np.sqrt(n - g)
for j in range(g - 1):  # arah tanda diatur supaya centroid sentra utama bernilai positif
    if (kelompok[0].values @ koef[:, j]).mean() < (X.values @ koef[:, j]).mean():
        koef[:, j] *= -1
sd_dalam = np.sqrt(np.diag(S_pooled))
koef_std = pd.DataFrame(koef * sd_dalam[:, None], index=[label[v] for v in prediktor], columns=["Fungsi 1", "Fungsi 2"])
struktur = pd.DataFrame((S_pooled @ koef) / sd_dalam[:, None], index=koef_std.index, columns=["Fungsi 1", "Fungsi 2"])
display(koef_std.style.set_caption("Koefisien fungsi diskriminan kanonik terstandardisasi").format(precision=3))
display(struktur.reindex(struktur["Fungsi 1"].abs().sort_values(ascending=False).index)
        .style.set_caption("Matriks struktur").format(precision=3))

# %% [markdown]
# - Pada fungsi 1, koefisien terstandardisasi terbesar dimiliki proporsi pekerja perempuan (1,514) dan produktivitas (1,494), disusul upah per pekerja (0,685). Pekerja produksi hampir tidak berperan (0,023).
# - Matriks struktur menempatkan produktivitas sebagai variabel yang paling erat dengan fungsi 1 (0,463), sedangkan korelasi pekerja perempuan dengan fungsi 1 hanya 0,084.
# - Perbedaan ini terjadi karena proporsi pekerja perempuan berkorelasi negatif dengan produktivitas (−0,625). Pada tingkat produktivitas yang sama, provinsi dengan porsi pekerja perempuan lebih besar cenderung berada di sentra utama, sejalan dengan industri padat karya di sentra Jawa.
# - Fungsi 2 terutama dibentuk oleh pekerja produksi (0,840) dan upah per pekerja (0,620).

# %% [markdown]
# ### 2.7 Pembentukan Fungsi Diskriminan

# %%
konstanta = -rata_total @ koef
fungsi = pd.DataFrame(np.vstack([koef, konstanta]), index=[label[v] for v in prediktor] + ["Konstanta"],
                      columns=["Fungsi 1", "Fungsi 2"])
display(fungsi.style.set_caption("Koefisien fungsi diskriminan kanonik tidak terstandardisasi").format(precision=5))
for j in range(g - 1):
    suku = " ".join(f"{'+' if b >= 0 else '−'} {abs(b):.5f} X{i + 1}" for i, b in enumerate(koef[:, j]))
    print(f"D{j + 1} = {konstanta[j]:.5f} {suku}")

# %% [markdown]
# - Skor tiap provinsi diperoleh dengan memasukkan nilai $X_1$ sampai $X_4$ ke persamaan di atas, dengan $X_2$ dalam skala ln.
# - Skor fungsi sudah terstandardisasi, yaitu rata-rata seluruh provinsi 0 dan simpangan baku dalam kelompok 1. Skor $D_1$ makin tinggi berarti karakter tenaga kerja provinsi makin mirip sentra industri utama.

# %% [markdown]
# ### 2.8 Centroid Kelompok

# %%
skor = pd.DataFrame(X.values @ koef + konstanta, columns=["D1", "D2"])
ibs[["d_1", "d_2"]] = skor.values
centroid = ibs.groupby("kelompok")[["d_1", "d_2"]].mean().loc[urutan]
centroid.columns = ["Fungsi 1", "Fungsi 2"]
display(centroid.style.set_caption("Fungsi pada centroid kelompok").format(precision=3))

fig, ax = plt.subplots(figsize=(6.4, 4.6))
penanda = {"Sentra Industri Utama": "o", "Sentra Industri Penyangga": "s", "Non-Sentra": "^"}
for k in urutan:
    bagian = ibs[ibs["kelompok"] == k]
    ax.scatter(bagian["d_1"], bagian["d_2"], color=warna[k], marker=penanda[k], s=34, alpha=0.85, label=k)
    ax.scatter(*centroid.loc[k], color=warna[k], marker="X", s=180, edgecolor="black", linewidth=0.8)
for _, baris in ibs.iterrows():
    ax.annotate(baris["provinsi"], (baris["d_1"], baris["d_2"]), fontsize=6, xytext=(3, 2), textcoords="offset points")
ax.axhline(0, color="grey", lw=0.6); ax.axvline(0, color="grey", lw=0.6)
ax.set_xlabel("Fungsi diskriminan 1"); ax.set_ylabel("Fungsi diskriminan 2")
ax.legend(title="Kelompok (X = centroid)", fontsize=8, title_fontsize=8, loc="best")
fig.tight_layout()
plt.show()

# %% [markdown]
# - Pada fungsi 1, sentra industri utama berada di sisi positif (1,068), non-sentra di sisi negatif (−1,415), dan penyangga di antaranya (0,376).
# - Urutan centroid fungsi 1 sejalan dengan urutan pangsa NTB, sehingga fungsi 1 dapat dibaca sebagai sumbu sentra industri.
# - Fungsi 2 memisahkan sentra penyangga (−0,553) dari dua kelompok lainnya, tetapi pemisahannya tidak signifikan.

# %% [markdown]
# ### 2.9 Evaluasi Ketepatan Klasifikasi
#
# - Klasifikasi memakai probabilitas prior sama untuk ketiga kelompok (*all groups equal*) dan seluruh fungsi diskriminan.
# - Ketepatan dinilai pada data asli dan dengan validasi silang *leave-one-out*, yaitu tiap provinsi diklasifikasikan oleh fungsi yang dibentuk dari 37 provinsi lainnya.
# - APER = banyak salah klasifikasi / n.

# %%
model = LinearDiscriminantAnalysis(priors=[1 / 3] * 3).fit(X, ibs["y"])
ibs["prediksi"] = model.predict(X)
ibs["prediksi_loo"] = cross_val_predict(LinearDiscriminantAnalysis(priors=[1 / 3] * 3), X, ibs["y"], cv=LeaveOneOut())
peluang = pd.DataFrame(model.predict_proba(X), columns=[f"P({nama_kelompok[k]})" for k in model.classes_])

def matriks_klasifikasi(kolom):
    tabel = pd.crosstab(ibs["y"].map(nama_kelompok), ibs[kolom].map(nama_kelompok)).reindex(index=urutan, columns=urutan, fill_value=0)
    tabel["Total"] = tabel.sum(axis=1)
    tabel["Ketepatan (%)"] = np.diag(tabel[urutan]) / tabel["Total"] * 100
    tabel.index.name, tabel.columns.name = "Kelompok aktual", "Prediksi"
    return tabel

for judul, kolom in [("Data asli", "prediksi"), ("Validasi silang leave-one-out", "prediksi_loo")]:
    display(matriks_klasifikasi(kolom).style.set_caption(judul).format(precision=3))

ringkas = pd.DataFrame({"Evaluasi": ["Data asli", "Leave-one-out"],
                        "Tepat": [(ibs["prediksi"] == ibs["y"]).sum(), (ibs["prediksi_loo"] == ibs["y"]).sum()]})
ringkas["Akurasi (%)"] = ringkas["Tepat"] / n * 100
ringkas["APER (%)"] = 100 - ringkas["Akurasi (%)"]
display(ringkas.style.format(precision=3).hide(axis="index"))
print(f"Ketepatan klasifikasi peluang proporsional = {np.sum((n_k / n) ** 2) * 100:.3f}%")

# %%
hasil = ibs[["provinsi", "kelompok", "d_1", "d_2"]].copy()
hasil["Prediksi"] = ibs["prediksi"].map(nama_kelompok)
hasil["Prediksi LOO"] = ibs["prediksi_loo"].map(nama_kelompok)
hasil = pd.concat([hasil, peluang], axis=1)
salah = hasil[hasil["kelompok"] != hasil["Prediksi"]]
display(salah.style.set_caption("Provinsi yang salah terklasifikasi pada data asli").format(precision=3).hide(axis="index"))

# %% [markdown]
# - Peta berikut mewarnai provinsi menurut kelompok aktual, dan provinsi yang salah terklasifikasi pada data asli diberi arsiran.
# - Batas wilayah memakai GeoJSON 38 provinsi yang koordinatnya dibulatkan tiga desimal.

# %%
import json
from matplotlib.collections import PolyCollection
from matplotlib.patches import Patch
geo = json.loads(Path("provinsi_38.geojson").read_text(encoding="utf-8"))
status = ibs.set_index("provinsi")
plt.rcParams["hatch.color"] = "black"
fig, ax = plt.subplots(figsize=(10, 3.6))
for fitur in geo["features"]:
    nama = fitur["properties"]["provinsi"]
    geom = fitur["geometry"]
    poligon = geom["coordinates"] if geom["type"] == "MultiPolygon" else [geom["coordinates"]]
    cincin = [p[0] for p in poligon]
    salah = status.loc[nama, "prediksi"] != status.loc[nama, "y"]
    ax.add_collection(PolyCollection(cincin, facecolor=warna[status.loc[nama, "kelompok"]], edgecolor="white", linewidth=0.4,
                                     hatch="////" if salah else None, alpha=0.9))
ax.autoscale(); ax.set_aspect("equal"); ax.axis("off")
legenda = [Patch(facecolor=warna[k], label=k) for k in urutan] + [Patch(facecolor="white", edgecolor="black", hatch="////", label="Salah terklasifikasi")]
ax.legend(handles=legenda, loc="lower left", fontsize=8, frameon=False, ncol=2)
fig.tight_layout()
plt.show()

# %% [markdown]
# - Pada data asli, 26 dari 38 provinsi terklasifikasi tepat (akurasi 68,421%, APER 31,579%).
# - Validasi silang *leave-one-out* memberikan akurasi 65,789% (APER 34,211%), hanya turun satu provinsi dan hampir dua kali lipat ketepatan peluang proporsional 33,380%.
# - Non-sentra paling mudah dikenali (11 dari 13 tepat). Sentra utama dan penyangga paling sering tertukar, misalnya Riau, Sumatera Selatan, dan Kalimantan Tengah yang peluang kedua kelompoknya hampir sama.
# - Pada peta, kesalahan terkumpul di Sumatera dan Kalimantan, sedangkan Pulau Jawa seluruhnya tepat dan kawasan timur hanya keliru di Papua serta Papua Barat Daya.
# - Sumatera Utara dan Lampung terklasifikasi sebagai non-sentra karena produktivitas tenaga kerjanya rendah (480,371 dan 397,997 juta rupiah per pekerja) walaupun pangsa NTB-nya besar.

# %% [markdown]
# ## 3. Kesimpulan
#
# - Karakter tenaga kerja IBS dapat membedakan sentra industri utama, penyangga, dan non-sentra secara signifikan ($\Lambda$ = 0,388, p-value < 0,001), dengan seluruh asumsi analisis diskriminan terpenuhi.
# - Fungsi 1 memegang 88,194% pemisahan dan berperan sebagai sumbu sentra industri. Produktivitas tenaga kerja menjadi variabel yang paling erat dengan fungsi tersebut, sedangkan proporsi pekerja perempuan ikut memperkuat pemisahan antarprovinsi yang produktivitasnya setara.
# - Fungsi diskriminan mengklasifikasikan tepat 68,421% provinsi pada data asli dan 65,789% pada validasi silang *leave-one-out*.
# - Sentra penyangga paling sulit dikenali karena karakter tenaga kerjanya berada di antara sentra utama dan non-sentra.
