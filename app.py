import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

st.set_page_config(page_title="Water Usage Monitoring", page_icon="💧", layout="wide")

st.title("💧 Water Usage Monitoring System")
st.caption("Klasifikasi Pola Penggunaan Air Menggunakan Algoritma K-Nearest Neighbor (KNN)")
st.info(
    "Mode awal menggunakan dataset DEMO agar aplikasi bisa langsung dicoba. "
    "Untuk laporan akhir, ganti dengan data pengukuran YF-S201 yang sudah diberi label kategori."
)

def demo_dataset():
    # Data ilustrasi untuk demonstrasi, bukan hasil pengukuran sensor.
    rows = [
        (5, 2, "Rendah"), (8, 3, "Rendah"), (10, 4, "Rendah"),
        (12, 5, "Rendah"), (15, 6, "Rendah"), (18, 7, "Rendah"),
        (20, 8, "Rendah"), (22, 9, "Rendah"), (25, 10, "Rendah"),
        (30, 10, "Normal"), (35, 12, "Normal"), (40, 13, "Normal"),
        (45, 15, "Normal"), (50, 16, "Normal"), (55, 18, "Normal"),
        (60, 20, "Normal"), (65, 21, "Normal"), (70, 22, "Normal"),
        (75, 24, "Normal"), (80, 25, "Normal"), (85, 27, "Tinggi"),
        (90, 28, "Tinggi"), (95, 30, "Tinggi"), (100, 32, "Tinggi"),
        (110, 35, "Tinggi"), (120, 38, "Tinggi"), (130, 40, "Tinggi"),
        (140, 42, "Tinggi"), (150, 45, "Tinggi"), (160, 48, "Tinggi")
    ]
    return pd.DataFrame(rows, columns=["Volume_Liter", "Waktu_Menit", "Kategori"])

st.sidebar.header("Pengaturan Dataset")
uploaded = st.sidebar.file_uploader(
    "Unggah CSV dataset berlabel (opsional)",
    type=["csv"],
    help="CSV harus memiliki kolom Volume_Liter, Waktu_Menit, dan Kategori."
)

if uploaded is not None:
    try:
        data = pd.read_csv(uploaded)
        required = {"Volume_Liter", "Waktu_Menit", "Kategori"}
        if not required.issubset(data.columns):
            st.error("Kolom CSV belum sesuai. Gunakan: Volume_Liter, Waktu_Menit, Kategori.")
            st.stop()
        data = data[list(required)].copy()
    except Exception as e:
        st.error(f"File tidak dapat dibaca: {e}")
        st.stop()
else:
    data = demo_dataset()

data["Volume_Liter"] = pd.to_numeric(data["Volume_Liter"], errors="coerce")
data["Waktu_Menit"] = pd.to_numeric(data["Waktu_Menit"], errors="coerce")
data["Kategori"] = data["Kategori"].astype(str).str.strip()
data = data.dropna()
data = data[data["Kategori"] != ""]

if len(data) < 3 or data["Kategori"].nunique() < 2:
    st.error("Dataset minimal membutuhkan 3 baris data dan 2 kategori berbeda.")
    st.stop()

st.subheader("1. Dataset Pelatihan")
st.dataframe(data, use_container_width=True)
st.caption(f"Jumlah data: {len(data)} | Kategori: {', '.join(sorted(data['Kategori'].unique()))}")

X = data[["Volume_Liter", "Waktu_Menit"]]
y = data["Kategori"]

# Stratifikasi hanya dapat dilakukan bila setiap kelas memiliki minimal 2 sampel.
class_counts = y.value_counts()
can_stratify = y.nunique() > 1 and class_counts.min() >= 2
if len(data) >= 5 and can_stratify:
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
else:
    X_train, X_test, y_train, y_test = X, X, y, y

k = st.sidebar.slider("Jumlah tetangga (K)", min_value=1, max_value=min(9, len(X_train)), value=min(3, len(X_train)))
model = Pipeline([
    ("scaler", StandardScaler()),
    ("knn", KNeighborsClassifier(n_neighbors=k))
])
model.fit(X_train, y_train)
pred_test = model.predict(X_test)
accuracy = accuracy_score(y_test, pred_test)

st.subheader("2. Evaluasi Model KNN")
m1, m2, m3 = st.columns(3)
m1.metric("Akurasi pengujian", f"{accuracy*100:.1f}%")
m2.metric("Jumlah data", len(data))
m3.metric("Nilai K", k)
if X_test.equals(X_train):
    st.warning("Dataset kecil atau ada kelas dengan data terlalu sedikit. Nilai evaluasi di atas dihitung pada data yang sama dengan data latih, sehingga bukan ukuran akurasi pengujian yang valid.")
else:
    st.write("Laporan klasifikasi:")
    st.code(classification_report(y_test, pred_test, zero_division=0))

st.subheader("3. Coba Klasifikasi Penggunaan Air")
c1, c2 = st.columns(2)
with c1:
    volume = st.number_input("Volume air (liter)", min_value=0.0, value=70.0, step=1.0)
with c2:
    duration = st.number_input("Waktu penggunaan (menit)", min_value=0.0, value=14.0, step=1.0)

if st.button("Klasifikasikan dengan KNN", type="primary"):
    sample = pd.DataFrame([[volume, duration]], columns=["Volume_Liter", "Waktu_Menit"])
    result = model.predict(sample)[0]
    st.success(f"Hasil klasifikasi: {result.upper()}")
    distances, indices = model.named_steps["knn"].kneighbors(
        model.named_steps["scaler"].transform(sample)
    )
    nearest = data.iloc[indices[0]].copy()
    nearest["Jarak"] = distances[0]
    st.write("Data tetangga terdekat yang menjadi pertimbangan KNN:")
    st.dataframe(nearest, use_container_width=True)

st.subheader("4. Grafik Dataset")
fig, ax = plt.subplots()
for category, group in data.groupby("Kategori"):
    ax.scatter(group["Volume_Liter"], group["Waktu_Menit"], label=category)
ax.set_xlabel("Volume air (liter)")
ax.set_ylabel("Waktu penggunaan (menit)")
ax.set_title("Sebaran Data Penggunaan Air")
ax.legend()
ax.grid(True, alpha=0.3)
st.pyplot(fig)
plt.close(fig)

st.subheader("5. Simpan Dataset")
st.download_button(
    "Unduh dataset yang digunakan (CSV)",
    data=data.to_csv(index=False).encode("utf-8"),
    file_name="dataset_penggunaan_air.csv",
    mime="text/csv"
)

st.markdown("---")
st.caption(
    "Catatan: KNN mengklasifikasikan berdasarkan pola pada data berlabel. "
    "Kategori Rendah/Normal/Tinggi harus ditentukan dengan kriteria penelitian yang jelas. "
    "Sensor YF-S201 menghasilkan pulsa; Arduino menghitung volume, sedangkan durasi dihitung oleh program Arduino."
)
